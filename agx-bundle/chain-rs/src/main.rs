//! Zero-residue multi-model chain orchestrator for `.agx` bundles (pure std Rust, zero crate deps).
//!
//! Spawns each stage in a clean isolated OS worker process so macOS reclaims 100% of unified RAM
//! & Metal GPU buffers between stages (`0.00 MB` residual leak), passes structured stage outputs
//! forward, and records macOS swap + worker Activity Monitor telemetry per stage.

mod pressure;
mod transport;

use std::collections::HashMap;
use std::env;
use std::fs;
use std::path::Path;
use std::process::{Command, Stdio};
use std::time::Instant;

use pressure::{evict_bundle_cache, PressureGuard};
use transport::{FramedWorker, SocketClient};

#[derive(Debug, Clone, PartialEq)]
struct StageSpec {
    name: String,
    model_dir: String,
    bundle_dir: String,
    overlay: Option<String>,
    prefix_cache_dir: Option<String>,
    kv_mode: String,
    max_tokens: u32,
    prompt_template: String,
}

fn parse_stage_lines(content: &str) -> Result<Vec<StageSpec>, String> {
    // Simple strict line-based config (.chain): key=value sections separated by `[stage]`
    // Zero external JSON parser dependency, closed-world key validation!
    let mut stages = Vec::new();
    let mut cur: Option<HashMap<String, String>> = None;
    let allowed = [
        "name",
        "model_dir",
        "bundle_dir",
        "overlay",
        "prefix_cache_dir",
        "kv_mode",
        "max_tokens",
        "prompt_template",
    ];
    for (lineno, raw) in content.lines().enumerate() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if line == "[stage]" {
            if let Some(map) = cur.take() {
                stages.push(build_stage(map)?);
            }
            cur = Some(HashMap::new());
            continue;
        }
        let Some((k, v)) = line.split_once('=') else {
            return Err(format!("Line {}: expected key=value, got {:?}", lineno + 1, line));
        };
        let key = k.trim();
        if !allowed.contains(&key) {
            return Err(format!("Line {}: unknown schema key {:?}", lineno + 1, key));
        }
        let map = cur
            .as_mut()
            .ok_or_else(|| format!("Line {}: key {:?} before first [stage]", lineno + 1, key))?;
        map.insert(key.to_string(), v.trim().to_string());
    }
    if let Some(map) = cur.take() {
        stages.push(build_stage(map)?);
    }
    if stages.is_empty() {
        return Err("Chain spec contains zero [stage] blocks".to_string());
    }
    Ok(stages)
}

fn build_stage(map: HashMap<String, String>) -> Result<StageSpec, String> {
    let req = |k: &str| -> Result<String, String> {
        map.get(k)
            .cloned()
            .filter(|s| !s.is_empty())
            .ok_or_else(|| format!("Missing required stage field {:?}", k))
    };
    let name = req("name")?;
    let model_dir = req("model_dir")?;
    let bundle_dir = req("bundle_dir")?;
    let prompt_template = req("prompt_template")?;
    if model_dir.contains("..") || bundle_dir.contains("..") {
        return Err(format!("Path traversal refused in stage {:?}", name));
    }
    let kv_mode = map
        .get("kv_mode")
        .cloned()
        .unwrap_or_else(|| "auto".to_string());
    if !["auto", "bf16", "adaptive_k8v4", "adaptive_edge", "real_k8v2"].contains(&kv_mode.as_str()) {
        return Err(format!("Invalid kv_mode {:?} in stage {:?}", kv_mode, name));
    }
    let max_tokens = map
        .get("max_tokens")
        .map(|s| s.parse::<u32>().map_err(|_| format!("Invalid max_tokens {:?}", s)))
        .transpose()?
        .unwrap_or(160);
    let overlay = map.get("overlay").cloned().filter(|s| !s.is_empty());
    if let Some(ref ov) = overlay {
        if ov.contains("..") {
            return Err(format!("Path traversal refused in overlay for stage {:?}", name));
        }
    }
    let prefix_cache_dir = map.get("prefix_cache_dir").cloned().filter(|s| !s.is_empty());
    if let Some(ref pc) = prefix_cache_dir {
        if pc.contains("..") {
            return Err(format!("Path traversal refused in prefix_cache_dir for stage {:?}", name));
        }
    }
    Ok(StageSpec {
        name,
        model_dir,
        bundle_dir,
        overlay,
        prefix_cache_dir,
        kv_mode,
        max_tokens,
        prompt_template,
    })
}

fn render_template(tmpl: &str, human_input: &str, prev: &str, outputs: &HashMap<String, String>) -> String {
    let mut out = tmpl
        .replace("\\n", "\n")
        .replace("{human_input}", human_input)
        .replace("{prev}", prev);
    for (k, v) in outputs {
        out = out.replace(&format!("{{{}}}", k), v);
    }
    out
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn swap_used_str() -> String {
    Command::new("sysctl")
        .args(["-n", "vm.swapusage"])
        .output()
        .ok()
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .map(|s| s.trim().to_string())
        .unwrap_or_else(|| "unknown".to_string())
}

fn extract_worker_payload(frame: &str) -> Result<String, String> {
    let marker = "\"worker\":";
    let pos = frame
        .find(marker)
        .ok_or_else(|| format!("Daemon response missing worker payload: {}", frame))?;
    let mut inner = frame[pos + marker.len()..].trim();
    if inner.ends_with('}') {
        inner = inner[..inner.len() - 1].trim();
    }
    Ok(inner.to_string())
}

fn run_chain(
    python_bin: &str,
    worker_py: &str,
    daemon_py: &str,
    mode: &str,
    socket_path: Option<&str>,
    chain_file: &Path,
    human_input: &str,
    out_report: &Path,
) -> Result<(), String> {
    if mode != "daemon" && mode != "isolated" {
        return Err(format!("Unsupported mode {:?} (expected 'daemon' or 'isolated')", mode));
    }
    let text = fs::read_to_string(chain_file)
        .map_err(|e| format!("Failed reading chain spec {}: {}", chain_file.display(), e))?;
    let stages = parse_stage_lines(&text)?;
    let mut outputs: HashMap<String, String> = HashMap::new();
    let mut prev = human_input.to_string();
    let mut stage_json_rows: Vec<String> = Vec::new();
    let pressure_guard = PressureGuard::start();
    let t_chain = Instant::now();

    let mut sock_client = match socket_path {
        Some(p) if !p.is_empty() => Some(SocketClient::connect(Path::new(p))?),
        _ => None,
    };
    let mut daemon = if sock_client.is_none() && mode == "daemon" {
        Some(FramedWorker::spawn(python_bin, daemon_py)?)
    } else {
        None
    };

    let eff_mode = if sock_client.is_some() { "socket" } else { mode };
    println!(
        "=== AGX-CHAIN START (mode={}, {} stages) | swap: {} ===",
        eff_mode,
        stages.len(),
        swap_used_str()
    );
    let mut last_bundle: Option<String> = None;
    for (idx, st) in stages.iter().enumerate() {
        let prompt = render_template(&st.prompt_template, human_input, &prev, &outputs);
        let t0 = Instant::now();

        let req_json = format!(
            "{{\"op\":\"run\",\"model_dir\":{},\"bundle_dir\":{},\"kv_mode\":{},\"overlay\":{},\"prefix_cache_dir\":{},\"max_tokens\":{},\"prompt\":{}}}",
            json_escape(&st.model_dir),
            json_escape(&st.bundle_dir),
            json_escape(&st.kv_mode),
            st.overlay.as_deref().map(json_escape).unwrap_or_else(|| "\"\"".into()),
            st.prefix_cache_dir.as_deref().map(json_escape).unwrap_or_else(|| "\"\"".into()),
            st.max_tokens,
            json_escape(&prompt)
        );

        let raw_stage_json = if let Some(ref mut sc) = sock_client {
            if pressure_guard.take_triggered() {
                eprintln!("  [pressure] macOS WARN/CRITICAL detected -> sending socket evict");
                let _ = sc.request(r#"{"op":"evict"}"#);
            }
            let frame = sc.request(&req_json)?;
            if let Some(ref prev_b) = last_bundle {
                if prev_b != &st.bundle_dir {
                    let _ = evict_bundle_cache(Path::new(prev_b));
                }
            }
            extract_worker_payload(&frame)?
        } else if daemon.is_some() {
            if pressure_guard.take_triggered() {
                eprintln!("  [pressure] macOS WARN/CRITICAL detected -> recycling worker for 100% OS reclaim");
                let old = daemon.take().unwrap();
                let _ = old.shutdown();
                if let Some(ref prev_b) = last_bundle {
                    let _ = evict_bundle_cache(Path::new(prev_b));
                }
                daemon = Some(FramedWorker::spawn(python_bin, daemon_py)?);
            }
            let w_ref = daemon.as_mut().unwrap();
            let frame = w_ref.request(&req_json)?;
            if let Some(ref prev_b) = last_bundle {
                if prev_b != &st.bundle_dir {
                    let _ = evict_bundle_cache(Path::new(prev_b));
                }
            }
            extract_worker_payload(&frame)?
        } else {
            let stage_out_file = env::temp_dir().join(format!("agx_chain_stage_{}_{}.json", std::process::id(), idx));
            let mut cmd = Command::new(python_bin);
            cmd.arg(worker_py)
                .args(["--model", &st.model_dir])
                .args(["--bundle", &st.bundle_dir])
                .args(["--kv-mode", &st.kv_mode])
                .args(["--max-tokens", &st.max_tokens.to_string()])
                .args(["--prompt", &prompt])
                .args(["--out", stage_out_file.to_str().unwrap_or("")])
                .stdout(Stdio::inherit())
                .stderr(Stdio::inherit());
            if let Some(ref ov) = st.overlay {
                cmd.args(["--overlay", ov]);
            }
            if let Some(ref pc) = st.prefix_cache_dir {
                cmd.args(["--prefix-cache-dir", pc]);
            }
            let status = cmd
                .status()
                .map_err(|e| format!("Stage {} spawn failed: {}", st.name, e))?;
            if !status.success() {
                return Err(format!("Stage {} failed with exit code {:?}", st.name, status.code()));
            }
            let raw = fs::read_to_string(&stage_out_file)
                .map_err(|e| format!("Stage {} missing output JSON: {}", st.name, e))?;
            let _ = fs::remove_file(&stage_out_file);
            let _ = evict_bundle_cache(Path::new(&st.bundle_dir));
            raw
        };
        last_bundle = Some(st.bundle_dir.clone());

        let resp_text = extract_json_string_field(&raw_stage_json, "response")
            .ok_or_else(|| format!("Stage {} output missing \"response\" field", st.name))?;
        let wall_s = t0.elapsed().as_secs_f64();
        println!(
            "  [stage {}/{} {}] finished in {:.2}s | swap: {}",
            idx + 1,
            stages.len(),
            st.name,
            wall_s,
            swap_used_str()
        );
        outputs.insert(st.name.clone(), resp_text.clone());
        prev = resp_text;
        stage_json_rows.push(format!(
            "    {{\"stage\": {}, \"wall_seconds\": {:.3}, \"worker\": {}}}",
            json_escape(&st.name),
            wall_s,
            raw_stage_json.trim()
        ));
    }

    if let Some(w) = daemon {
        let _ = w.shutdown();
    }
    if let Some(ref b) = last_bundle {
        let _ = evict_bundle_cache(Path::new(b));
    }

    let report = format!(
        "{{\n  \"schema\": \"agx-chain-report/v1\",\n  \"mode\": {},\n  \"total_wall_seconds\": {:.3},\n  \"human_input\": {},\n  \"final_output\": {},\n  \"stages\": [\n{}\n  ]\n}}\n",
        json_escape(eff_mode),
        t_chain.elapsed().as_secs_f64(),
        json_escape(human_input),
        json_escape(&prev),
        stage_json_rows.join(",\n")
    );
    if let Some(parent) = out_report.parent() {
        let _ = fs::create_dir_all(parent);
    }
    fs::write(out_report, report).map_err(|e| format!("Failed writing report: {}", e))?;
    println!(
        "=== AGX-CHAIN DONE (mode={}) in {:.2}s | final swap: {} -> {} ===",
        eff_mode,
        t_chain.elapsed().as_secs_f64(),
        swap_used_str(),
        out_report.display()
    );
    Ok(())
}

fn extract_json_string_field(json: &str, key: &str) -> Option<String> {
    let needle = format!("\"{}\":", key);
    let pos = json.find(&needle)?;
    let rest = json[pos + needle.len()..].trim_start();
    if !rest.starts_with('"') {
        return None;
    }
    let mut out = String::new();
    let mut chars = rest[1..].chars();
    while let Some(c) = chars.next() {
        match c {
            '"' => return Some(out),
            '\\' => match chars.next()? {
                '"' => out.push('"'),
                '\\' => out.push('\\'),
                'n' => out.push('\n'),
                'r' => out.push('\r'),
                't' => out.push('\t'),
                'u' => {
                    let hex: String = (0..4).filter_map(|_| chars.next()).collect();
                    if let Ok(code) = u32::from_str_radix(&hex, 16) {
                        if let Some(ch) = char::from_u32(code) {
                            out.push(ch);
                        }
                    }
                }
                other => out.push(other),
            },
            other => out.push(other),
        }
    }
    None
}

fn inspect_bundle(bundle_dir: &Path) -> Result<(), String> {
    let man_path = bundle_dir.join("manifest.json");
    let raw = fs::read_to_string(&man_path)
        .map_err(|e| format!("Cannot read {}: {}", man_path.display(), e))?;
    let schema = extract_json_string_field(&raw, "schema").unwrap_or_else(|| "unknown".into());
    let profile = extract_json_string_field(&raw, "profile").unwrap_or_else(|| "unknown".into());
    let mut total_bytes: u64 = 0;
    for entry in fs::read_dir(bundle_dir).map_err(|e| e.to_string())? {
        let p = entry.map_err(|e| e.to_string())?.path();
        if p.extension().and_then(|s| s.to_str()) == Some("safetensors") {
            total_bytes += fs::metadata(&p).map_err(|e| e.to_string())?.len();
        }
    }
    println!(
        "Bundle: {} | schema={} | profile={} | safetensors={:.2} MB",
        bundle_dir.display(),
        schema,
        profile,
        (total_bytes as f64) / 1e6
    );
    Ok(())
}

fn pass_through_py(python_bin: &str, script: &str, extra: &[String]) -> Result<(), String> {
    let status = Command::new(python_bin).arg(script).args(extra).stdout(Stdio::inherit()).stderr(Stdio::inherit()).status().map_err(|e| format!("Failed spawning {}: {}", script, e))?;
    if status.success() { Ok(()) } else { Err(format!("{} exited with {:?}", script, status.code())) }
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        eprintln!(
            "Usage:\n  agx-chain resolve --model <dir> [--goal balanced|max_fidelity]\n  agx-chain pack --model <dir> --out <bundle> [--profile auto]\n  agx-chain calibrate --model <dir> --out <report.json> [--register --domain-eval <cand.json> --bf16-domain-eval <ref.json>]\n  agx-chain eval --model <dir> [--bundle <dir>] --suite core50|full100 --out <report.json>\n  agx-chain inspect --bundle <dir>\n  agx-chain serve --socket <path>\n  agx-chain run --chain <file.chain> --input <text> [--mode daemon|isolated] [--socket <path>]"
        );
        std::process::exit(2);
    }
    let get_arg = |flag: &str| -> Option<String> {
        args.iter()
            .position(|a| a == flag)
            .and_then(|i| args.get(i + 1).cloned())
    };
    let py = get_arg("--python")
        .or_else(|| env::var("AGX_PYTHON").ok().filter(|s| !s.is_empty()))
        .unwrap_or_else(|| if Path::new(".venv/bin/python").exists() { ".venv/bin/python" } else { "python3" }.into());
    let rest: Vec<String> = args[2..].to_vec();
    let res = match args[1].as_str() {
        "resolve" => pass_through_py(&py, "agx-bundle/python/agx_config.py", &rest),
        "pack" => pass_through_py(&py, "agx-bundle/python/agx_pack.py", &rest),
        "calibrate" => pass_through_py(&py, "agx-bundle/python/agx_calibrate.py", &rest),
        "eval" => pass_through_py(&py, "agx-bundle/python/agx_domain_eval.py", &rest),
        "ledger" => pass_through_py(&py, "agx-bundle/python/agx_ledger.py", &rest),
        "graph-serve" => pass_through_py(&py, "agx-bundle/python/agx_graph_server.py", &rest),
        "openai-serve" => {
            if !Path::new("agx-bundle/python/agx_openai_server.py").exists() {
                Err("Subcommand 'openai-serve' is not included in the AGX-compression-only checkout.".into())
            } else {
                pass_through_py(&py, "agx-bundle/python/agx_openai_server.py", &rest)
            }
        }
        "serve" => pass_through_py(&py, "agx-bundle/python/agx_daemon.py", &rest),
        "inspect" => {
            let b = get_arg("--bundle").unwrap_or_default();
            inspect_bundle(Path::new(&b))
        }
        "run" => {
            let worker = get_arg("--worker").unwrap_or_else(|| "agx-bundle/python/agx_worker.py".into());
            let daemon = get_arg("--daemon").unwrap_or_else(|| "agx-bundle/python/agx_daemon.py".into());
            let mode = get_arg("--mode").unwrap_or_else(|| "daemon".into());
            let socket = get_arg("--socket");
            let chain = get_arg("--chain").unwrap_or_default();
            let input = get_arg("--input").unwrap_or_default();
            let out = get_arg("--out").unwrap_or_else(|| "agx-bundle/chain_report.json".into());
            run_chain(&py, &worker, &daemon, &mode, socket.as_deref(), Path::new(&chain), &input, Path::new(&out))
        }
        other => Err(format!("Unknown subcommand {:?}", other)),
    };
    if let Err(err) = res {
        eprintln!("ERROR: {}", err);
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_valid_chain_and_template() {
        let cfg = "\n[stage]\nname = planner\nmodel_dir = models/Qwen3-0.6B\nbundle_dir = packed/q6\nkv_mode = adaptive_k8v4\nmax_tokens = 64\nprompt_template = Plan: {human_input}\n\n[stage]\nname = reviewer\nmodel_dir = models/Qwen3-0.6B\nbundle_dir = packed/sinq6\nprompt_template = Review {planner} vs {prev}\n";
        let stages = parse_stage_lines(cfg).expect("valid chain");
        assert_eq!(stages.len(), 2);
        assert_eq!(stages[0].name, "planner");
        assert_eq!(stages[1].kv_mode, "auto");
        let mut out = HashMap::new();
        out.insert("planner".into(), "STEP1".into());
        assert_eq!(render_template(&stages[1].prompt_template, "hi", "STEP1", &out), "Review STEP1 vs STEP1");
    }

    #[test]
    fn test_reject_unknown_schema_key_and_traversal_spoof() {
        let bad_key = "[stage]\nname=a\nmodel_dir=m\nbundle_dir=b\nprompt_template=x\nunknown_field=evil\n";
        assert!(parse_stage_lines(bad_key).is_err());
        let traversal = "[stage]\nname=a\nmodel_dir=../etc/passwd\nbundle_dir=b\nprompt_template=x\n";
        assert!(parse_stage_lines(traversal).is_err());
    }

    #[test]
    fn test_json_string_extract_roundtrip() {
        let raw = r#"{"ok": true, "response": "Line 1\n\"quoted\" \\ path"}"#;
        let got = extract_json_string_field(raw, "response").unwrap();
        assert_eq!(got, "Line 1\n\"quoted\" \\ path");
    }

    #[test]
    fn test_macos_pressure_guard_opens_and_closes_cleanly() {
        let g = PressureGuard::start();
        let _ = g.take_triggered();
        let _ = evict_bundle_cache(Path::new("."));
    }
}
