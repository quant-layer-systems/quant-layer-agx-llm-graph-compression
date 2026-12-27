# AGX Unified Bundle Framework (`agx-bundle/`)

Production scaffold unifying the proven winners of Experiments 1, 2, and 3 into one
model-agnostic Apple Silicon package (0 custom Metal shaders, pure-std Rust orchestrator):

- **`chain-rs/` (`agx-chain` binary — pure Rust stdlib, 0 crate deps):**
  - Spawns each multi-model chain stage in an **isolated OS worker process**, ensuring macOS reclaims 100% of RAM & Metal buffers (`0.00 MB` residual) between models.
  - Closed-world `.chain` schema validator + path-traversal refusal + macOS `sysctl vm.swapusage` audit.
  - Subcommands: `agx-chain inspect --bundle <dir>` and `agx-chain run --chain <file.chain> --input "..." --out <report.json>`.
- **`python/agx_pack.py` — Universal Streaming `.agx` Model Compiler:**
  - Works across **any** HF BF16 model (`Qwen`, `GLM`, `DeepSeek`, `Gemma`, `Llama`).
  - Streams 1 tensor at a time (~50 MB RAM peak even on 16–30 GB checkpoints), auto-deduplicates tied `lm_head.weight` via SHA-256, and packs `sinq_q6` (sharpest, `KL45=0.021`), `sinq_mix_q6_q5` (tightest, `2.62x`), `sinq_q5`, or `apple_q6`.
- **`python/agx_worker.py` — Universal Isolated Runtime Worker:**
  - Hooks `mlx_lm.models.base.scaled_dot_product_attention` universally so **every** model family inherits Experiment 2's zero-custom-Metal **`AdaptiveSinkAsymKVCache` (`Sink4 + rotated K8/V4`)** automatically.
  - Auto-routes Experiment 3B's `152.8 KB` switchable **`HumanGraphAdapter` overlay** ONLY when graph phrases or `[GRAPH_OUT]` are present (`0.0000` drift on normal chats).
  - Logs macOS Activity Monitor `AM_Mem`, `MLX_pk`, `KV_mb`, `tok/s`, and `post_unload_mlx_delta_mb`.

## Verified 50-Task Production Champions (`Qwen/Qwen3-0.6B`, Apple M1 Pro, Isolated OS Processes)
*(Zero custom Metal shaders, zero calibration data, 13.8-second pack time — `results/strict50_summary.json`)*

| Metric | Untouched BF16 | Apple `mlx_q6` | Apple `apple_q6_kv8` | **`zsinq_mix_edge` (Tightest+Fastest)** | **`zsinq_q6_edge` (6-bit Fast)** | **`fsinq_q6_v2` (Max Fidelity)** |
|---|---:|---:|---:|---:|---:|---:|
| **Disk Weights** | `1,192.1 MB` | `484.4 MB` | `484.4 MB` | **`453.0 MB` (`2.63x`)** | **`484.5 MB` (`2.46x`)** | **`484.9 MB` (`2.46x`)** |
| **Activity Monitor Peak (`AM_pk`)** | `3,121.6 MB` | `2,368.7 MB` | `1,470.1 MB` | **`1,405.1 MB` (`2.22x` less!)** | `1,435.5 MB` (`2.17x`) | **`1,413.5 MB` (`2.21x`)** |
| **Peak Metal GPU (`MLX_pk`)** | `2,699.4 MB` | `2,113.3 MB` | `1,104.4 MB` | **`1,015.4 MB` (`2.66x` less!)** | `1,046.6 MB` (`2.58x`) | **`1,033.8 MB` (`2.61x`)** |
| **2K Physical KV RAM** | `234.9 MB` | `234.9 MB` | `124.8 MB` | **`75.5 MB` (`3.11x`!)** | **`75.5 MB` (`3.11x`!)** | **`75.5 MB` (`3.11x`!)** |
| **Decode Speed** | `86.4 tok/s` | `135.1 tok/s` | `96.3 tok/s` | **`173.7 tok/s` (`2.01x` vs BF16!)** | **`171.1 tok/s` (`1.98x`!)** | **`157.5 tok/s` (`1.82x`!)** |
| **45-Task KL Divergence** | `0.0000` | `0.0348` | `0.1617` *(FAIL)* | **`0.0457` (PASS)** | **`0.0237` (PASS)** | **`0.0215` (PASS)** |
| **45-Task Top-1 Match** | `100.0%` | `93.3%` | `91.1%` | **`95.6%`** | `93.3%` | **`97.8%` (ties `mlx_q8`!)** |
| **50-Task Smartness (`M/C/R`)** | `29/45` (`M6 C10 R13`) | `29/45` (`M7 C10 R12`) | `30/45` (`M8 C9 R13`) | **`31/45` (`M7 C10 R14`!)** | **`30/45` (`M7 C10 R13`)** | **`29/45` (`M6 C10 R13`)** |
| **5-Win Prose `ppl_x` / 2K Needle** | `1.0000` / OK | `0.9654` / OK | `0.9654` / OK | **`1.0133` / OK -> STRICT PASS** | **`0.9728` / OK -> STRICT PASS** | **`0.9825` / OK -> STRICT PASS** |

### Locked v4 Architecture — Config-Driven & Ultra-Low-Latency (Zero Custom Metal)
- **Config-Driven Profile Registry (`profiles/registry.json` + `python/agx_config.py`):** Closed-world validated schema (`agx-profile-registry/v1`) auto-detects any HF model's family, architecture (`dense`/`moe`), param tier, and Mac RAM, embedding the resolved `runtime_config` directly inside each `.agx` bundle's `manifest.json` (`VERIFIED` vs `UNVERIFIED_CANDIDATE`).
- **Universal Strict-Gate Calibrator (`python/agx_calibrate.py`):** Automatically evaluates any new family/size (`Qwen3-8B`, `Llama`, `DeepSeek`, `Gemma`, `GLM`) in isolated OS processes against `KL <= 0.05`, `ppl_x <= 1.02`, `2K needle`, and `unload_delta <= 0.05 MB` — promoting only dual-suite strict-PASS winners (`zsinq_q6` & `fsinq_q6` pass BOTH the 50-task suite AND 16 unseen prompts; `zsinq_mix` remains explicit opt-in after `KL16 = 0.0863` on unseen prompts).
- **Layer 0 — OS Pressure & Uncached I/O (`chain-rs/src/pressure.rs`):** Pure-std macOS `DISPATCH_SOURCE_TYPE_MEMORYPRESSURE` + `fcntl(F_NOCACHE)` keeps swap growth at **`+0.00 MB`**.
- **Layer 1 — Framed Stdio & Warm Unix Socket Transport (`chain-rs/src/transport.rs` + `python/agx_daemon.py` + `python/agx_telemetry.py` + `python/agx_tokenizer.py`):** Pure-Rust `tokenizers`, `0.16 ms` kernel `proc_pid_rusage(V4)` telemetry (`883x` faster than `footprint -p`), `0.00s` hot residency, and `50 ms` zero-residue hot-swaps cut our 3-stage, 2-model chain **`7.11s` (v1) -> `3.02s` (cold daemon) -> `1.05s` (warm Unix socket, `42 ms` TTFT, `1,049 MB` peak RAM, `0.00 MB` residue)!**
- **Layer 2 — Pre-Allocated Granule FWHT Adaptive KV + L1/L2 Prefix Cache (`python/prefix_kv.py`):** Matches native Apple `KVCache` speed (`203.8` vs `203.8 tok/s`) while holding 2K KV at **`75.5 MB` (`3.11x`)** and cutting warm 2K TTFT **`35.1x` (`1,742.6 ms -> 49.7 ms`)**.
- **Layer 3 — Device-Resident Double-Buffered Async Decode (`python/agx_decode.py`):** Drops BF16->FP32 vocab casts and pipelines `mx.async_eval` -> **`200–206 tok/s`** (**`2.38x` vs BF16, `+52%` vs Apple `mlx_q6`**, bit-exact).
- **Layer 4 — `ZERO-SINQ` Algebraic Folding (`python/agx_pack.py`):** Turns 6/7 linears per block into plain native Apple `nn.QuantizedLinear`.

### Seamless Unified CLI (`agx-chain`)
```bash
BIN=agx-bundle/chain-rs/target/release/agx-chain
$BIN resolve   --model models/Qwen3-8B                                    # Inspect family/tier & calibration status (0 RAM)
$BIN calibrate --model models/Qwen3-8B --out profiles/qwen3_8b.json       # Strict-gate discovery for any new model/family
$BIN pack      --model models/Qwen3-0.6B --out packed/q06 --profile auto  # Auto-packs & embeds runtime_config
$BIN serve     --socket .scratch/agx.sock                                 # Optional warm Unix socket server (~1.05s chains!)
$BIN run       --chain agx-bundle/chains/demo_3stage.chain --input "..."  # Default framed daemon (or --socket / --mode isolated)
```

## Quick Start
```bash
# 1. Build Rust orchestrator (0 external crates, <1s build)
cargo build --release --manifest-path agx-bundle/chain-rs/Cargo.toml

# 2. Pack .agx bundles (~15s each on Qwen3-0.6B)
.venv/bin/python agx-bundle/python/agx_pack.py --model models/Qwen3-0.6B --out packed/Qwen3-0.6B-agx-zsinq-q6 --profile zsinq_q6
.venv/bin/python agx-bundle/python/agx_pack.py --model models/Qwen3-0.6B --out packed/Qwen3-0.6B-agx-zsinq-mix --profile zsinq_mix

# 3. Inspect bundle & run 3-stage zero-residue chain (Graph Policy -> Coder -> Reviewer)
agx-bundle/chain-rs/target/release/agx-chain inspect --bundle packed/Qwen3-0.6B-agx-zsinq-q6
agx-bundle/chain-rs/target/release/agx-chain run \
  --chain agx-bundle/chains/demo_3stage.chain \
  --input "Write a concise Python function is_prime(n)." \
  --out agx-bundle/chain_demo_report.json
```
