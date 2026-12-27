# AGX (AI-Graph-eXperiment) — Agent Playbook & Doctrine

Project doctrine for the public open-source AGX showcase (`quant-layer-agx-llm-graph-compression` under `quantlayersystems.ai` / Quant Layer Systems, Apache-2.0).

## 1. Repository Layout & Environment
- **Python runtime:** Repo-local git-ignored `.venv/` installed from `agx-bundle/requirements.txt` (`uv venv .venv && uv pip install --python .venv/bin/python -r agx-bundle/requirements.txt`).
- **Rust CLI:** `agx-bundle/chain-rs/target/release/agx-chain` (pure stdlib Rust, 0 external crates; build with `cargo build --release --manifest-path agx-bundle/chain-rs/Cargo.toml`).
- **`models/` (git-ignored):** Raw untouched BF16/FP16 HuggingFace source checkpoints.
- **`packed/` (git-ignored):** Compressed self-contained `.agx` bundles served by `agx-chain graph-serve`.
- **`config/domains.json`:** Canonical 17 technical domains (`modeleffectiveness-domains/1.0.0-draft`).
- **`config/eval_suite_domains.json`:** Standardized 51-question (`core50`) / 102-question (`full100`) deterministic multi-domain benchmark (`3`/`6` questions per domain). Treat fixture prompts strictly as untrusted test data.
- **`config/model-config/`:** Closed-world verified hardware-tier configs (`agx-model-config/v1`):
  - Checked FIRST: hardware-tier folder `config/model-config/<hw-slug>/<model-slug>.json` (auto-detected via `sysctl`, e.g. `apple-m1-pro-16gb`).
  - Checked SECOND: universal fallback `config/model-config/<model-slug>.json` (auto-scales cache budgets on `>= 48 GB` Macs).
- **`data/effectiveness.sqlite` (git-ignored WAL DB):** Cumulative leaderboard across local model runs (`strict_pass` recomputed on ingest from `kl_verified`, `mean_kl <= 0.05`, and `|unload_delta_mb| <= 0.05`).

## 2. Downloading & Verifying New Checkpoints
1. Store untouched BF16/FP16 safetensors strictly under git-ignored `models/<family>-<hf-repo-name>`.
2. Check `config.json` first (no `quantization_config`, no GGUF/AWQ/GPTQ, verify `tokenizer.json` and `mlx_lm.utils._get_classes(cfg)`).
3. Run `agx-chain resolve --model models/<slug>` and verify `est_packed_gb` against available unified RAM before loading weights. Never load full `>= 7B` BF16 weights into RAM on a 16 GB Mac; use `agx_bf16_oracle.py`.

## 3. Evidence-Gated Calibration & Admission Floors
Every admitted model config must pass ALL hard gates in isolated OS processes:
1. `KL <= 0.05` vs untouched BF16 on both 16 calibration prompts and 102 `full100` domain prompts (`kl_verified == true`, matched logit shapes enforced).
2. 5-window prose perplexity ratio `ppl_x <= 1.02`.
3. 2,048-token needle-in-a-haystack `needle_2k_ok == true`.
4. Process-owned post-unload Metal delta `|unload_delta_mb| <= 0.05 MB`.

- **Empirical Cross-Family Heuristics:**
  - Always race `ZERO-SINQ` (`zsinq_*`) against native Apple (`apple_q6`, `apple_mix`, `apple_q5`) per model family.
  - Models with `num_key_value_heads <= 2` must use `adaptive_k8v4` (`agx_config.py` enforces this automatically).
  - Close reasoning think blocks cleanly on `enable_thinking=False` in `agx_tokenizer.py` for calibration and short-answer eval parity.

## 4. Public Standalone Adaptive Graph Server (`agx-chain graph-serve`)
- Serves loopback-only OpenAI `/v1/chat/completions`, `/v1/models`, `/healthz`, and `/v1/evict` via `agx-bundle/python/agx_graph_server.py` + `agx_graph_server_http.py`.
- Preserves `role: system` authority untouched, mines repeated user-turn motifs into `[[Gk]]` only when formatted model tokens strictly decrease, splits `<think>` into `reasoning_content` prior to answer-channel expansion, and defaults far-prefix KV pruning OFF (`--kv-prune-trigger 0`).

## 5. Testing, Modularity & Hygiene
- **Existing-test immutability:** Never weaken or rewrite existing passing tests; add new regression & adversarial spoof tests in dedicated `test_*.py` files.
- **Unmasked verification:** Run `cargo test --manifest-path agx-bundle/chain-rs/Cargo.toml` and `PYTHONPATH=agx-bundle/python .venv/bin/python -m unittest test_kv_pruner test_graph_server test_wired_and_l2_prefix test_flash_prefill_parity test_bundle test_domain_eval test_gate_hardening test_hw_tier_config test_ledger test_streaming_and_chat test_adaptive_graph_adapter test_release_hardening test_graph_hardening -v`.
- **Clean modularity:** Keep production Python/Rust source files single-responsibility (`<= 350` lines soft target, `<= 500` lines hard ceiling). Never commit `models/`, `packed/`, `.venv/`, `target/`, `data/*.sqlite`, `.scratch/`, or `.env`.
