"""Zero-`transformers` Fast Rust Tokenizer Wrapper (`tokenizers.Tokenizer`).

Loads `tokenizer.json` directly via HuggingFace's Rust `tokenizers` crate (`~22 ms` import vs
`1,563 ms` for `import transformers`!) and provides model-agnostic chat formatting and stop-ID
detection across Qwen3/ChatML, Llama-3, Gemma, DeepSeek, and GLM families.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import List, Optional, Set

import tokenizers


class FastAGXTokenizer:
    """Drop-in fast tokenizer compatible with `encode()`, `decode()`, `eos_token_id`, `stop_ids`."""

    def __init__(self, model_dir: Path) -> None:
        self.model_dir = model_dir
        tj = model_dir / "tokenizer.json"
        if not tj.exists():
            raise FileNotFoundError(f"Missing tokenizer.json in {model_dir}")
        self._tok = tokenizers.Tokenizer.from_file(str(tj))

        tcfg = json.loads((model_dir / "tokenizer_config.json").read_text()) if (model_dir / "tokenizer_config.json").exists() else {}
        mcfg = json.loads((model_dir / "config.json").read_text()) if (model_dir / "config.json").exists() else {}
        gcfg = json.loads((model_dir / "generation_config.json").read_text()) if (model_dir / "generation_config.json").exists() else {}

        self.model_type = str(mcfg.get("model_type", "")).lower()
        self.chat_template = str(tcfg.get("chat_template") or "")

        stops: Set[int] = set()
        for src in (gcfg.get("eos_token_id"), mcfg.get("eos_token_id")):
            if isinstance(src, int):
                stops.add(src)
            elif isinstance(src, list):
                for x in src:
                    if isinstance(x, int):
                        stops.add(x)
        eos_tok = tcfg.get("eos_token")
        if isinstance(eos_tok, dict):
            eos_tok = eos_tok.get("content")
        if isinstance(eos_tok, str):
            eid = self._tok.token_to_id(eos_tok)
            if eid is not None:
                stops.add(int(eid))
        for tok_str in ("<|im_end|>", "<|endoftext|>", "<|eot_id|>", "<end_of_turn>", "<|user|>", "<|observation|>", "<｜end▁of▁sentence｜>", "<|EOT|>"):
            tid = self._tok.token_to_id(tok_str)
            if tid is not None:
                stops.add(int(tid))

        self.eos_token_id: Optional[int] = min(stops) if stops else None
        self.stop_ids: Set[int] = stops

    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        return list(self._tok.encode(text, add_special_tokens=add_special_tokens).ids)

    def decode(self, ids: List[int], skip_special_tokens: bool = True) -> str:
        return self._tok.decode(ids, skip_special_tokens=skip_special_tokens)

    def format_chat_ids(self, prompt: str, enable_thinking: bool = False) -> List[int]:
        """Format a single-turn user prompt cleanly for any major open-weight family."""
        mt = self.model_type
        tpl = self.chat_template
        if "<｜User｜>" in tpl:
            # DeepSeek-R1-Distill (both Qwen2 and Llama-3 backbones!)
            suffix = "<think>\n" if enable_thinking else "<think>\n</think>\n"
            text = f"<｜begin▁of▁sentence｜><｜User｜>{prompt}<｜Assistant｜>{suffix}"
            return self.encode(text, add_special_tokens=False)
        if "qwen3" in mt:
            suffix = "" if enable_thinking else "<think>\n\n</think>\n\n"
            text = f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n{suffix}"
            return self.encode(text, add_special_tokens=False)
        if "<|user|>" in tpl or "glm" in mt:
            is_z1 = ("<think>" in tpl) or ("z1" in self.model_dir.name.lower())
            suffix = "<think>\n" if (enable_thinking and is_z1) else ("<think>\n</think>\n" if is_z1 else "")
            text = f"[gMASK]<sop><|user|>\n{prompt}<|assistant|>\n{suffix}"
            return self.encode(text, add_special_tokens=False)
        if "<|im_start|>" in tpl or "qwen2" in mt:
            text = f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"
            return self.encode(text, add_special_tokens=False)
        if "<|start_header_id|>" in tpl or "llama" in mt:
            text = (
                "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n"
                f"{prompt}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
            )
            return self.encode(text, add_special_tokens=False)
        if "<start_of_turn>" in tpl or "gemma" in mt:
            text = f"<bos><start_of_turn>user\n{prompt}<end_of_turn>\n<start_of_turn>model\n"
            return self.encode(text, add_special_tokens=False)
        return self.encode(prompt, add_special_tokens=True)

    def format_messages(self, messages: List[dict], enable_thinking: bool = False) -> List[int]:
        """Format OpenAI multi-turn `[{role, content}, ...]` preserving distinct system/user/assistant roles."""
        mt = self.model_type
        tpl = self.chat_template
        sys_parts: List[str] = []
        turns: List[tuple[str, str]] = []
        for m in messages:
            role = str(m.get("role", "user")).strip().lower()
            content = m.get("content", "")
            if isinstance(content, list):
                content = "\n".join(str(c.get("text", "")) for c in content if isinstance(c, dict))
            text = str(content).strip()
            if not text:
                continue
            if role == "system":
                sys_parts.append(text)
            elif role in ("user", "assistant"):
                turns.append((role, text))
            else:
                turns.append(("user", text))
        sys_txt = "\n\n".join(sys_parts)
        if not turns:
            turns = [("user", sys_txt or "Hello")]
            sys_txt = ""

        if "<｜User｜>" in tpl:
            # DeepSeek-R1-Distill (official template: BOS + system + <｜User｜>u<｜Assistant｜>a<｜end▁of▁sentence｜>...)
            parts = ["<｜begin▁of▁sentence｜>"]
            if sys_txt:
                parts.append(sys_txt)
            for role, text in turns:
                if role == "user":
                    parts.append(f"<｜User｜>{text}")
                else:
                    parts.append(f"<｜Assistant｜>{text}<｜end▁of▁sentence｜>")
            suffix = "<think>\n" if enable_thinking else "<think>\n</think>\n"
            parts.append(f"<｜Assistant｜>{suffix}")
            return self.encode("".join(parts), add_special_tokens=False)

        if "<|user|>" in tpl or "glm" in mt:
            is_z1 = ("<think>" in tpl) or ("z1" in self.model_dir.name.lower())
            parts = ["[gMASK]<sop>"]
            if sys_txt:
                parts.append(f"<|system|>\n{sys_txt}")
            for role, text in turns:
                parts.append(f"<|{role}|>\n{text}")
            suffix = "<think>\n" if (enable_thinking and is_z1) else ("<think>\n</think>\n" if is_z1 else "")
            parts.append(f"<|assistant|>\n{suffix}")
            return self.encode("".join(parts), add_special_tokens=False)

        if "qwen3" in mt or "<|im_start|>" in tpl or "qwen2" in mt:
            parts = []
            if sys_txt:
                parts.append(f"<|im_start|>system\n{sys_txt}<|im_end|>\n")
            for role, text in turns:
                parts.append(f"<|im_start|>{role}\n{text}<|im_end|>\n")
            suffix = ("" if enable_thinking else "<think>\n\n</think>\n\n") if "qwen3" in mt else ""
            parts.append(f"<|im_start|>assistant\n{suffix}")
            return self.encode("".join(parts), add_special_tokens=False)

        if "<|start_header_id|>" in tpl or "llama" in mt:
            parts = ["<|begin_of_text|>"]
            if sys_txt:
                parts.append(f"<|start_header_id|>system<|end_header_id|>\n\n{sys_txt}<|eot_id|>")
            for role, text in turns:
                parts.append(f"<|start_header_id|>{role}<|end_header_id|>\n\n{text}<|eot_id|>")
            parts.append("<|start_header_id|>assistant<|end_header_id|>\n\n")
            return self.encode("".join(parts), add_special_tokens=False)

        # Fallback: single-turn prompt formatter
        combined = f"{sys_txt}\n\n{turns[-1][1]}" if sys_txt else turns[-1][1]
        return self.format_chat_ids(combined, enable_thinking=enable_thinking)
