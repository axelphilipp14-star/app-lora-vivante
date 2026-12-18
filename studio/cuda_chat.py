"""
Moteur de chat local pour PC Windows/Linux avec GPU Nvidia (PyTorch CUDA + PEFT).
Même interface que LocalLoraChatEngine (MLX) :
- Chargement à la demande + déchargement automatique après 5 min d'inactivité
- Curseur force LoRA α en direct (modification de module.scaling en mémoire, 0 rechargement)
- Streaming SSE token par token via TextIteratorStreamer
"""

from __future__ import annotations

import gc
import json
import re
import threading
import time
from pathlib import Path
from typing import Any, Iterator

DEFAULT_HF_MODEL = "Qwen/Qwen3-1.7B"


def _strip_think(text: str) -> str:
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()


class CudaLoraChatEngine:
    def __init__(
        self,
        peft_adapter_dir: Path | None = None,
        hf_model_id: str = DEFAULT_HF_MODEL,
    ) -> None:
        self.peft_adapter_dir = Path(peft_adapter_dir) if peft_adapter_dir else None
        self.mlx_model_id = hf_model_id  # clé d'identité commune utilisée par EnginePool
        self.hf_model_id = hf_model_id
        self._lock = threading.Lock()
        self._model: Any = None
        self._tokenizer: Any = None
        self._base_scalings: dict[int, float] = {}
        self.status = "unloaded"
        self.last_used_ts = time.time()

    def info(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "backend": "cuda",
            "model_id": self.hf_model_id,
            "base_loaded": self._model is not None,
        }

    def unload(self) -> None:
        with self._lock:
            self._model = None
            self._tokenizer = None
            self._base_scalings.clear()
            self.status = "unloaded"
        gc.collect()
        try:
            import torch  # type: ignore

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def unload_if_idle(self, timeout_s: float) -> bool:
        if self._model is not None and (time.time() - self.last_used_ts) >= timeout_s:
            self.unload()
            return True
        return False

    def load_or_swap_adapter(self, adapter_dir: Path) -> None:
        import torch  # type: ignore
        from peft import PeftModel  # type: ignore
        from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore

        adapter_dir = Path(adapter_dir)
        with self._lock:
            self.status = "loading"
            if self._model is None:
                device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
                dtype = torch.float16 if device.type == "cuda" else torch.float32
                self._tokenizer = AutoTokenizer.from_pretrained(self.hf_model_id)
                if self._tokenizer.pad_token is None:
                    self._tokenizer.pad_token = self._tokenizer.eos_token
                base = AutoModelForCausalLM.from_pretrained(self.hf_model_id, torch_dtype=dtype).to(device)
                self._model = PeftModel.from_pretrained(base, str(adapter_dir))
                self._model.eval()
            else:
                if hasattr(self._model, "load_adapter"):
                    self._model.load_adapter(str(adapter_dir), adapter_name="default", is_trainable=False)
                    self._model.set_adapter("default")

            self._base_scalings.clear()
            for mod in self._model.modules():
                if hasattr(mod, "scaling") and isinstance(mod.scaling, dict) and "default" in mod.scaling:
                    self._base_scalings[id(mod)] = float(mod.scaling["default"])

            self.peft_adapter_dir = adapter_dir
            self.status = "ready"
            self.last_used_ts = time.time()

    def _apply_alpha(self, alpha_mult: float) -> None:
        if self._model is None:
            return
        for mod in self._model.modules():
            base = self._base_scalings.get(id(mod))
            if base is not None and isinstance(mod.scaling, dict):
                mod.scaling["default"] = base * float(alpha_mult)

    def _build_prompt(self, user_message: str, messages: list[dict[str, str]] | None) -> str:
        msgs = list(messages) if messages else [{"role": "user", "content": user_message}]
        if hasattr(self._tokenizer, "apply_chat_template") and getattr(self._tokenizer, "chat_template", None):
            try:
                return self._tokenizer.apply_chat_template(
                    msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
                )
            except TypeError:
                return self._tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        return "\n".join(f"{m['role']}: {m['content']}" for m in msgs) + "\nassistant:"

    def generate(
        self,
        user_message: str = "",
        alpha_mult: float = 1.0,
        max_tokens: int = 160,
        rank_k: int | None = None,
        mix_adapter_dir: Path | None = None,
        mix_weight: float = 0.0,
        messages: list[dict[str, str]] | None = None,
    ) -> dict[str, Any]:
        import torch  # type: ignore

        with self._lock:
            self.last_used_ts = time.time()
            self._apply_alpha(alpha_mult)
            prompt = self._build_prompt(user_message, messages)
            inputs = self._tokenizer(prompt, return_tensors="pt").to(self._model.device)
            t0 = time.time()
            with torch.no_grad():
                out = self._model.generate(
                    **inputs,
                    max_new_tokens=int(max_tokens),
                    do_sample=False,
                    pad_token_id=self._tokenizer.pad_token_id,
                )
            dt = max(1e-3, time.time() - t0)
            new_ids = out[0, inputs["input_ids"].shape[1] :]
            text = _strip_think(self._tokenizer.decode(new_ids, skip_special_tokens=True))
            return {
                "text": text,
                "tokens": int(len(new_ids)),
                "tok_per_s": round(len(new_ids) / dt, 1),
                "alpha_mult": float(alpha_mult),
            }

    def stream_generate(
        self,
        user_message: str = "",
        alpha_mult: float = 1.0,
        max_tokens: int = 160,
        rank_k: int | None = None,
        mix_adapter_dir: Path | None = None,
        mix_weight: float = 0.0,
        messages: list[dict[str, str]] | None = None,
    ) -> Iterator[dict[str, Any]]:
        import torch  # type: ignore
        from transformers import TextIteratorStreamer  # type: ignore

        with self._lock:
            self.last_used_ts = time.time()
            self._apply_alpha(alpha_mult)
            prompt = self._build_prompt(user_message, messages)
            inputs = self._tokenizer(prompt, return_tensors="pt").to(self._model.device)
            streamer = TextIteratorStreamer(
                self._tokenizer, skip_prompt=True, skip_special_tokens=True
            )
            gen_kwargs = {
                **inputs,
                "max_new_tokens": int(max_tokens),
                "do_sample": False,
                "pad_token_id": self._tokenizer.pad_token_id,
                "streamer": streamer,
            }

            def _run():
                with torch.no_grad():
                    self._model.generate(**gen_kwargs)

            th = threading.Thread(target=_run, daemon=True)
            t0 = time.time()
            th.start()
            n_chunks = 0
            for piece in streamer:
                if piece:
                    n_chunks += 1
                    yield {"token": piece}
            th.join()
            dt = max(1e-3, time.time() - t0)
            yield {
                "done": True,
                "alpha_mult": float(alpha_mult),
                "tok_per_s": round(n_chunks / dt, 1),
            }
