"""Hugging Face transformers backend: batched greedy generation with the model's own chat template and tools.

Built for Kaggle T4 GPUs (16 GB, no bfloat16). Weights in float16, 8-bit (LLM.int8) or 4-bit NF4 via bitsandbytes.
device="auto" splits a model that does not fit on one GPU across all visible GPUs (layer by layer).

Every batched call is recorded in self.trace (batch size, real and padded tokens, seconds), which the systems
benchmark (sysbench.py) turns into throughput and padding-waste figures.
"""
from __future__ import annotations

import time

from .agent import GenResult

QUANTS = ("fp16", "int8", "nf4")


class HFBackend:
    def __init__(self, model_id: str, device: int | str = 0, load_in_4bit: bool = False, batch_size: int = 16,
                 max_new_tokens: int = 384, quant: str | None = None, sort_by_length: bool = True,
                 max_memory: dict | None = None):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

        self.torch = torch
        self.model_id = model_id
        self.quant = quant or ("nf4" if load_in_4bit else "fp16")
        if self.quant not in QUANTS:
            raise ValueError(f"quant must be one of {QUANTS}, not {self.quant!r}")
        self.batch_size = batch_size
        self.sort_by_length = sort_by_length
        self.trace: list[dict] = []
        self.tok = AutoTokenizer.from_pretrained(model_id)
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token

        if device == "auto":
            kwargs = {"device_map": "auto"}
            if max_memory:
                kwargs["max_memory"] = max_memory
        else:
            kwargs = {"device_map": {"": device}}
        if self.quant != "fp16":
            from transformers import BitsAndBytesConfig
            kwargs["quantization_config"] = (
                BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                   bnb_4bit_compute_dtype=torch.float16)
                if self.quant == "nf4" else BitsAndBytesConfig(load_in_8bit=True))
        try:
            self.model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float16, **kwargs)
        except TypeError:  # older transformers versions call it torch_dtype
            self.model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float16, **kwargs)
        self.model.eval()

        device_map = getattr(self.model, "hf_device_map", None) or {"": device}
        self.devices = sorted({d for d in device_map.values() if isinstance(d, int)}) or [0]

        eos = self.model.generation_config.eos_token_id
        self.eos_ids = set(eos if isinstance(eos, list) else [eos]) | {self.tok.eos_token_id}
        # transformers fills unset fields from the model's generation_config.json (Qwen2.5: repetition_penalty 1.05),
        # so take it from there explicitly; vllm_bench reads the same value, keeping the two engines comparable
        self.repetition_penalty = float(getattr(self.model.generation_config, "repetition_penalty", None) or 1.0)
        self.gen_cfg = GenerationConfig(max_new_tokens=max_new_tokens, do_sample=False,
                                        repetition_penalty=self.repetition_penalty,
                                        eos_token_id=sorted(self.eos_ids), pad_token_id=self.tok.pad_token_id)

    # ------------------------------------------------------------------ memory
    def weights_gb(self) -> float:
        return self.model.get_memory_footprint() / 1e9

    def reset_peak_memory(self) -> None:
        for d in self.devices:
            self.torch.cuda.reset_peak_memory_stats(d)

    def peak_memory_gb(self) -> float:
        return sum(self.torch.cuda.max_memory_allocated(d) for d in self.devices) / 1e9

    def close(self) -> None:
        import gc
        del self.model
        gc.collect()
        self.torch.cuda.empty_cache()

    # ------------------------------------------------------------------ generation
    def render(self, conversation: list[dict], tools: list[dict]) -> str:
        return self.tok.apply_chat_template(conversation, tools=tools, add_generation_prompt=True, tokenize=False)

    def generate(self, conversations: list[list[dict]], tools: list[dict]) -> list[GenResult]:
        prompts = [self.render(c, tools) for c in conversations]
        order = list(range(len(prompts)))
        if self.sort_by_length:  # similar lengths in one batch, less padding
            order.sort(key=lambda i: len(prompts[i]))
        results: list[GenResult | None] = [None] * len(prompts)
        for start in range(0, len(order), self.batch_size):
            chunk = order[start:start + self.batch_size]
            for i, r in zip(chunk, self._generate_chunk([prompts[i] for i in chunk])):
                results[i] = r
        return results  # type: ignore[return-value]

    def _sync(self) -> None:
        for d in self.devices:
            self.torch.cuda.synchronize(d)

    def _generate_chunk(self, texts: list[str]) -> list[GenResult]:
        torch = self.torch
        try:
            enc = self.tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(self.model.device)
            self._sync()
            t0 = time.perf_counter()
            with torch.inference_mode():
                out = self.model.generate(**enc, generation_config=self.gen_cfg)
            self._sync()
            elapsed = time.perf_counter() - t0
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if len(texts) == 1:
                raise
            half = len(texts) // 2  # retry in two smaller batches
            return self._generate_chunk(texts[:half]) + self._generate_chunk(texts[half:])

        in_len = enc["input_ids"].shape[1]
        new_tokens = out[:, in_len:].tolist()
        results = []
        for row, ids in enumerate(new_tokens):
            n_out = next((k for k, t in enumerate(ids) if t in self.eos_ids or t == self.tok.pad_token_id), len(ids))
            # keep special tokens: <tool_call> must survive decoding so the parser can find it
            text = self.tok.decode(ids[:n_out], skip_special_tokens=False)
            results.append(GenResult(text=text, tokens_in=int(enc["attention_mask"][row].sum()),
                                     tokens_out=n_out, seconds=elapsed / len(texts)))
        steps = out.shape[1] - in_len
        self.trace.append({"batch": len(texts), "seconds": elapsed,
                           "in_tokens_real": sum(r.tokens_in for r in results), "in_tokens_padded": len(texts) * in_len,
                           "out_tokens_real": sum(r.tokens_out for r in results),
                           # decode positions that did work: the useful tokens plus the end-of-turn token
                           "out_positions_real": sum(min(r.tokens_out + 1, steps) for r in results),
                           "out_tokens_padded": len(texts) * steps})
        return results
