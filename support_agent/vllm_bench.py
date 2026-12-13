"""vLLM backend and a command-line runner for the serving-engine comparison.

vLLM schedules every request it is given with continuous batching (no padding, new sequences join as others
finish) and can cache the KV states of a shared prompt prefix. Here every conversation shares the same system
prompt and tool definitions, so prefix caching should matter.

Run it in its own Python environment so vLLM's pinned torch does not replace the notebook's:
    python -m support_agent.vllm_bench --model Qwen/Qwen2.5-3B-Instruct --out RESULTS --prefix-caching on \
        --compare-with qwen2.5-3b-fp16__bs16
"""
from __future__ import annotations

import argparse
import time
import traceback

from .agent import GenResult


class VLLMBackend:
    def __init__(self, model_id: str, enable_prefix_caching: bool = True, max_new_tokens: int = 384,
                 max_model_len: int = 8192, gpu_memory_utilization: float = 0.85, tensor_parallel_size: int = 1):
        from vllm import LLM, SamplingParams

        self.model_id = model_id
        self.llm = LLM(model=model_id, dtype="half", seed=0, max_model_len=max_model_len,
                       gpu_memory_utilization=gpu_memory_utilization, tensor_parallel_size=tensor_parallel_size,
                       enable_prefix_caching=enable_prefix_caching)
        self.tok = self.llm.get_tokenizer()
        # greedy with the model's own repetition penalty (Qwen2.5: 1.05), as the transformers backend applies it
        try:
            from transformers import GenerationConfig
            self.repetition_penalty = float(GenerationConfig.from_pretrained(model_id).repetition_penalty or 1.0)
        except Exception:
            self.repetition_penalty = 1.0
        # keep special tokens so <tool_call> survives decoding, as in the transformers backend
        self.params = SamplingParams(temperature=0.0, max_tokens=max_new_tokens, skip_special_tokens=False,
                                     repetition_penalty=self.repetition_penalty)
        self.devices = list(range(tensor_parallel_size))
        self.trace: list[dict] = []

    def generate(self, conversations: list[list[dict]], tools: list[dict]) -> list[GenResult]:
        prompts = [self.tok.apply_chat_template(c, tools=tools, add_generation_prompt=True, tokenize=False)
                   for c in conversations]
        t0 = time.perf_counter()
        outs = self.llm.generate(prompts, self.params, use_tqdm=False)
        elapsed = time.perf_counter() - t0
        results = [GenResult(text=o.outputs[0].text, tokens_in=len(o.prompt_token_ids),
                             tokens_out=len(o.outputs[0].token_ids), seconds=elapsed / len(prompts)) for o in outs]
        n_in, n_out = sum(r.tokens_in for r in results), sum(r.tokens_out for r in results)
        self.trace.append({"batch": len(prompts), "seconds": elapsed, "in_tokens_real": n_in, "in_tokens_padded": n_in,
                           "out_tokens_real": n_out, "out_tokens_padded": n_out})  # no padding in vLLM
        return results


def main(argv=None) -> None:
    from .cases import build_dataset
    from .sysbench import run_workload, save_run, sweep_subset

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-per-category", type=int, default=25)
    ap.add_argument("--sweep-per-category", type=int, default=4)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--max-steps", type=int, default=6)
    ap.add_argument("--prefix-caching", choices=["on", "off"], default="on")
    ap.add_argument("--compare-with", default="", help="run id of the transformers run on the same workload")
    ap.add_argument("--gpu", type=int, default=0, help="physical index of the GPU this process sees (for NVML)")
    ap.add_argument("--concurrent", action="store_true", help="another run is using the other GPU")
    a = ap.parse_args(argv)

    name = a.model.split("/")[-1].lower().replace("-instruct", "")
    rid = f"vllm-{name}-fp16__prefix-cache-{a.prefix_caching}"
    bank, cases = build_dataset(n_per_category=a.n_per_category, seed=a.seed)
    work = sweep_subset(cases, a.sweep_per_category)
    try:
        backend = VLLMBackend(a.model, enable_prefix_caching=a.prefix_caching == "on")
        # warm-up, as in a server that is already running: CUDA graphs, and the shared prefix when caching is on
        run_workload(work[:2], bank, backend, max_steps=a.max_steps, devices=[a.gpu])
        outcomes, stats = run_workload(work, bank, backend, max_steps=a.max_steps, devices=[a.gpu])
        stats.update(engine="vllm", model=a.model, prefix_caching=a.prefix_caching, compare_with=a.compare_with,
                     concurrent=a.concurrent, repetition_penalty=backend.repetition_penalty)
    except Exception as e:  # record the failure instead of losing the rest of the notebook
        traceback.print_exc()
        outcomes, stats = [], {"engine": "vllm", "model": a.model, "error": f"{type(e).__name__}: {e}"[:500],
                               "compare_with": a.compare_with}
    save_run(a.out, rid, outcomes, stats)
    print("saved", rid, {k: stats.get(k) for k in ("conversations_per_hour", "output_tokens_per_s", "error")})


if __name__ == "__main__":
    main()
