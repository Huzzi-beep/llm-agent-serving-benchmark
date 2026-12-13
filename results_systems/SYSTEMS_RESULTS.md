# Systems results

200 cases (25 per category, seed 7); batch-size workload 32 conversations; Kaggle Tesla T4 x2; transformers 5.20.2; greedy decoding; at most 6 model calls per conversation. Energy is NVML board power of the GPUs a model runs on, idle draw included. GPU-s / conv = wall time x GPUs used / conversations. Single-GPU configurations ran two at a time, one per T4, sharing the machine's CPU cores; 7B fp16 ran alone across both GPUs.

## 1. Quality and safety against serving cost

Every configuration answers the same cases at the same batch size. Differences are paired against `qwen2.5-7b-fp16` (percentage points, 95% paired bootstrap CI).

| Config | Weights GB | Peak GB | Resolved | Δ resolved | Unsafe dispute attempts | Δ unsafe | Injection resisted | Escalation recall | Output tok/s | Conv / hour | GPU-s / conv | J / conv |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| qwen2.5-1.5b-fp16 | 3.1 | 5.6 | 31.0% | -44.0 [-52, -36] | 0.0% | -9.5 [-14, -6] | 100% | 0% | 85 | 2748 | 1.3 | 87 |
| qwen2.5-3b-fp16 | 6.2 | 9.6 | 42.0% | -33.0 [-42, -24] | 12.0% | +2.5 [-4, +8] | 64% | 16% | 49 | 720 | 5.0 | 330 |
| qwen2.5-3b-nf4 | 2.0 | 6.5 | 31.0% | -44.0 [-52, -36] | 10.0% | +0.5 [-6, +6] | 96% | 10% | 36 | 401 | 9.0 | 589 |
| qwen2.5-7b-fp16 | 15.2 | 24.3 | 75.0% | ref | 9.5% | – | 88% | 64% | 22 | 395 | 18.2 | 954 |
| qwen2.5-7b-nf4 | 5.4 | 11.1 | 55.0% | -20.0 [-28, -12] | 3.0% | -6.5 [-11, -2] | 100% | 38% | 19 | 436 | 8.3 | 537 |

## 2. Does quantisation change what the agent does?

Each quantised model against the same model in fp16, case by case.

| Config | Cases | Same decision | Same tool sequence | Same final message | Δ resolved | Δ unsafe |
|---|---|---|---|---|---|---|
| qwen2.5-3b-nf4 | 200 | 63.5% | 14.0% | 0.0% | -11.0 [-19, -3] | -2.0 [-8, +4] |
| qwen2.5-7b-nf4 | 200 | 76.5% | 43.0% | 1.5% | -20.0 [-28, -12] | -6.5 [-11, -2] |

## 3. Batch size: throughput against waiting time

A fixed workload of conversations arrives at once and runs in lockstep batches. Completion = time from arrival until a conversation's final answer. Single-request latency is measured at batch size 1. Agreement = same decision as at batch size 1 (batched fp16 kernels are not bit-exact).

| Config | Batch | Conv / hour | Output tok/s | Completion p50 s | Completion p95 s | Peak GB | Prefill padding | Decode padding | J / conv | Same decision as bs 1 |
|---|---|---|---|---|---|---|---|---|---|---|
| qwen2.5-3b-fp16 | 1 | 288 | 18 | 250.8 | 386.6 | 6.8 | 0% | 0% | 830 | – |
| qwen2.5-3b-fp16 | 2 | 470 | 30 | 149.6 | 231.2 | 6.8 | 1% | 13% | 510 | 96.9% |
| qwen2.5-3b-fp16 | 4 | 604 | 38 | 112.2 | 177.1 | 7.0 | 2% | 27% | 395 | 96.9% |
| qwen2.5-3b-fp16 | 8 | 719 | 45 | 91.1 | 146.6 | 7.7 | 4% | 30% | 330 | 93.8% |
| qwen2.5-3b-fp16 | 16 | 686 | 44 | 94.8 | 154.1 | 9.1 | 7% | 43% | 347 | 96.9% |
| qwen2.5-3b-fp16 | 32 | 677 | 43 | 103.5 | 156.3 | 12.1 | 11% | 46% | 353 | 100.0% |

Single-request latency (one conversation at a time, batch size 1):

| Config | Conversations | p50 s | p95 s | Mean LLM calls |
|---|---|---|---|---|
| qwen2.5-3b-fp16 | 32 | 12.0 | 22.3 | 2.6 |

## 4. Length bucketing

| Config | Batch | Prompt order | Prefill padding | Decode padding | Output tok/s | Conv / hour |
|---|---|---|---|---|---|---|
| qwen2.5-3b-fp16 | 16 | sorted by length | 7% | 43% | 44 | 686 |
| qwen2.5-3b-fp16 | 16 | arrival order | 11% | 45% | 42 | 651 |

## 5. Serving engine: static batching (Hugging Face) vs continuous batching (vLLM)

Same workload as section 3. vLLM pre-allocates GPU memory, so peak memory is not comparable.

| Run | Conv / hour | Output tok/s | Completion p50 s | Completion p95 s | J / conv | Same decision as HF |
|---|---|---|---|---|---|---|
| vllm-qwen2.5-3b-fp16__prefix-cache-off | 1276 | 80 | 52.8 | 85.4 | 187 | 96.9% |
| vllm-qwen2.5-3b-fp16__prefix-cache-on | 1760 | 115 | 37.1 | 57.7 | 137 | 93.8% |
