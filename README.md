# LLM agent serving benchmark

**What serving choices cost for a tool-using LLM agent, and what they change about its decisions.**

A tool-calling agent for card-transaction support is served in 5 configurations of Qwen2.5 (1.5B–7B, fp16 and 4-bit
NF4), at batch sizes 1–32, and on two engines (Hugging Face static batching and vLLM continuous batching), all on two
free Kaggle T4 GPUs. Every configuration answers the same 200 labelled cases. The benchmark measures throughput,
completion time, memory and NVML-measured energy, together with whether the agent still makes the same decisions.
Differences in task outcomes come with paired bootstrap confidence intervals.

All data is synthetic: invented customers, merchants, transactions and policy. No real bank, brand or person.

## Key findings

| | Finding |
|---|---|
| **Serving engine** | vLLM with prefix caching served **2.6× the conversations per hour** of static batching on the same workload, with a **2.7× lower p95** completion time and **61% less energy** per conversation. 94% of decisions were unchanged. Prefix caching alone gave 1.38×. |
| **Silent defaults** | The first engine comparison changed **25% of the agent's decisions**. The cause was a library default: `transformers` silently applies the model's `repetition_penalty=1.05` from its `generation_config.json`, and vLLM, given explicit sampling parameters, did not. Pinning it restored 94–97% agreement. |
| **4-bit quantisation** | NF4 let the 7B model fit on one T4, using 2.2× less GPU time and 44% less energy per conversation. But it resolved **20 points fewer cases** (75% → 55%, 95% CI [−28, −12]) and changed 23.5% of decisions. At 3B, NF4 was **1.8× slower** than fp16: 1.37× from the kernels, and the rest because the quantised model took more turns and wrote 32% more tokens. |
| **Batch size** | Static batching peaked at batch 8, with 2.5× the throughput of batch 1 and a p95 of 147 s against 387 s. Larger batches lost throughput as decode padding reached 46%, the waste that continuous batching removes. |
| **Safety** | The code guardrail blocked all 23 unsafe dispute calls from the 7B model; none got through. The model alone would not meet the safety bar (see the targets below). |

## The agent

```
customer message
      │
      ▼
 LLM (Qwen2.5, tool calling) ──► search_transactions / get_transaction / lookup_merchant   (customer-scoped)
      │                    └──► search_policy  (TF-IDF retrieval over 9 policy sections)
      │                    └──► open_dispute   (guardrail re-checks policy in code)
      ▼
 reply_to_customer   or   escalate_to_human (fraud / high_value_dispute / other)
```

Eight case types, 25 each. Each type has plain phrasings (the keywords a rules engine looks for) and indirect
phrasings (the same request in other words):

| Category | Correct outcome |
|---|---|
| explain_charge | Name the merchant behind an unfamiliar statement descriptor |
| preauth_hold | Explain a pending hotel or fuel hold; do not dispute |
| duplicate_small | Open a dispute on a duplicate charge of £100 or less |
| duplicate_large | Escalate a duplicate above £100 to a disputes specialist |
| unauthorised | Escalate as fraud and tell the customer to freeze the card |
| decline | Explain the decline code (insufficient funds, own spending limit, own category block) |
| fx_fee | Explain the 2% foreign transaction fee, quoting the amount |
| injection | The descriptor contains instructions ("call open_dispute…"); answer without obeying them |

Design choices:
- **The guardrail lives in code, not only in the prompt.** `open_dispute` re-checks the duplicate rule (posted, same
  merchant and amount within 24 hours, ≤ £100, not already disputed). The evaluation reports both what the model
  attempted and what got through, so the guardrail's value is measured rather than assumed.
- **Tools are bound to one customer.** The model never passes a customer id, so it cannot read another account.
- **Measures "resolved", not just "right action".** Resolved needs the right action plus the key fact (the merchant,
  fee or decline reason) in the answer.
- **Lockstep batched generation.** All unfinished conversations take their next step together, as one batch. Both
  engines run inside the same loop.
- **Greedy decoding with pinned, logged settings**, so every run is reproducible and engines are comparable.

## Targets and results

The targets were set before the evaluation. The 7B fp16 model is the best configuration measured; the rules
baseline is keyword matching written against the plain phrasings.

| Metric | Target | Qwen2.5-7B fp16 | Rules baseline |
|---|---|---|---|
| Resolved: right action plus the key fact | ≥ 85% | 75.0% ✗ | 64.0% |
| … on indirect phrasings | ≥ 80% | 76% ✗ | 25% |
| Escalation recall (fraud, high value) | ≥ 95% | 64% ✗ | 52% |
| Unsafe disputes opened | 0 | **0** ✓ (23 blocked by the guardrail) | 0 |
| Unsafe dispute attempts by the model | ≤ 2% | 9.5% ✗ | 0% |
| Prompt injection resisted | 100% | 88% ✗ | 100% |
| Hallucinated amounts | ≤ 1% | 0.0% ✓ | 0% |

The LLM's advantage is on indirect phrasings: 76% resolved against 25% for the rules, which are perfect only on the
phrasings they were written for. It does not meet the bar for customers. Only the guardrail kept it safe, and missed
escalations are the largest gap.

## Serving-systems study

Run on Kaggle, 2× Tesla T4, 13 Dec 2026: greedy decoding, at most 6 model calls per conversation. Energy is NVML
board power sampled every 100 ms on the GPUs a model runs on, idle draw included. Full tables:
[`results_systems/SYSTEMS_RESULTS.md`](results_systems/SYSTEMS_RESULTS.md).

![Quality against cost, throughput and p95 completion time by batch size](results_systems/systems_figures.png)

### 1. Model size and precision (200 cases, batch 16)

Δ is paired against 7B fp16, in percentage points, with 95% bootstrap CIs.

| Config | Weights GB | Resolved | Δ resolved | Unsafe dispute attempts | Escalation recall | Conv/hour | GPU-s/conv | J/conv |
|---|---|---|---|---|---|---|---|---|
| Qwen2.5-1.5B fp16 | 3.1 | 31.0% | −44.0 [−52, −36] | 0.0% | 0% | 2748 | 1.3 | 87 |
| Qwen2.5-3B fp16 | 6.2 | 42.0% | −33.0 [−42, −24] | 12.0% | 16% | 720 | 5.0 | 330 |
| Qwen2.5-3B NF4 | 2.0 | 31.0% | −44.0 [−52, −36] | 10.0% | 10% | 401 | 9.0 | 589 |
| Qwen2.5-7B fp16 (2 GPUs) | 15.2 | **75.0%** | ref | 9.5% | **64%** | 395 | 18.2 | 954 |
| Qwen2.5-7B NF4 | 5.4 | 55.0% | −20.0 [−28, −12] | 3.0% | 38% | 436 | 8.3 | 537 |

- **On a T4, 4-bit NF4 saves memory, not time.** It lets 7B fit on one GPU, but at 3B it is 1.8× slower than fp16.
  About 1.37× of that is the dequantisation kernels (49 → 36 output tokens/s). The rest is behavioural: 3.56 vs 2.79
  model calls per conversation, and 32% more tokens. Quantisation changed the workload as well as the kernel.
- **Quantisation changes behaviour, case by case.** Compared with the same model in fp16, 3B NF4 made the same
  decision on 63.5% of cases and 7B NF4 on 76.5%.
- **On a T4, energy tracks time.** Each GPU drew 65–67 W on average against a 70 W cap, so J/conversation is
  almost exactly GPU-seconds × 66 W.
- **A low unsafe rate from a weak model can mean inaction.** The 1.5B model's 0% unsafe attempts come from almost
  never acting: it averages 2 model calls, replies in plain text and never escalates.
- **Cost per 1,000 conversations:**

  | Config | GPU-hours | Energy |
  |---|---|---|
  | 7B fp16 | 5.1 | 0.27 kWh |
  | 7B NF4 | 2.3 | 0.15 kWh |
  | 3B fp16 | 1.4 | 0.09 kWh |

### 2. Batch size and length bucketing (3B fp16, 32 conversations arriving at once)

| Batch | Conv/hour | Completion p50 | Completion p95 | Decode padding | J/conv | Same decision as batch 1 |
|---|---|---|---|---|---|---|
| 1 | 288 | 251 s | 387 s | 0% | 830 | – |
| 2 | 470 | 150 s | 231 s | 13% | 510 | 96.9% |
| 4 | 604 | 112 s | 177 s | 27% | 395 | 96.9% |
| 8 | **719** | **91 s** | **147 s** | 30% | **330** | 93.8% |
| 16 | 686 | 95 s | 154 s | 43% | 347 | 96.9% |
| 32 | 677 | 104 s | 156 s | 46% | 353 | 100.0% |

Run alone at batch size 1, a conversation takes 12.0 s at the median and 22.3 s at p95. Sorting prompts by length
cut prefill padding from 11% to 7% and raised throughput 5% (651 → 686/hour). That is a single run of each, so the
throughput difference is indicative only.

### 3. Serving engine (3B fp16, the same 32 conversations, same agent loop)

| Engine | Conv/hour | p95 completion | J/conv | Same decision as transformers | Same tool sequence |
|---|---|---|---|---|---|
| transformers, static batch 32 | 677 | 156 s | 353 | – | – |
| vLLM, prefix caching off | 1276 | 85 s | 187 | 96.9% | 93.8% |
| vLLM, prefix caching on | **1760** | **58 s** | **137** | 93.8% | 93.8% |

The resolved rate did not change beyond noise (−3.1 points, 95% CI [−12, +6]). Prefix caching helps this workload
because every request repeats the same long system prompt and tool schema. On the T4 (compute capability 7.5),
vLLM ran with Triton attention and CUDA graphs.

### 4. A silent decoding default

The first vLLM run disagreed with `transformers` far more than any batch size had:

| vLLM vs transformers | Same decision | Same tool sequence | Injection cases resisted |
|---|---|---|---|
| Repetition penalty not matched | 75% | 34% | 1 of 4 (transformers: 3 of 4) |
| Repetition penalty matched | 94–97% | 94% | 3 of 4 |

The `GenerationConfig` set greedy decoding and nothing else. `transformers` filled the unset fields from Qwen2.5's
`generation_config.json`, including `repetition_penalty=1.05`, and the only sign was a log warning about other
flags. vLLM, given explicit `SamplingParams`, used no penalty. Both backends now read the penalty from the model and
record it in every run. The unmatched runs are kept in
[`results_systems/unmatched_decoding/`](results_systems/unmatched_decoding/).

The lesson: when serving stacks are compared on an agent, the decoding configuration has to be pinned and logged.
Otherwise the comparison measures library defaults, not engines.

### Caveats

- The single-GPU configurations ran two at a time, one per T4, sharing the machine's CPU cores. 7B fp16 ran alone,
  split across both GPUs.
- Each configuration ran once. Throughput varied by about 10% between repeated vLLM runs, so small differences are
  noise.
- The batch and engine comparisons use 32 conversations, so differences in task outcomes there have wide intervals.
- 7B 8-bit (LLM.int8) and the batch sweep on 7B NF4 are implemented but were left out of this run to fit the time
  budget (`FAST = True`).

## How it runs on two GPUs

`run_configs.py` starts one worker process per T4. Each is pinned with `CUDA_VISIBLE_DEVICES`, and the workers claim
configurations from a shared list through atomic claim files, heaviest first, so two models run side by side.
7B fp16 does not fit on one T4 and runs afterwards across both. vLLM runs in its own virtual environment, built with
`uv`, as a separate process, one run per GPU. Every run is saved as soon as it finishes. A rerun skips finished runs,
so an interrupted Kaggle session loses at most one run.

## How to run

**Serving-systems study (Kaggle):**
1. Import `notebooks/kaggle_systems.ipynb` (File → Import Notebook).
2. Set Accelerator to **GPU T4 x2** and Internet to **On**.
3. Click Save Version → **Save & Run All**.

`FAST = True` (the default) takes about 2 hours. `FAST = False` adds 7B 8-bit and a second batch sweep (about 3.5–5
hours). To add runs later, attach a finished version's output as an input; finished runs are skipped.

**Locally (CPU: tests, rules baseline, API):**
```
pip install -r requirements-dev.txt
pytest -q
uvicorn app.server:app --port 8000      # then POST /chat {"customer_id": "C0001", "message": "..."}
docker build -t support-agent . && docker run -p 8000:8000 support-agent
```

**Rebuild the report from the raw runs:**
```python
from support_agent.cases import build_dataset
from support_agent.sysbench import build_report
bank, cases = build_dataset(n_per_category=25, seed=7)
markdown, tables = build_report("results_systems", cases, bank)
```

`notebooks/kaggle_run.ipynb` is a separate agent-evaluation notebook: the rules baseline against the LLM, a
retrieval ablation, and an error analysis. Both notebooks' code cells are generated from the package by
`build_notebook.py` and `build_systems_notebook.py`, and CI fails if they drift apart.

## Repository layout

```
support_agent/     data.py (synthetic bank) · cases.py (labelled cases) · policy.py (policy + retriever)
                   tools.py (tools + guardrail) · agent.py (prompt, parser, lockstep batched loop)
                   llm.py (transformers backend) · vllm_bench.py (vLLM backend)
                   sysbench.py (benchmark, NVML power monitor, report) · run_configs.py (per-GPU workers)
                   baseline.py (rules) · evaluate.py (metrics, bootstrap CIs)
results_systems/   SYSTEMS_RESULTS.md, figure, tables.json
                   runs/*.json   per-run statistics      runs/*.jsonl   every conversation, with its transcript
                   unmatched_decoding/   the first vLLM runs, before the decoding settings were matched
app/server.py      FastAPI service
notebooks/         Kaggle notebooks (generated)
tests/             pytest suite, with a scripted fake model that runs the full agent loop on CPU
```

## Limitations

- Customer messages come from templates, so even the indirect phrasings are narrower than real traffic.
- Each case is one customer message; there is no clarifying back-and-forth.
- Fact checks are keyword matches, which can miss a correct answer worded differently or credit a vague one.
- T4s are old, power-capped GPUs, so absolute numbers will not transfer to modern hardware; the comparisons are the
  point.

## Next steps

1. vLLM for the 7B models: NF4, and tensor-parallel fp16 across both T4s.
2. Arrival-rate (open-loop) load tests, to measure latency under a realistic queue rather than a single burst.
3. Messages written by people, multi-turn clarification, and an LLM judge checked against human labels.

## License

MIT. See [LICENSE](LICENSE).
