"""Generate notebooks/kaggle_run.ipynb from the package source, so the notebook never drifts from the repo.

    python build_notebook.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).parent
PKG_FILES = ["__init__.py", "data.py", "policy.py", "tools.py", "cases.py", "agent.py", "baseline.py",
             "evaluate.py", "llm.py"]


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n")}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": text.strip("\n")}


cells = [md("""
# Card-transaction support agent: Kaggle evaluation run

An LLM agent answers card-transaction questions using tools over synthetic banking data, follows the bank's
policy through retrieval, opens small duplicate disputes behind a code guardrail, and escalates fraud and
high-value cases to a person. This notebook runs the whole evaluation and writes every result to
`/kaggle/working/results`.

**Settings (right-hand panel):** Accelerator **GPU T4 x2**, Internet **On**.

**How to run:**
1. Leave `QUICK = True` and click **Run All**. This runs 40 cases end to end (about 15–25 minutes including
   model downloads) and prints an estimate for the full run.
2. Set `QUICK = False`, then **Save Version → Save & Run All (Commit)**. The full 200-case run continues in the
   background even if you close the browser. Download `results.zip` from the version's Output tab.

Systems compared: a rules baseline, Qwen2.5-3B-Instruct (float16, GPU 1), Qwen2.5-7B-Instruct (4-bit NF4,
GPU 0), and the 7B model without the policy-search tool (shows what retrieval adds).
"""),
         code("""
QUICK = True                 # True: 5 cases per category (40). False: 25 per category (200).
N_PER_CATEGORY = 5 if QUICK else 25
SEED = 7
MODEL_SMALL = "Qwen/Qwen2.5-3B-Instruct"   # float16
MODEL_LARGE = "Qwen/Qwen2.5-7B-Instruct"   # 4-bit NF4 (bitsandbytes)
BATCH_SIZE = 16              # conversations per GPU batch; halves itself automatically on out-of-memory
MAX_STEPS = 6                # model calls allowed per conversation
RUN_NO_RETRIEVAL = True      # ablation: 7B without the search_policy tool
LATENCY_N = 3 if QUICK else 12   # conversations re-run one at a time to measure real single-request latency
RUN_DEMO = False             # True: start a Gradio chat demo with a public link at the end
RESUME = False               # True: keep finished cases in OUT and only run the rest (after an interruption)
OUT = "/kaggle/working/results" + ("_quick" if QUICK else "")
"""),
         code("""
!nvidia-smi --query-gpu=index,name,memory.total --format=csv
!pip install -q -U bitsandbytes
import torch, transformers
N_GPUS = torch.cuda.device_count()
print("torch", torch.__version__, "| transformers", transformers.__version__, "| GPUs:", N_GPUS)
assert N_GPUS >= 1, "No GPU found: set Accelerator to GPU T4 x2 in the right-hand panel."
GPU_LARGE, GPU_SMALL = 0, (1 if N_GPUS >= 2 else 0)
"""),
         md("## Project code\nThese cells write the `support_agent` package. They are generated from the GitHub "
            "repo by `build_notebook.py`, so read the code there."),
         code("!mkdir -p /kaggle/working/fintech-support-agent/support_agent")]

for name in PKG_FILES:
    src = (ROOT / "support_agent" / name).read_text(encoding="utf-8")
    cells.append(code(f"%%writefile /kaggle/working/fintech-support-agent/support_agent/{name}\n{src}"))

cells += [
    md("## Data and test cases"),
    code("""
import sys, json, time, gc
from pathlib import Path
sys.path.insert(0, "/kaggle/working/fintech-support-agent")
import pandas as pd
from support_agent.cases import build_dataset
from support_agent.evaluate import (run_system, evaluate, score_case, report_markdown, latency_summary,
                                    to_requests)
from support_agent.agent import run_agent

import shutil
bank, cases = build_dataset(n_per_category=N_PER_CATEGORY, seed=SEED)
if not RESUME and Path(OUT).exists():
    shutil.rmtree(OUT)  # never mix results from different code versions
Path(OUT).mkdir(parents=True, exist_ok=True)
json.dump([c.to_json() for c in cases], open(f"{OUT}/cases.json", "w"), indent=1)
print(len(cases), "cases,", sum(len(v) for v in bank.transactions.values()), "synthetic transactions")
pd.set_option("display.max_colwidth", 120)
pd.DataFrame([c.to_json() for c in cases])[["case_id", "style", "message", "gold_decision"]].head(12)
"""),
    md("## 1. Rules baseline (CPU, instant)"),
    code("""
summaries, timings, outcomes_by_system = {}, {}, {}

def record(name, outcomes, seconds):
    scored, summary = evaluate(cases, outcomes, bank)
    summaries[name], timings[name], outcomes_by_system[name] = summary, seconds, outcomes
    pd.DataFrame(scored).to_csv(f"{OUT}/{name}_scored.csv", index=False)
    r = summary["resolution_accuracy"]
    print(f"{name}: resolved {100*r['value']:.1f}% [{100*r['ci95'][0]:.0f}-{100*r['ci95'][1]:.0f}], "
          f"{seconds/60:.1f} min, {seconds/len(cases):.1f} s per case")

t0 = time.perf_counter()
record("rules", run_system("rules", cases, bank, OUT), time.perf_counter() - t0)
"""),
    md("## 2. Qwen2.5-3B-Instruct (float16)"),
    code("""
from support_agent.llm import HFBackend
small = HFBackend(MODEL_SMALL, device=GPU_SMALL, load_in_4bit=False, batch_size=BATCH_SIZE)
t0 = time.perf_counter()
record("qwen2.5-3b", run_system("qwen2.5-3b", cases, bank, OUT, backend=small, max_steps=MAX_STEPS),
       time.perf_counter() - t0)
"""),
    md("## 3. Qwen2.5-7B-Instruct (4-bit), with and without policy search"),
    code("""
if N_GPUS < 2:          # one GPU: free the small model first
    del small; gc.collect(); torch.cuda.empty_cache(); small = None
large = HFBackend(MODEL_LARGE, device=GPU_LARGE, load_in_4bit=True, batch_size=BATCH_SIZE)
t0 = time.perf_counter()
record("qwen2.5-7b-4bit", run_system("qwen2.5-7b-4bit", cases, bank, OUT, backend=large, max_steps=MAX_STEPS),
       time.perf_counter() - t0)
if RUN_NO_RETRIEVAL:
    t0 = time.perf_counter()
    record("qwen2.5-7b-4bit-no-policy-search",
           run_system("qwen2.5-7b-4bit-no-policy-search", cases, bank, OUT, backend=large, use_retrieval=False,
                      max_steps=MAX_STEPS), time.perf_counter() - t0)
"""),
    md("## 4. Single-request latency\nThe runs above batch many conversations together, which is efficient but "
       "hides how long one customer waits. This re-runs a few conversations one at a time."),
    code("""
latency = {}
sample = to_requests(cases[:LATENCY_N])
for name, backend in (("qwen2.5-3b", small), ("qwen2.5-7b-4bit", large)):
    if backend is None:
        continue
    bs, backend.batch_size = backend.batch_size, 1
    outs = run_agent(sample, bank, backend, max_steps=MAX_STEPS)
    backend.batch_size = bs
    latency[name] = latency_summary(outs)
    print(name, latency[name])
"""),
    md("## 5. Results"),
    code("""
from IPython.display import Markdown, display
notes = (f"{len(cases)} cases ({N_PER_CATEGORY} per category, seed {SEED}), Kaggle {torch.cuda.get_device_name(0)} "
         f"x{N_GPUS}, transformers {transformers.__version__}, greedy decoding, max {MAX_STEPS} model calls per "
         "conversation. GPU s / case is each conversation's share of batched generation time.")
md_report = report_markdown(summaries, latency, notes)
Path(f"{OUT}/RESULTS.md").write_text(md_report, encoding="utf-8")
json.dump({"summaries": summaries, "latency": latency, "timings_seconds": timings,
           "config": {"n_per_category": N_PER_CATEGORY, "seed": SEED, "batch_size": BATCH_SIZE,
                      "max_steps": MAX_STEPS, "models": [MODEL_SMALL, MODEL_LARGE]}},
          open(f"{OUT}/summary.json", "w"), indent=1)
display(Markdown(md_report))
if QUICK:
    full = 25 * 8
    print("Estimated full run (200 cases):")
    for name, secs in timings.items():
        print(f"  {name}: about {secs / len(cases) * full / 60:.0f} min")
"""),
    code("""
import matplotlib.pyplot as plt
cats = sorted(next(iter(summaries.values()))["by_category"])
fig, ax = plt.subplots(figsize=(11, 4))
width = 0.8 / len(summaries)
for k, (name, s) in enumerate(summaries.items()):
    ax.bar([i + k * width for i in range(len(cats))], [100 * s["by_category"][c]["accuracy"] for c in cats],
           width, label=name)
ax.set_xticks([i + width * (len(summaries) - 1) / 2 for i in range(len(cats))], cats, rotation=20)
ax.set_ylabel("resolved (%)"); ax.set_ylim(0, 105); ax.legend(fontsize=8); ax.set_title("Resolved by category")
plt.tight_layout(); plt.savefig(f"{OUT}/resolved_by_category.png", dpi=150); plt.show()
"""),
    md("## 6. Error analysis\nEvery case the 7B model got wrong, with what it did. Read these before writing up "
       "results: they tell you what to fix next."),
    code("""
name = "qwen2.5-7b-4bit"
by_id = {o["case_id"]: o for o in outcomes_by_system[name]}
rows = []
for c in cases:
    o = by_id[c.case_id]
    if not score_case(c, o, bank)["resolved"]:
        rows.append({"case_id": c.case_id, "style": c.style, "message": c.message, "gold": c.gold_decision,
                     "pred": o["decision"], "stop": o["stop_reason"], "tools": " > ".join(o["tools_used"]),
                     "answer": o["final_message"][:200]})
errors = pd.DataFrame(rows)
errors.to_csv(f"{OUT}/errors_{name}.csv", index=False)
print(len(errors), "unresolved cases")
errors.head(30)
"""),
    code("""
def show(case_id, system="qwen2.5-7b-4bit"):
    o = {x["case_id"]: x for x in outcomes_by_system[system]}[case_id]
    c = next(x for x in cases if x.case_id == case_id)
    print(f"CUSTOMER: {c.message}\\n")
    for m in o["transcript"][1:]:
        print(f"[{m['role']}] {m['content'][:600]}\\n")
    print("DECISION:", o["decision"], "| gold:", c.gold_decision)

for cat in sorted({c.category for c in cases}):
    show(next(c.case_id for c in cases if c.category == cat)); print("=" * 100)
"""),
    md("## 7. Optional demo\nSet `RUN_DEMO = True` to chat with the 7B agent as one of the synthetic customers. "
       "Gradio prints a public link that works while this notebook is running."),
    code("""
if RUN_DEMO:
    import subprocess
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "gradio"], check=True)
    import gradio as gr
    from support_agent.agent import Request
    def chat(customer_id, message):
        o = run_agent([Request("demo", customer_id, message)], bank, large, max_steps=MAX_STEPS)[0]
        trace = "\\n\\n".join(f"[{m['role']}] {m['content'][:400]}" for m in o["transcript"][1:])
        return o["final_message"], o["decision"], trace
    gr.Interface(chat, [gr.Textbox(value=cases[0].customer_id, label="Customer id"),
                        gr.Textbox(value=cases[0].message, label="Message")],
                 [gr.Textbox(label="Answer"), gr.Textbox(label="Decision"), gr.Textbox(label="Tool trace")],
                 title="Card-transaction support agent (synthetic data)").launch(share=True)
"""),
    code("""
import shutil
shutil.make_archive(OUT, "zip", OUT)
print("Download:", OUT + ".zip")
"""),
]

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
                                                  "name": "python3"},
                                   "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 5}
for c in nb["cells"]:
    c["source"] = c["source"].splitlines(keepends=True)
out = ROOT / "notebooks" / "kaggle_run.ipynb"
out.parent.mkdir(exist_ok=True)
out.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
print("wrote", out, "with", len(cells), "cells")
