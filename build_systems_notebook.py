"""Generate notebooks/kaggle_systems.ipynb (the serving-systems benchmark) from the package source.

    python build_systems_notebook.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).parent
PKG_FILES = ["__init__.py", "data.py", "policy.py", "tools.py", "cases.py", "agent.py", "baseline.py",
             "evaluate.py", "llm.py", "sysbench.py", "run_configs.py", "vllm_bench.py"]


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n")}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": text.strip("\n")}


def safe_code(text):
    """A cell that prints its error instead of stopping the run, so later cells (the final zip) still run."""
    body = "\n".join("    " + line if line.strip() else line for line in text.strip("\n").splitlines())
    return code(f"import traceback\ntry:\n{body}\nexcept Exception:\n    traceback.print_exc()")


cells = [md("""
# Serving a tool-using LLM agent on a budget: what each choice costs, and what it changes

The agent answers card-transaction questions with tools over synthetic banking data, opens small disputes behind
a code guardrail and escalates fraud to a person. This notebook measures the serving side on Kaggle T4 GPUs:

1. **Model size and weight precision** (Qwen2.5 1.5B / 3B / 7B; fp16, 8-bit, 4-bit NF4): resolution rate,
   unsafe actions and prompt-injection resistance against memory, throughput, GPU time and energy per conversation.
2. **Does quantisation change behaviour?** Case-by-case agreement of each quantised model with its fp16 version.
3. **Batch size** (1 to 32): throughput against how long each conversation waits; does batching change decisions?
4. **Length bucketing:** padding waste with and without sorting prompts by length.
5. **Serving engine** (optional): Hugging Face static batching against vLLM continuous batching, with and without
   prefix caching (every conversation shares the same system prompt and tool definitions).

**Settings (right-hand panel):** Accelerator **GPU T4 x2**, Internet **On**.

**Both GPUs work at once** (`PARALLEL_GPUS = True`): one worker process per T4, each taking the next model
configuration from a shared list, so two configurations run side by side. 7B fp16 does not fit on one T4, so it
runs afterwards split across both. The two vLLM runs also go one per GPU. Runs that shared the machine are marked
`concurrent` in their results: the GPUs are separate, but the 4 CPU cores are shared.

**How to run:** click **Save Version → Save & Run All (Commit)** and download `results_systems.zip` from the
version's Output tab when it finishes. It keeps running if you close the browser.
- `FAST = True` (default) aims at about 2 hours on two T4s: it skips the 7B 8-bit model (the slowest by far) and
  runs the batch-size sweep on the 3B model only. `FAST = False` runs everything (about 3.5–5 hours).
- `QUICK = True` is an optional 30–45 minute smoke test on 16 cases that also prints a time estimate.
- Raw results are zipped as soon as the GPU runs finish, before any analysis, so a problem in the report cannot
  lose them. To add runs later, attach this version's output as an input (Add Input → Notebook Output) and
  finished runs are skipped.
"""),
         code("""
QUICK = False                              # True: 30-45 min smoke test on 16 cases
FAST = True                                # True: about 2 h (no 7B 8-bit, batch sweep on 3B only); False: 3.5-5 h
N_PER_CATEGORY = 2 if QUICK else 25        # cases per category (8 categories): 16 or 200
SWEEP_PER_CATEGORY = 1 if QUICK else 4     # batch-size workload: 8 or 32 conversations
SEED = 7
PARALLEL_GPUS = True                       # one model per T4 at the same time; False: one model at a time on GPU 0
# heaviest first, so the two GPUs finish at about the same time; 7B fp16 runs last, across both GPUs
RUN_CONFIGS = ["qwen2.5-7b-int8", "qwen2.5-7b-nf4", "qwen2.5-3b-fp16", "qwen2.5-3b-nf4",
               "qwen2.5-1.5b-fp16", "qwen2.5-7b-fp16"]
REFERENCE = "qwen2.5-7b-fp16"              # paired differences in section 1 are against this one
SWEEP_CONFIGS = ["qwen2.5-3b-fp16", "qwen2.5-7b-nf4"]
if FAST:
    RUN_CONFIGS.remove("qwen2.5-7b-int8")
    SWEEP_CONFIGS = ["qwen2.5-3b-fp16"]
BATCH_SIZES = [1, 4, 8] if QUICK else [1, 2, 4, 8, 16, 32]
MAIN_BATCH = 16                            # batch size for section 1
BUCKETING_BATCH = max(b for b in BATCH_SIZES if b <= 16)
MAX_STEPS = 6                              # model calls allowed per conversation
RUN_VLLM = True                            # section 5; installs vLLM in its own venv (about 5-10 min)
OUT = "/kaggle/working/results_systems" + ("_quick" if QUICK else "")
"""),
         code("""
!nvidia-smi --query-gpu=index,name,memory.total,power.limit --format=csv
!pip install -q -U bitsandbytes nvidia-ml-py
import torch, transformers
N_GPUS = torch.cuda.device_count()
print("torch", torch.__version__, "| transformers", transformers.__version__, "| GPUs:", N_GPUS)
assert N_GPUS >= 1, "No GPU found: set Accelerator to GPU T4 x2 in the right-hand panel."
"""),
         md("## Project code\nGenerated from the repo by `build_systems_notebook.py`; read the code there."),
         code("!mkdir -p /kaggle/working/fintech-support-agent/support_agent")]

for name in PKG_FILES:
    src = (ROOT / "support_agent" / name).read_text(encoding="utf-8")
    cells.append(code(f"%%writefile /kaggle/working/fintech-support-agent/support_agent/{name}\n{src}"))

cells += [
    md("## Data, and finished runs from earlier sessions"),
    code("""
import sys, json, time, gc, shutil
from pathlib import Path
sys.path.insert(0, "/kaggle/working/fintech-support-agent")
import pandas as pd
from support_agent.cases import build_dataset
from support_agent.sysbench import CONFIGS, save_run, run_done, run_id, sweep_subset, load_runs, build_report
from support_agent.run_configs import plan_runs

bank, cases = build_dataset(n_per_category=N_PER_CATEGORY, seed=SEED)
sweep = sweep_subset(cases, SWEEP_PER_CATEGORY)
Path(OUT, "runs").mkdir(parents=True, exist_ok=True)
copied = 0
for p in Path("/kaggle/input").glob(f"**/{Path(OUT).name}/runs/*.json"):
    if Path(OUT, "runs", p.name).exists() or "error" in json.loads(p.read_text()):
        continue                         # failed runs are not copied, so they are tried again
    for q in (p, p.with_suffix(".jsonl")):
        if q.exists():
            shutil.copy(q, Path(OUT, "runs", q.name))
    copied += 1
print(len(cases), "cases;", len(sweep), "in the batch-size workload;", copied, "finished runs from earlier sessions")
"""),
    md("## Sections 1–4: Hugging Face transformers runs\nThe runs happen in worker processes (one per T4), so "
       "this notebook's own Python never holds GPU memory. Each model loads once and runs everything it is needed "
       "for; every run is saved as soon as it finishes, so a crash loses at most one run. Progress is printed every "
       "minute, and each worker's full log is in `OUT/worker_*.log`."),
    code("""
import subprocess, os
PKG = "/kaggle/working/fintech-support-agent"
COMMON = ["--out", OUT, "--n-per-category", str(N_PER_CATEGORY), "--sweep-per-category", str(SWEEP_PER_CATEGORY),
          "--seed", str(SEED), "--sweep-configs", *SWEEP_CONFIGS, "--batch-sizes", *map(str, BATCH_SIZES),
          "--bucketing-batch", str(BUCKETING_BATCH), "--main-batch", str(MAIN_BATCH), "--max-steps", str(MAX_STEPS)]

def worker(gpus, configs, extra=()):
    env = {**os.environ, "CUDA_DEVICE_ORDER": "PCI_BUS_ID",   # same GPU numbering as NVML
           "CUDA_VISIBLE_DEVICES": ",".join(map(str, gpus)), "TOKENIZERS_PARALLELISM": "false"}
    log = open(f"{OUT}/worker_gpu{'-'.join(map(str, gpus))}.log", "a")
    return subprocess.Popen([sys.executable, "-u", "-m", "support_agent.run_configs", "--configs", *configs,
                             *COMMON, *extra], cwd=PKG, env=env, stdout=log, stderr=subprocess.STDOUT)

def wait(procs, t0):
    n_planned = sum(len(plan_runs(c, SWEEP_CONFIGS, BATCH_SIZES, BUCKETING_BATCH)) for c in RUN_CONFIGS)
    while any(p.poll() is None for p in procs):
        time.sleep(60)
        n_done = len([p for p in Path(OUT, "runs").glob("*.json") if not p.name.startswith("vllm")])
        print(f"{(time.perf_counter() - t0) / 60:5.0f} min: {n_done}/{n_planned} runs finished", flush=True)
    for p in procs:
        print("worker exit code", p.returncode, "(0 = fine; otherwise read the worker logs below)")

VLLM_ENV = "/tmp/vllm-env"   # outside /kaggle/working, so the multi-GB environment is not saved as output

def vllm_ready():                # the environment exists only if vLLM and the project's imports load in it
    py = f"{VLLM_ENV}/bin/python"
    return Path(py).exists() and subprocess.run([py, "-c", "import vllm, sklearn, pynvml"],
                                                capture_output=True).returncode == 0

vllm_install = None
if RUN_VLLM and not vllm_ready():   # install while the GPUs are busy (network + CPU)
    # uv, not `python -m venv`: Kaggle's Python has no ensurepip, so venv leaves an environment without pip
    uv = f"{sys.executable} -m uv"
    vllm_install = subprocess.Popen(
        ["bash", "-c", f"rm -rf {VLLM_ENV} && {sys.executable} -m pip install -q uv && "
                       f"{uv} venv -q --python {sys.executable} {VLLM_ENV} && "
                       f"{uv} pip install -q --python {VLLM_ENV}/bin/python vllm scikit-learn nvidia-ml-py wrapt"],
        stdout=open(f"{OUT}/vllm_install.log", "w"), stderr=subprocess.STDOUT)

single = [c for c in RUN_CONFIGS if CONFIGS[c]["device"] != "auto"]
split = [c for c in RUN_CONFIGS if CONFIGS[c]["device"] == "auto"]
t0 = time.perf_counter()
shutil.rmtree(Path(OUT, "claims"), ignore_errors=True)
if PARALLEL_GPUS and N_GPUS >= 2:
    wait([worker([g], single, ["--gpu", str(g), "--claims", "--concurrent"]) for g in (0, 1)], t0)
else:
    wait([worker([0], single, ["--gpu", "0"])], t0)
if split and N_GPUS >= 2:          # 7B fp16: one worker that sees both GPUs
    wait([worker(list(range(N_GPUS)), split)], t0)
print(f"All transformers runs: {(time.perf_counter() - t0) / 60:.0f} min")
!tail -n 25 {OUT}/worker_*.log
"""),
    code("""
if QUICK:   # scale the quick runs up to the full run, then lay them out on the GPUs as the workers would
    full_cases, full_sweep, full_bs = 25 * 8, 4 * 8, [1, 2, 4, 8, 16, 32]
    sweep_runs_ratio = (len(full_bs) + 1) / (len(BATCH_SIZES) + 1)   # the full sweep has more runs
    est = {}
    for rid, (_, st) in load_runs(OUT).items():
        if rid.startswith("vllm"):
            continue
        cfg, kind = rid.split("__")
        per_conv = st["wall_seconds"] / st["conversations"]
        add = per_conv * (full_cases if kind == "main" else full_sweep * sweep_runs_ratio)
        est[cfg] = est.get(cfg, 0) + add + st.get("load_seconds", 0) * (kind == "main")
    for cfg, s in est.items():
        print(f"  {cfg}: about {s / 60:.0f} min")
    gpus = [0.0, 0.0] if PARALLEL_GPUS and N_GPUS >= 2 else [0.0]
    for cfg in single:                 # each config goes to whichever GPU frees up first
        gpus[gpus.index(min(gpus))] += est.get(cfg, 0)
    total = (max(gpus) + sum(est.get(c, 0) for c in split)) / 3600
    print(f"Estimated full run: {total:.1f} h plus model downloads and vLLM" + (
        " -> too close to Kaggle's 12 h limit: split RUN_CONFIGS across two commits" if total > 10.5 else ""))
"""),
    md("## Section 5 (optional): vLLM\nvLLM pins its own torch, so it runs in a separate virtual environment "
       "and a separate process. If it fails on the T4 the error is recorded in the report and nothing else is "
       "affected."),
    code("""
if RUN_VLLM:
    env_dir = VLLM_ENV
    if vllm_install is not None:       # started in the background before the transformers runs
        vllm_install.wait()
        print("vLLM install exit code", vllm_install.returncode)
        print(open(f"{OUT}/vllm_install.log").read()[-1500:])
    todo = [pc for pc in ("on", "off") if not run_done(OUT, f"vllm-qwen2.5-3b-fp16__prefix-cache-{pc}")]
    if not vllm_ready():               # install failed: record it and move on
        for pc in todo:
            save_run(OUT, f"vllm-qwen2.5-3b-fp16__prefix-cache-{pc}", [],
                     {"engine": "vllm", "error": "vLLM environment could not be created; see vllm_install.log"})
        todo = []
    both = PARALLEL_GPUS and N_GPUS >= 2 and len(todo) == 2
    procs = []
    for k, pc in enumerate(todo):      # prefix caching on and off, one per GPU when both are free
        gpu = k if both else 0
        cmd = [f"{env_dir}/bin/python", "-u", "-m", "support_agent.vllm_bench",
               "--model", CONFIGS["qwen2.5-3b-fp16"]["model"], "--out", OUT, "--n-per-category", str(N_PER_CATEGORY),
               "--sweep-per-category", str(SWEEP_PER_CATEGORY), "--seed", str(SEED), "--max-steps", str(MAX_STEPS),
               "--prefix-caching", pc, "--gpu", str(gpu),
               "--compare-with", run_id("qwen2.5-3b-fp16", f"bs{max(BATCH_SIZES)}")] + (["--concurrent"] if both else [])
        env = {**os.environ, "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": str(gpu)}
        log = open(f"{OUT}/vllm_prefix_{pc}.log", "w")
        procs.append((pc, subprocess.Popen(cmd, cwd=PKG, env=env, stdout=log, stderr=subprocess.STDOUT)))
        if not both:                   # one GPU: let this run finish before starting the next
            try:
                procs[-1][1].wait(timeout=3600)
            except subprocess.TimeoutExpired:
                procs[-1][1].kill()
    for pc, p in procs:
        try:
            p.wait(timeout=3600)
        except subprocess.TimeoutExpired:
            p.kill(); p.wait()
        rid = f"vllm-qwen2.5-3b-fp16__prefix-cache-{pc}"
        if not run_done(OUT, rid):
            save_run(OUT, rid, [], {"engine": "vllm", "error": "did not finish within 1 hour or crashed; see the log"})
        print(rid, "exit code", p.returncode)
!tail -n 15 {OUT}/vllm_prefix_*.log
"""),
    code("""
shutil.make_archive(OUT, "zip", OUT)   # raw results first: nothing below can lose them
print("Raw results saved:", OUT + ".zip")
"""),
    md("## Results"),
    safe_code("""
from IPython.display import Markdown, display
notes = (f"{len(cases)} cases ({N_PER_CATEGORY} per category, seed {SEED}); batch-size workload {len(sweep)} "
         f"conversations; Kaggle {torch.cuda.get_device_name(0)} x{N_GPUS}; transformers {transformers.__version__}; "
         f"greedy decoding; at most {MAX_STEPS} model calls per conversation. Energy is NVML board power of the GPUs "
         "a model runs on, idle draw included. GPU-s / conv = wall time x GPUs used / conversations."
         + (" Single-GPU configurations ran two at a time, one per T4, sharing the machine's CPU cores; 7B fp16 ran "
            "alone across both GPUs." if PARALLEL_GPUS and N_GPUS >= 2 else ""))
report, tables = build_report(OUT, cases, bank, reference=REFERENCE, notes=notes)
Path(OUT, "SYSTEMS_RESULTS.md").write_text(report, encoding="utf-8")
json.dump(tables, open(f"{OUT}/tables.json", "w"), indent=1, default=str)
display(Markdown(report))
"""),
    safe_code("""
import matplotlib.pyplot as plt
fig, axes = plt.subplots(1, 3, figsize=(17, 4.6))
ax = axes[0]
for r in tables["main"]:
    if r["resolved"] is None or r["gpu_s_per_conv"] is None:
        continue
    lo, hi = r["resolved_ci"]
    ax.errorbar(r["gpu_s_per_conv"], 100 * r["resolved"], yerr=[[100 * (r["resolved"] - lo)], [100 * (hi - r["resolved"])]],
                fmt="o", capsize=3)
    ax.annotate(r["config"].replace("qwen2.5-", ""), (r["gpu_s_per_conv"], 100 * r["resolved"]), fontsize=8,
                xytext=(4, 4), textcoords="offset points")
ax.set_xscale("log"); ax.set_xlabel("GPU-seconds per conversation (log)"); ax.set_ylabel("resolved (%)")
ax.set_title("Quality against serving cost")
for cfg in sorted({r["config"] for r in tables["batch"]}):
    rows = sorted((r for r in tables["batch"] if r["config"] == cfg), key=lambda r: r["batch"])
    axes[1].plot([r["batch"] for r in rows], [r["conversations_per_hour"] for r in rows], "o-", label=cfg)
    axes[2].plot([r["batch"] for r in rows], [r["completion_p95_s"] for r in rows], "o-", label=cfg)
for ax, title, ylabel in ((axes[1], "Throughput", "conversations per hour"),
                          (axes[2], "Waiting time", "p95 completion time (s)")):
    ax.set_xscale("log", base=2); ax.set_xlabel("batch size"); ax.set_ylabel(ylabel); ax.set_title(title)
    ax.legend(fontsize=8)
plt.tight_layout(); plt.savefig(f"{OUT}/systems_figures.png", dpi=150); plt.show()
"""),
    md("## Where quantisation changed the decision\nCases where the 4-bit 7B model did something different from "
       "the fp16 7B model. Read these before writing anything up."),
    safe_code("""
runs = load_runs(OUT)
a, b = run_id("qwen2.5-7b-nf4", "main"), run_id("qwen2.5-7b-fp16", "main")
if a in runs and b in runs:
    fp16 = {o["case_id"]: o for o in runs[b][0]}
    by_id = {c.case_id: c for c in cases}
    flips = pd.DataFrame([{"case_id": o["case_id"], "category": by_id[o["case_id"]].category,
                           "gold": by_id[o["case_id"]].gold_decision, "fp16": fp16[o["case_id"]]["decision"],
                           "nf4": o["decision"], "message": by_id[o["case_id"]].message}
                          for o in runs[a][0] if o["case_id"] in fp16 and o["decision"] != fp16[o["case_id"]]["decision"]])
    print(len(flips), "decisions changed")
    display(flips)
"""),
    code("""
shutil.make_archive(OUT, "zip", OUT)   # again, now with the report and figures
print("Download:", OUT + ".zip")
"""),
]

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
                                                  "name": "python3"},
                                   "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 5}
for c in nb["cells"]:
    c["source"] = c["source"].splitlines(keepends=True)
out = ROOT / "notebooks" / "kaggle_systems.ipynb"
out.parent.mkdir(exist_ok=True)
out.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
print("wrote", out, "with", len(cells), "cells")
