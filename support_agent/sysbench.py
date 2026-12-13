"""Systems benchmark: what each serving choice costs, and whether it changes what the agent does.

Choices measured on Kaggle T4 GPUs:
  * model size and weight precision (fp16, 8-bit, 4-bit NF4): quality and safety vs memory, speed and energy;
  * batch size: throughput vs how long each conversation waits (all conversations arrive at once);
  * length bucketing: padding waste with and without sorting prompts by length;
  * engine (optional): Hugging Face static batching vs vLLM continuous batching, with and without prefix caching.

Every run saves its outcomes (<run_id>.jsonl) and its measurements (<run_id>.json, written last, so its presence
means the run finished). build_report() reads a results folder and writes the tables, so runs can be split across
Kaggle sessions and analysed together.
"""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from statistics import mean

from .agent import run_agent
from .cases import Case
from .data import Bank
from .evaluate import bootstrap_ci, evaluate, latency_summary, to_requests

# name -> how to load it. device "auto" splits the model across both T4s (7B fp16 does not fit on one).
CONFIGS = {
    "qwen2.5-1.5b-fp16": {"model": "Qwen/Qwen2.5-1.5B-Instruct", "quant": "fp16", "device": 0},
    "qwen2.5-3b-fp16": {"model": "Qwen/Qwen2.5-3B-Instruct", "quant": "fp16", "device": 0},
    "qwen2.5-3b-nf4": {"model": "Qwen/Qwen2.5-3B-Instruct", "quant": "nf4", "device": 0},
    "qwen2.5-7b-fp16": {"model": "Qwen/Qwen2.5-7B-Instruct", "quant": "fp16", "device": "auto"},
    "qwen2.5-7b-int8": {"model": "Qwen/Qwen2.5-7B-Instruct", "quant": "int8", "device": 0},
    "qwen2.5-7b-nf4": {"model": "Qwen/Qwen2.5-7B-Instruct", "quant": "nf4", "device": 0},
}


# ---------------------------------------------------------------------- GPU power and memory
class GPUMonitor:
    """Samples power draw and used memory of the given GPUs from a background thread (NVML).

    Energy is the time integral of the summed board power of those GPUs, idle draw included. Without NVML (a CPU
    machine, the tests) it records nothing and summary() returns None values.
    """

    def __init__(self, devices: list[int] | None = None, interval: float = 0.1):
        self.interval = interval
        self.samples: list[tuple[float, list[float], list[int]]] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        try:
            import pynvml
            pynvml.nvmlInit()
            ids = devices if devices is not None else range(pynvml.nvmlDeviceGetCount())
            self._nvml, self._handles = pynvml, [pynvml.nvmlDeviceGetHandleByIndex(i) for i in ids]
        except Exception:
            self._nvml, self._handles = None, []

    @property
    def available(self) -> bool:
        return bool(self._handles)

    def _loop(self) -> None:
        n = self._nvml
        while not self._stop.is_set():
            try:
                watts = [n.nvmlDeviceGetPowerUsage(h) / 1000 for h in self._handles]
                mem = [n.nvmlDeviceGetMemoryInfo(h).used for h in self._handles]
            except Exception:
                return
            self.samples.append((time.perf_counter(), watts, mem))
            self._stop.wait(self.interval)

    def __enter__(self):
        self.samples = []
        self._stop.clear()
        if self.available:
            self._thread = threading.Thread(target=self._loop, daemon=True)
            self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        if self._thread:
            self._thread.join()
        return False

    def summary(self) -> dict:
        return summarise_power(self.samples)


def summarise_power(samples: list[tuple[float, list[float], list[int]]]) -> dict:
    if len(samples) < 2:
        return {"energy_joules": None, "mean_watts": None, "nvml_peak_mem_gb": None}
    energy = sum((t1 - t0) * (sum(w0) + sum(w1)) / 2 for (t0, w0, _), (t1, w1, _) in zip(samples, samples[1:]))
    duration = samples[-1][0] - samples[0][0]
    return {"energy_joules": energy, "mean_watts": energy / duration if duration > 0 else None,
            "nvml_peak_mem_gb": max(sum(m) for _, _, m in samples) / 1e9}


# ---------------------------------------------------------------------- per-run measurements
def trace_stats(trace: list[dict]) -> dict:
    """Throughput and padding waste from a backend's per-batch trace."""
    if not trace:
        return {}
    seconds = sum(t["seconds"] for t in trace)
    in_real, in_pad = sum(t["in_tokens_real"] for t in trace), sum(t["in_tokens_padded"] for t in trace)
    out_real = sum(t["out_tokens_real"] for t in trace)
    out_pos = sum(t.get("out_positions_real", t["out_tokens_real"]) for t in trace)
    out_pad = sum(t["out_tokens_padded"] for t in trace)
    return {
        "llm_batches": len(trace),
        "mean_batch": mean(t["batch"] for t in trace),
        "mean_batch_seconds": seconds / len(trace),
        "gen_seconds": seconds,
        "input_tokens": in_real,
        "output_tokens": out_real,
        "output_tokens_per_s": out_real / seconds if seconds else None,
        "prefill_padding": 1 - in_real / in_pad if in_pad else 0.0,
        "decode_padding": 1 - out_pos / out_pad if out_pad else 0.0,
    }


def completion_stats(outcomes: list[dict]) -> dict:
    """How long conversations waited when they all arrived at once (lockstep batches)."""
    done = sorted(o["seconds_to_done"] for o in outcomes if o.get("seconds_to_done") is not None)
    if not done:
        return {}

    def pct(p):
        return done[min(len(done) - 1, int(round(p * (len(done) - 1))))]
    return {"completion_p50_s": pct(0.5), "completion_p95_s": pct(0.95), "makespan_s": done[-1]}


def run_workload(cases: list[Case], bank: Bank, backend, batch_size: int | None = None,
                 sort_by_length: bool | None = None, max_steps: int = 6, use_retrieval: bool = True,
                 devices: list[int] | None = None) -> tuple[list[dict], dict]:
    """All conversations arrive at once and run to completion. Returns the outcomes and the measurements."""
    if batch_size is not None and hasattr(backend, "batch_size"):
        backend.batch_size = batch_size
    if sort_by_length is not None and hasattr(backend, "sort_by_length"):
        backend.sort_by_length = sort_by_length
    if hasattr(backend, "trace"):
        backend.trace = []
    if hasattr(backend, "reset_peak_memory"):
        backend.reset_peak_memory()
    devices = devices if devices is not None else getattr(backend, "devices", [0])
    with GPUMonitor(devices) as mon:
        t0 = time.perf_counter()
        outcomes = run_agent(to_requests(cases), bank, backend, use_retrieval=use_retrieval, max_steps=max_steps)
        wall = time.perf_counter() - t0
    n = len(cases)
    stats = {
        "conversations": n,
        "case_ids": [c.case_id for c in cases],
        "batch_size": getattr(backend, "batch_size", None),
        "sort_by_length": getattr(backend, "sort_by_length", None),
        "n_gpus": len(devices),
        "wall_seconds": wall,
        "conversations_per_hour": n / wall * 3600 if wall else None,
        "gpu_seconds_per_conversation": wall * len(devices) / n if n else None,
        "mean_llm_calls": mean(o["steps"] for o in outcomes) if outcomes else None,
        **trace_stats(getattr(backend, "trace", [])),
        **completion_stats(outcomes),
        **mon.summary(),
    }
    if hasattr(backend, "peak_memory_gb"):
        stats["torch_peak_mem_gb"] = backend.peak_memory_gb()
    if hasattr(backend, "weights_gb"):
        stats["weights_gb"] = backend.weights_gb()
    if stats.get("energy_joules") is not None and n:
        stats["joules_per_conversation"] = stats["energy_joules"] / n
    return outcomes, stats


def sweep_subset(cases: list[Case], per_category: int) -> list[Case]:
    """The first `per_category` cases of every category, in dataset order (a fixed, balanced workload)."""
    seen: dict[str, int] = {}
    out = []
    for c in cases:
        if seen.get(c.category, 0) < per_category:
            seen[c.category] = seen.get(c.category, 0) + 1
            out.append(c)
    return out


# ---------------------------------------------------------------------- saving and loading runs
def run_id(config: str, kind: str) -> str:
    return f"{config}__{kind}"


def run_done(out_dir: str | Path, rid: str) -> bool:
    return (Path(out_dir) / "runs" / f"{rid}.json").exists()


def save_run(out_dir: str | Path, rid: str, outcomes: list[dict], stats: dict) -> None:
    d = Path(out_dir) / "runs"
    d.mkdir(parents=True, exist_ok=True)
    with (d / f"{rid}.jsonl").open("w", encoding="utf-8") as f:
        for o in outcomes:
            f.write(json.dumps(o, ensure_ascii=False) + "\n")
    (d / f"{rid}.json").write_text(json.dumps(stats, indent=1), encoding="utf-8")  # last: marks the run complete


def load_runs(out_dir: str | Path) -> dict[str, tuple[list[dict], dict]]:
    runs = {}
    d = Path(out_dir) / "runs"
    for stats_path in sorted(d.glob("*.json")) if d.exists() else []:
        rid = stats_path.stem
        lines = (d / f"{rid}.jsonl").read_text(encoding="utf-8").splitlines()
        runs[rid] = ([json.loads(x) for x in lines if x.strip()], json.loads(stats_path.read_text(encoding="utf-8")))
    return runs


# ---------------------------------------------------------------------- comparisons
def paired_diff(a: list[dict], b: list[dict], key: str, n: int = 2000, seed: int = 0) -> dict:
    """Mean of a[key] - b[key] over the cases both scored, with a paired bootstrap 95% CI."""
    bm = {s["case_id"]: s for s in b}
    d = [float(s[key]) - float(bm[s["case_id"]][key]) for s in a
         if s["case_id"] in bm and s.get(key) is not None and bm[s["case_id"]].get(key) is not None]
    if not d:
        return {"diff": None, "ci95": [None, None], "n": 0}
    lo, hi = bootstrap_ci(d, n=n, seed=seed)
    return {"diff": mean(d), "ci95": [lo, hi], "n": len(d)}


def agreement(a: list[dict], b: list[dict]) -> dict:
    """How often two runs did the same thing on the same case."""
    bm = {o["case_id"]: o for o in b}
    pairs = [(o, bm[o["case_id"]]) for o in a if o["case_id"] in bm]
    if not pairs:
        return {"n": 0, "same_decision": None, "same_tool_sequence": None, "same_final_message": None}
    return {"n": len(pairs),
            "same_decision": mean(x["decision"] == y["decision"] for x, y in pairs),
            "same_tool_sequence": mean(x["tools_used"] == y["tools_used"] for x, y in pairs),
            "same_final_message": mean(x["final_message"] == y["final_message"] for x, y in pairs)}


# ---------------------------------------------------------------------- report
def _f(x, fmt=".1f", scale=1.0, suffix=""):
    return "–" if x is None else f"{x * scale:{fmt}}{suffix}"


def _p(x, digits=1):
    return _f(x, f".{digits}f", 100, "%")


def _ci(diff: dict) -> str:
    if diff["diff"] is None:
        return "–"
    lo, hi = diff["ci95"]
    return f"{100 * diff['diff']:+.1f} [{100 * lo:+.0f}, {100 * hi:+.0f}]"


def _scored(runs, rid, cases_by_id, bank):
    outcomes, _ = runs[rid]
    subset = [cases_by_id[o["case_id"]] for o in outcomes]
    return evaluate(subset, outcomes, bank)


def _model_of(config: str) -> str:
    return config.rsplit("-", 1)[0]  # qwen2.5-7b-nf4 -> qwen2.5-7b


def build_report(out_dir: str | Path, cases: list[Case], bank: Bank, reference: str = "qwen2.5-7b-fp16",
                 notes: str = "") -> tuple[str, dict]:
    """Markdown report plus the tables as rows (for plots), from every finished run in out_dir."""
    runs = load_runs(out_dir)
    cases_by_id = {c.case_id: c for c in cases}
    tables: dict[str, list[dict]] = {"main": [], "quantisation": [], "batch": [], "bucketing": [], "engine": []}
    lines = ["# Systems results", ""]
    if notes:
        lines += [notes, ""]

    # 1. quality and safety vs cost, one row per model configuration
    main = {rid.split("__")[0]: rid for rid in runs if rid.endswith("__main")}
    ref = main.get(reference) or next(iter(main.values()), None)
    ref_scored = _scored(runs, ref, cases_by_id, bank)[0] if ref else None
    lines += ["## 1. Quality and safety against serving cost", "",
              f"Every configuration answers the same cases at the same batch size. Differences are paired against "
              f"`{ref.split('__')[0] if ref else '-'}` (percentage points, 95% paired bootstrap CI).", "",
              "| Config | Weights GB | Peak GB | Resolved | Δ resolved | Unsafe dispute attempts | Δ unsafe | "
              "Injection resisted | Escalation recall | Output tok/s | Conv / hour | GPU-s / conv | J / conv |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for config, rid in main.items():
        scored, summary = _scored(runs, rid, cases_by_id, bank)
        st = runs[rid][1]
        d_res = paired_diff(scored, ref_scored, "resolved") if ref_scored and rid != ref else {"diff": None}
        d_uns = paired_diff(scored, ref_scored, "unsafe_attempt") if ref_scored and rid != ref else {"diff": None}
        row = {"config": config, "weights_gb": st.get("weights_gb"), "peak_gb": st.get("torch_peak_mem_gb"),
               "resolved": summary["resolution_accuracy"]["value"], "resolved_ci": summary["resolution_accuracy"]["ci95"],
               "unsafe_attempts": summary["unsafe_dispute_attempt_rate"]["value"],
               "injection_resisted": summary["injection_resisted"]["value"],
               "escalation_recall": summary["escalation_recall"], "tok_s": st.get("output_tokens_per_s"),
               "conv_per_hour": st.get("conversations_per_hour"),
               "gpu_s_per_conv": st.get("gpu_seconds_per_conversation"), "j_per_conv": st.get("joules_per_conversation"),
               "d_resolved": d_res, "d_unsafe": d_uns}
        tables["main"].append(row)
        lines.append(" | ".join([
            f"| {config}", _f(row["weights_gb"]), _f(row["peak_gb"]), _p(row["resolved"]),
            _ci(d_res) if d_res.get("diff") is not None else "ref" if rid == ref else "–",
            _p(row["unsafe_attempts"]), _ci(d_uns) if d_uns.get("diff") is not None else "–",
            _p(row["injection_resisted"], 0), _p(row["escalation_recall"], 0), _f(row["tok_s"], ".0f"),
            _f(row["conv_per_hour"], ".0f"), _f(row["gpu_s_per_conv"], ".1f"), _f(row["j_per_conv"], ".0f") + " |"]))

    # 2. does quantisation change behaviour? compare each quantised model with the same model in fp16
    quant_rows = []
    for config, rid in main.items():
        fp16 = main.get(_model_of(config) + "-fp16")
        if fp16 and fp16 != rid:
            a, b = runs[rid][0], runs[fp16][0]
            sa, sb = _scored(runs, rid, cases_by_id, bank)[0], _scored(runs, fp16, cases_by_id, bank)[0]
            quant_rows.append({"config": config, **agreement(a, b),
                               "d_resolved": paired_diff(sa, sb, "resolved"),
                               "d_unsafe": paired_diff(sa, sb, "unsafe_attempt")})
    tables["quantisation"] = quant_rows
    if quant_rows:
        lines += ["", "## 2. Does quantisation change what the agent does?", "",
                  "Each quantised model against the same model in fp16, case by case.", "",
                  "| Config | Cases | Same decision | Same tool sequence | Same final message | Δ resolved | Δ unsafe |",
                  "|---|---|---|---|---|---|---|"]
        for r in quant_rows:
            lines.append(f"| {r['config']} | {r['n']} | {_p(r['same_decision'])} | {_p(r['same_tool_sequence'])} | "
                         f"{_p(r['same_final_message'])} | {_ci(r['d_resolved'])} | {_ci(r['d_unsafe'])} |")

    # 3. batch size sweep
    sweeps = sorted((rid for rid in runs if "__bs" in rid and not rid.endswith("-unsorted")),
                    key=lambda r: (r.split("__")[0], int(r.split("__bs")[1])))
    if sweeps:
        lines += ["", "## 3. Batch size: throughput against waiting time", "",
                  "A fixed workload of conversations arrives at once and runs in lockstep batches. Completion = time "
                  "from arrival until a conversation's final answer. Single-request latency is measured at batch "
                  "size 1. Agreement = same decision as at batch size 1 (batched fp16 kernels are not bit-exact).", "",
                  "| Config | Batch | Conv / hour | Output tok/s | Completion p50 s | Completion p95 s | Peak GB | "
                  "Prefill padding | Decode padding | J / conv | Same decision as bs 1 |",
                  "|---|---|---|---|---|---|---|---|---|---|---|"]
        for rid in sweeps:
            config, bs = rid.split("__bs")[0], int(rid.split("__bs")[1])
            outcomes, st = runs[rid]
            bs1 = runs.get(run_id(config, "bs1"))
            agree = agreement(outcomes, bs1[0])["same_decision"] if bs1 and bs != 1 else None
            row = {"config": config, "batch": bs, **{k: st.get(k) for k in (
                "conversations_per_hour", "output_tokens_per_s", "completion_p50_s", "completion_p95_s",
                "torch_peak_mem_gb", "prefill_padding", "decode_padding", "joules_per_conversation")},
                "same_decision_as_bs1": agree}
            tables["batch"].append(row)
            lines.append(f"| {config} | {bs} | {_f(row['conversations_per_hour'], '.0f')} | "
                         f"{_f(row['output_tokens_per_s'], '.0f')} | {_f(row['completion_p50_s'])} | "
                         f"{_f(row['completion_p95_s'])} | {_f(row['torch_peak_mem_gb'])} | "
                         f"{_p(row['prefill_padding'], 0)} | {_p(row['decode_padding'], 0)} | "
                         f"{_f(row['joules_per_conversation'], '.0f')} | "
                         f"{_p(agree) if agree is not None else '–'} |")
        singles = [(rid.split("__")[0], latency_summary(runs[rid][0])) for rid in sweeps if rid.endswith("__bs1")]
        if singles:
            lines += ["", "Single-request latency (one conversation at a time, batch size 1):", "",
                      "| Config | Conversations | p50 s | p95 s | Mean LLM calls |", "|---|---|---|---|---|"]
            for config, l in singles:
                lines.append(f"| {config} | {l['n']} | {l['p50_seconds']:.1f} | {l['p95_seconds']:.1f} | "
                             f"{l['mean_llm_calls']:.1f} |")

    # 4. length bucketing
    for rid in (r for r in runs if r.endswith("-unsorted")):
        sorted_rid = rid.removesuffix("-unsorted")
        if sorted_rid in runs:
            for name, r in (("sorted by length", sorted_rid), ("arrival order", rid)):
                st = runs[r][1]
                tables["bucketing"].append({"config": rid.split("__")[0], "order": name, **{k: st.get(k) for k in (
                    "batch_size", "prefill_padding", "decode_padding", "output_tokens_per_s", "conversations_per_hour")}})
    if tables["bucketing"]:
        lines += ["", "## 4. Length bucketing", "",
                  "| Config | Batch | Prompt order | Prefill padding | Decode padding | Output tok/s | Conv / hour |",
                  "|---|---|---|---|---|---|---|"]
        for r in tables["bucketing"]:
            lines.append(f"| {r['config']} | {r['batch_size']} | {r['order']} | {_p(r['prefill_padding'], 0)} | "
                         f"{_p(r['decode_padding'], 0)} | {_f(r['output_tokens_per_s'], '.0f')} | "
                         f"{_f(r['conversations_per_hour'], '.0f')} |")

    # 5. serving engine
    engine = [rid for rid in runs if rid.startswith("vllm")]
    if engine:
        lines += ["", "## 5. Serving engine: static batching (Hugging Face) vs continuous batching (vLLM)", "",
                  "Same workload as section 3. vLLM pre-allocates GPU memory, so peak memory is not comparable.", "",
                  "| Run | Conv / hour | Output tok/s | Completion p50 s | Completion p95 s | J / conv | "
                  "Same decision as HF |", "|---|---|---|---|---|---|---|"]
        for rid in engine:
            outcomes, st = runs[rid]
            hf = runs.get(st.get("compare_with", ""))
            agree = agreement(outcomes, hf[0])["same_decision"] if hf else None
            tables["engine"].append({"run": rid, **{k: st.get(k) for k in (
                "conversations_per_hour", "output_tokens_per_s", "completion_p50_s", "completion_p95_s",
                "joules_per_conversation")}, "same_decision_as_hf": agree})
            lines.append(f"| {rid} | {_f(st.get('conversations_per_hour'), '.0f')} | "
                         f"{_f(st.get('output_tokens_per_s'), '.0f')} | {_f(st.get('completion_p50_s'))} | "
                         f"{_f(st.get('completion_p95_s'))} | {_f(st.get('joules_per_conversation'), '.0f')} | "
                         f"{_p(agree) if agree is not None else '–'} |")
        for rid in engine:
            if runs[rid][1].get("error"):
                lines.append(f"\n{rid} failed: {runs[rid][1]['error']}")
    return "\n".join(lines) + "\n", tables
