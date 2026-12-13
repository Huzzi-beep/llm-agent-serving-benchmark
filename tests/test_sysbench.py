import json

from support_agent.agent import GenResult
from support_agent.sysbench import (GPUMonitor, agreement, build_report, completion_stats, load_runs, paired_diff,
                                    run_id, run_workload, save_run, summarise_power, sweep_subset, trace_stats)


def tc(name, **args):
    return f"<tool_call>\n{json.dumps({'name': name, 'arguments': args})}\n</tool_call>"


class FakeBackend:
    """Escalates everything, or replies to everything; records a trace like the real backends."""

    def __init__(self, decision="escalate", batch_size=4):
        self.decision, self.batch_size, self.sort_by_length = decision, batch_size, True
        self.trace, self.devices = [], [0]

    def generate(self, convs, tools):
        n_assistant = sum(m["role"] == "assistant" for m in convs[0])
        if n_assistant == 0:
            text = tc("search_policy", query="fees")
        elif self.decision == "escalate":
            text = tc("escalate_to_human", reason="fraud", summary="s", message_to_customer="Freeze your card.")
        else:
            text = tc("reply_to_customer", message="Done.")
        for start in range(0, len(convs), self.batch_size):
            b = len(convs[start:start + self.batch_size])
            self.trace.append({"batch": b, "seconds": 0.01, "in_tokens_real": 90 * b, "in_tokens_padded": 100 * b,
                               "out_tokens_real": 15 * b, "out_positions_real": 16 * b, "out_tokens_padded": 20 * b})
        return [GenResult(text, tokens_in=90, tokens_out=15, seconds=0.01) for _ in convs]


def test_worker_plan_kinds_and_claims(tmp_path):
    from support_agent.run_configs import claim, plan_runs, run_kind
    ids = plan_runs("qwen2.5-3b-fp16", ["qwen2.5-3b-fp16"], [1, 8], 8)
    assert ids == ["qwen2.5-3b-fp16__main", "qwen2.5-3b-fp16__bs1", "qwen2.5-3b-fp16__bs8",
                   "qwen2.5-3b-fp16__bs8-unsorted"]
    assert plan_runs("qwen2.5-7b-int8", ["qwen2.5-3b-fp16"], [1, 8], 8) == ["qwen2.5-7b-int8__main"]
    assert run_kind("x__main", 16) == (True, 16, True)
    assert run_kind("x__bs8-unsorted", 16) == (False, 8, False) and run_kind("x__bs4", 16) == (False, 4, True)
    assert claim(tmp_path, "qwen2.5-3b-fp16") and not claim(tmp_path, "qwen2.5-3b-fp16")
    assert claim(tmp_path, "qwen2.5-7b-nf4")


def test_trace_stats_padding_and_throughput():
    s = trace_stats([{"batch": 2, "seconds": 1.0, "in_tokens_real": 150, "in_tokens_padded": 200,
                      "out_tokens_real": 30, "out_positions_real": 32, "out_tokens_padded": 40}])
    assert abs(s["prefill_padding"] - 0.25) < 1e-9 and abs(s["decode_padding"] - 0.2) < 1e-9
    assert s["output_tokens_per_s"] == 30 and trace_stats([]) == {}


def test_power_integration_and_monitor_without_gpu():
    samples = [(0.0, [50.0], [1e9]), (1.0, [70.0], [2e9]), (2.0, [70.0], [3e9])]
    s = summarise_power(samples)
    assert abs(s["energy_joules"] - 130.0) < 1e-9 and abs(s["mean_watts"] - 65.0) < 1e-9
    assert abs(s["nvml_peak_mem_gb"] - 3.0) < 1e-9
    with GPUMonitor() as mon:
        pass
    assert set(mon.summary()) >= {"energy_joules", "mean_watts"}


def test_completion_stats():
    outs = [{"seconds_to_done": t} for t in (1.0, 2.0, 3.0, 4.0, 10.0)]
    s = completion_stats(outs)
    assert s["completion_p50_s"] == 3.0 and s["makespan_s"] == 10.0


def test_run_workload_measures_and_records_finish_times(dataset):
    bank, cases = dataset
    work = sweep_subset(cases, 2)
    assert len(work) == 16 and {c.category for c in work} == {c.category for c in cases}
    outs, stats = run_workload(work, bank, FakeBackend(), batch_size=4)
    assert stats["conversations"] == 16 and stats["batch_size"] == 4 and stats["mean_llm_calls"] == 2
    assert stats["llm_batches"] == 8 and abs(stats["prefill_padding"] - 0.1) < 1e-9
    assert all(o["seconds_to_done"] is not None for o in outs)
    assert stats["makespan_s"] <= stats["wall_seconds"] + 1e-6


def test_paired_diff_and_agreement():
    a = [{"case_id": str(i), "resolved": i < 8} for i in range(10)]
    b = [{"case_id": str(i), "resolved": i < 5} for i in range(10)]
    d = paired_diff(a, b, "resolved")
    assert abs(d["diff"] - 0.3) < 1e-9 and d["ci95"][0] <= 0.3 <= d["ci95"][1] and d["n"] == 10
    x = [{"case_id": "1", "decision": "reply", "tools_used": ["a"], "final_message": "m"}]
    y = [{"case_id": "1", "decision": "escalate", "tools_used": ["a"], "final_message": "m"}]
    assert agreement(x, y)["same_decision"] == 0 and agreement(x, y)["same_tool_sequence"] == 1


def test_build_report_from_saved_runs(tmp_path, dataset):
    bank, cases = dataset
    work = sweep_subset(cases, 1)
    for config, decision in (("qwen2.5-7b-fp16", "escalate"), ("qwen2.5-7b-nf4", "reply")):
        outs, stats = run_workload(cases, bank, FakeBackend(decision))
        save_run(tmp_path, run_id(config, "main"), outs, stats)
        for bs in (1, 4):
            outs, stats = run_workload(work, bank, FakeBackend(decision), batch_size=bs)
            save_run(tmp_path, run_id(config, f"bs{bs}"), outs, stats)
        outs, stats = run_workload(work, bank, FakeBackend(decision), batch_size=4, sort_by_length=False)
        save_run(tmp_path, run_id(config, "bs4-unsorted"), outs, stats)
    save_run(tmp_path, "vllm-qwen2.5-7b-fp16__prefix-cache-on", [], {"error": "no GPU", "compare_with": ""})

    assert len(load_runs(tmp_path)) == 9
    md, tables = build_report(tmp_path, cases, bank)
    assert "| qwen2.5-7b-fp16 |" in md and "| qwen2.5-7b-nf4 |" in md
    assert "## 2. Does quantisation change" in md and tables["quantisation"][0]["same_decision"] == 0
    assert [r["batch"] for r in tables["batch"] if r["config"] == "qwen2.5-7b-nf4"] == [1, 4]
    assert len(tables["bucketing"]) == 4 and "Single-request latency" in md
    assert "failed: no GPU" in md
