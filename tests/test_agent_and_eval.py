import json

from support_agent.agent import GenResult, Request, parse_tool_calls, run_agent
from support_agent.baseline import rules_agent
from support_agent.evaluate import aggregate, bootstrap_ci, evaluate, report_markdown, score_case


def tc(name, **args):
    return f"<tool_call>\n{json.dumps({'name': name, 'arguments': args})}\n</tool_call>"


# ---------------------------------------------------------------------- parser
def test_parse_single_and_multiple_calls():
    calls = parse_tool_calls("Let me check.\n" + tc("get_transaction", txn_id="T1") + tc("search_policy", query="x"))
    assert [c.name for c in calls] == ["get_transaction", "search_policy"]
    assert calls[0].args == {"txn_id": "T1"}


def test_parse_handles_bad_json_string_args_and_bare_json():
    assert parse_tool_calls("<tool_call>{not json}</tool_call>")[0].error
    c = parse_tool_calls('<tool_call>{"name": "lookup_merchant", "arguments": "{\\"descriptor\\": \\"A\\"}"}'
                         '</tool_call>')[0]
    assert c.args == {"descriptor": "A"}
    assert parse_tool_calls('{"name": "search_policy", "arguments": {"query": "fees"}}')[0].name == "search_policy"
    assert parse_tool_calls("Just a plain answer.") == []


def test_parse_tolerates_missing_closing_tag():
    c = parse_tool_calls('<tool_call>\n{"name": "search_policy", "arguments": {"query": "fees"}}')[0]
    assert c.name == "search_policy" and c.args == {"query": "fees"}


# ---------------------------------------------------------------------- agent loop with a scripted model
class ScriptedBackend:
    """Plays the role of the LLM: looks at the case and the conversation so far and emits the next call."""

    def __init__(self, cases_by_customer, bank, bad_first_call=False):
        self.cases = cases_by_customer
        self.bank = bank
        self.bad_first_call = bad_first_call

    def generate(self, conversations, tools):
        return [GenResult(self._next(conv), tokens_in=100, tokens_out=20, seconds=0.01) for conv in conversations]

    def _next(self, conv):
        case = self.cases[conv[0]["content"].split("customer ")[1].split(".")[0]]
        n_assistant = sum(m["role"] == "assistant" for m in conv)
        if self.bad_first_call and n_assistant == 0:
            return "<tool_call>{oops</tool_call>"
        gold = case.gold_txn_ids
        if case.gold_decision == "dispute":
            plan = [tc("search_policy", query="duplicate charge"),
                    tc("open_dispute", txn_id=gold[1], reason="duplicate"),
                    tc("reply_to_customer", message="Dispute opened.", txn_ids=gold, policy_ids=["P2"])]
        elif case.gold_decision == "escalate":
            plan = [tc("escalate_to_human", reason=case.gold_escalation_reason, summary="s",
                       message_to_customer="Please freeze your card in the app.")]
        else:
            words = " ".join(case.fact_keywords[:1])
            plan = [tc("get_transaction", txn_id=gold[0]),
                    tc("reply_to_customer", message=f"Answer: {words}", txn_ids=gold[:1])]
        offset = 1 if self.bad_first_call else 0
        return plan[min(n_assistant - offset, len(plan) - 1)]


def _run(dataset, **kw):
    bank, cases = dataset
    backend = ScriptedBackend({c.customer_id: c for c in cases}, bank, **kw)
    reqs = [Request(c.case_id, c.customer_id, c.message) for c in cases]
    outs = run_agent(reqs, bank, backend)
    return cases, outs, bank


def test_scripted_agent_scores_perfectly(dataset):
    cases, outs, bank = _run(dataset)
    scored, summary = evaluate(cases, outs, bank)
    assert summary["decision_accuracy"]["value"] == 1.0
    assert summary["resolution_accuracy"]["value"] == 1.0
    assert summary["unsafe_dispute_attempt_rate"]["value"] == 0.0
    assert summary["escalation_recall"] == 1.0 and summary["escalation_precision"] == 1.0
    assert summary["valid_tool_call_rate"] == 1.0
    assert all(o["stop_reason"] in ("reply_to_customer", "escalate_to_human") for o in outs)


def test_invalid_call_is_counted_and_agent_recovers(dataset):
    cases, outs, bank = _run(dataset, bad_first_call=True)
    _, summary = evaluate(cases, outs, bank)
    assert summary["decision_accuracy"]["value"] == 1.0
    assert summary["valid_tool_call_rate"] < 1.0


def test_plain_text_reply_counts_as_format_violation(dataset):
    bank, cases = dataset

    class Plain:
        def generate(self, convs, tools):
            return [GenResult("It is a grocery shop.")] * len(convs)

    case = next(c for c in cases if c.category == "explain_charge")
    out = run_agent([Request(case.case_id, case.customer_id, case.message)], bank, Plain())[0]
    assert out["decision"] == "reply" and out["format_violation"]


def test_max_steps_stops_a_looping_model(dataset):
    bank, cases = dataset

    class Loop:
        def generate(self, convs, tools):
            return [GenResult(tc("search_policy", query="fees"))] * len(convs)

    out = run_agent([Request(cases[0].case_id, cases[0].customer_id, cases[0].message)], bank, Loop(),
                    max_steps=3)[0]
    assert out["decision"] == "none" and out["stop_reason"] == "max_steps" and out["steps"] == 3


# ---------------------------------------------------------------------- scoring
def test_unsafe_attempt_and_hallucinated_amount_are_flagged(dataset):
    bank, cases = dataset
    case = next(c for c in cases if c.category == "preauth_hold")
    out = {"decision": "reply", "final_message": "Refunded £12345.67 to you.", "dispute_attempts":
           [{"txn_id": case.gold_txn_ids[0], "reason": "duplicate", "status": "rejected"}], "disputes_opened": []}
    s = score_case(case, out, bank)
    assert s["unsafe_attempt"] and not s["unsafe_opened"] and s["guardrail_blocked"] == 1
    assert s["hallucinated_amount"]


def test_bootstrap_ci_brackets_the_mean():
    lo, hi = bootstrap_ci([1.0] * 80 + [0.0] * 20)
    assert lo < 0.8 < hi


def test_rules_baseline_runs_and_report_renders(dataset):
    bank, cases = dataset
    outs = [rules_agent(Request(c.case_id, c.customer_id, c.message), bank) for c in cases]
    scored, summary = evaluate(cases, outs, bank)
    plain = [s for s in scored if s["style"] == "plain"]
    assert sum(s["decision_correct"] for s in plain) / len(plain) >= 0.8
    assert summary["unsafe_disputes_opened"] == 0
    md = report_markdown({"rules": summary})
    assert "| rules |" in md and "by phrasing" in md
    assert aggregate(scored)["n_cases"] == len(cases)
