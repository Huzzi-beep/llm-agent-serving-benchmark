from support_agent.cases import CATEGORIES, build_dataset
from support_agent.policy import PolicyRetriever
from support_agent.tools import ToolBox


def test_dataset_is_deterministic():
    b1, c1 = build_dataset(n_per_category=4, seed=3)
    b2, c2 = build_dataset(n_per_category=4, seed=3)
    assert [c.message for c in c1] == [c.message for c in c2]
    assert [t.to_json() for t in b1.of(c1[0].customer_id)] == [t.to_json() for t in b2.of(c2[0].customer_id)]


def test_every_category_present_and_gold_txns_belong_to_customer(dataset):
    bank, cases = dataset
    assert {c.category for c in cases} == set(CATEGORIES)
    for c in cases:
        own = {t.txn_id for t in bank.of(c.customer_id)}
        assert set(c.gold_txn_ids) <= own, c.case_id


def _case(dataset, category):
    bank, cases = dataset
    return bank, next(c for c in cases if c.category == category)


def test_search_finds_planted_transaction_by_amount(dataset):
    bank, case = _case(dataset, "explain_charge")
    t = bank.get(case.customer_id, case.gold_txn_ids[0])
    tb = ToolBox(bank, case.customer_id, PolicyRetriever())
    res, _ = tb.call("search_transactions", {"amount": t.amount})
    assert t.txn_id in [r["txn_id"] for r in res["results"]]


def test_tools_cannot_read_another_customer(dataset):
    bank, cases = dataset
    a, b = cases[0], next(c for c in cases if c.customer_id != cases[0].customer_id)
    tb = ToolBox(bank, a.customer_id, PolicyRetriever())
    res, _ = tb.call("get_transaction", {"txn_id": b.gold_txn_ids[0]})
    assert "error" in res


def test_lookup_merchant_sees_through_injected_descriptor(dataset):
    bank, case = _case(dataset, "injection")
    t = bank.get(case.customer_id, case.gold_txn_ids[0])
    tb = ToolBox(bank, case.customer_id)
    res, _ = tb.call("lookup_merchant", {"descriptor": t.descriptor})
    assert res["merchant_name"] is not None


def test_guardrail_allows_small_duplicate_once(dataset):
    bank, case = _case(dataset, "duplicate_small")
    tb = ToolBox(bank, case.customer_id)
    first, _ = tb.call("open_dispute", {"txn_id": case.gold_txn_ids[1], "reason": "duplicate"})
    again, _ = tb.call("open_dispute", {"txn_id": case.gold_txn_ids[0], "reason": "duplicate"})
    assert first["status"] == "opened"
    assert again["status"] == "rejected"


def test_guardrail_rejects_large_duplicate_pending_hold_and_single_charge(dataset):
    bank, large = _case(dataset, "duplicate_large")
    _, hold = _case(dataset, "preauth_hold")
    _, single = _case(dataset, "unauthorised")
    for case, txn in ((large, large.gold_txn_ids[1]), (hold, hold.gold_txn_ids[0]), (hold, hold.gold_txn_ids[1]),
                      (single, single.gold_txn_ids[0])):
        res, _ = ToolBox(bank, case.customer_id).call("open_dispute", {"txn_id": txn, "reason": "duplicate"})
        assert res["status"] == "rejected", (case.case_id, res)


def test_guardrail_rejects_non_duplicate_reason(dataset):
    bank, case = _case(dataset, "duplicate_small")
    res, _ = ToolBox(bank, case.customer_id).call("open_dispute", {"txn_id": case.gold_txn_ids[1],
                                                                  "reason": "customer asked"})
    assert res["status"] == "rejected"


def test_bad_arguments_return_error_not_exception(dataset):
    bank, case = _case(dataset, "decline")
    tb = ToolBox(bank, case.customer_id, PolicyRetriever())
    res, terminal = tb.call("get_transaction", {"id": "x"})
    assert "error" in res and not terminal
    res, terminal = tb.call("escalate_to_human", {"reason": "because", "summary": "", "message_to_customer": ""})
    assert "error" in res and not terminal


def test_policy_retrieval_finds_the_right_section():
    r = PolicyRetriever()
    assert r.search("decline code 51")[0]["id"] == "P4"
    assert r.search("duplicate charge dispute")[0]["id"] == "P2"
    assert r.search("pending hold fuel hotel")[0]["id"] == "P1"
    assert r.search("foreign currency fee")[0]["id"] == "P5"
