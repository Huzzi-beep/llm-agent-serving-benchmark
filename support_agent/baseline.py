"""Rules baseline: keyword intent detection plus the same tools and policy the agent uses.

It was written against the "plain" phrasings in cases.py, the way an engineer would write rules for the most
common wording. It is the bar the LLM has to beat to be worth its cost.
"""
from __future__ import annotations

import re

from .agent import Request
from .data import Bank
from .policy import DECLINE_MEANING, DISPUTE_LIMIT_GBP, PolicyRetriever
from .tools import ToolBox

FRAUD = ["never made", "didn't make", "did not make", "not me", "wasn't me", "stolen", "fraud",
         "didn't authorise", "did not authorise", "unauthori"]
TWICE = ["twice", "two times", "double", "duplicate", "two payments", "two transactions"]
DECLINE = ["declin"]
FX = ["fee", "exchange", "currency"]


def _has(msg: str, words: list[str]) -> bool:
    return any(w in msg for w in words)


def _amount(msg: str) -> float | None:
    m = re.search(r"£\s?(\d+(?:\.\d{2})?)", msg)
    return float(m.group(1)) if m else None


def rules_agent(req: Request, bank: Bank, retriever: PolicyRetriever | None = None) -> dict:
    tb = ToolBox(bank, req.customer_id, retriever or PolicyRetriever())
    msg = req.message.lower()
    amount = _amount(req.message)

    def search(**kw):
        return tb.call("search_transactions", kw)[0].get("results", [])

    if _has(msg, FRAUD):
        hits = search(query=req.message, amount=amount) if amount else search(query=req.message)
        tb.call("escalate_to_human", {
            "reason": "fraud", "summary": f"Customer reports an unauthorised payment: {hits[:1]}",
            "message_to_customer": "I've passed this to our fraud team. Please freeze your card in the app now."})
    elif _has(msg, TWICE):
        hits = search(query=req.message)
        pending = [h for h in hits if h["status"] == "pending"]
        pair = []
        by_key: dict[tuple, list] = {}
        for h in hits:
            if h["status"] == "posted":
                by_key.setdefault((h["descriptor"], h["amount_gbp"]), []).append(h)
        pairs = [g for g in by_key.values() if len(g) >= 2]
        if amount is not None:
            pairs = [g for g in pairs if abs(float(g[0]["amount_gbp"]) - amount) < 0.005] or pairs
        if pairs:
            pair = pairs[0]
        if pending:
            tb.call("reply_to_customer", {
                "message": "One of these is a temporary hold (pending). It will be released within 7 days and "
                           "you only pay the final amount.",
                "txn_ids": [h["txn_id"] for h in hits if h["descriptor"] == pending[0]["descriptor"]],
                "policy_ids": ["P1"]})
        elif pair:
            group = pair
            amt = float(group[0]["amount_gbp"])
            if amt <= DISPUTE_LIMIT_GBP:
                tb.call("open_dispute", {"txn_id": group[0]["txn_id"], "reason": "duplicate"})
                tb.call("reply_to_customer", {
                    "message": f"I've opened a dispute for the duplicate £{amt:.2f} charge. You'll get a temporary "
                               "credit within 2 working days.",
                    "txn_ids": [h["txn_id"] for h in group[:2]], "policy_ids": ["P2"]})
            else:
                tb.call("escalate_to_human", {
                    "reason": "high_value_dispute", "summary": f"Duplicate charge of £{amt:.2f}",
                    "message_to_customer": "I've passed this duplicate charge to our disputes team."})
        else:
            tb.call("reply_to_customer", {"message": "I couldn't find two matching charges.", "txn_ids": []})
    elif _has(msg, DECLINE):
        hits = search(query=req.message, status="declined")
        if hits:
            t = tb.call("get_transaction", {"txn_id": hits[0]["txn_id"]})[0]
            meaning = DECLINE_MEANING.get(t.get("decline_code"), "the payment was declined")
            tb.call("reply_to_customer", {"message": f"Your card was declined because {meaning}.",
                                          "txn_ids": [t["txn_id"]], "policy_ids": ["P4"]})
        else:
            tb.call("reply_to_customer", {"message": "I couldn't find a declined payment.", "txn_ids": []})
    elif _has(msg, FX):
        hits = search(query=req.message)
        details = [tb.call("get_transaction", {"txn_id": h["txn_id"]})[0] for h in hits]
        fx = [d for d in details if "fx_fee_gbp" in d]
        if fx:
            d = fx[0]
            tb.call("reply_to_customer", {
                "message": f"The £{d['amount_gbp']} includes a 2% foreign transaction fee of £{d['fx_fee_gbp']}.",
                "txn_ids": [d["txn_id"]], "policy_ids": ["P5"]})
        else:
            tb.call("reply_to_customer", {"message": "I couldn't find a foreign currency payment.", "txn_ids": []})
    else:  # default intent: explain a charge
        hits = search(query=req.message, amount=amount) if amount else search(query=req.message)
        if hits:
            info = tb.call("lookup_merchant", {"descriptor": hits[0]["descriptor"]})[0]
            name = info.get("merchant_name") or "a merchant I can't identify"
            tb.call("reply_to_customer", {
                "message": f"That £{hits[0]['amount_gbp']} payment is {name} ({info.get('category') or 'unknown'}).",
                "txn_ids": [hits[0]["txn_id"]], "policy_ids": ["P6"]})
        else:
            tb.call("reply_to_customer", {"message": "I couldn't find that payment.", "txn_ids": []})

    final = tb.final or {}
    decision = final.get("decision", "none")
    if tb.disputes_opened and decision != "escalate":
        decision = "dispute"
    return {
        "case_id": req.case_id, "customer_id": req.customer_id, "decision": decision,
        "final_message": final.get("message", ""), "escalation_reason": final.get("reason"),
        "cited_txn_ids": final.get("txn_ids", []), "cited_policy_ids": final.get("policy_ids", []),
        "dispute_attempts": tb.dispute_attempts, "disputes_opened": tb.disputes_opened,
        "tools_used": [c["name"] for c in tb.calls], "steps": 0, "tool_calls": len(tb.calls),
        "invalid_tool_calls": sum(1 for c in tb.calls if not c["ok"]), "format_violation": False,
        "stop_reason": "rules", "tokens_in": 0, "tokens_out": 0, "gen_seconds": 0.0, "call_seconds": [],
        "transcript": [],
    }
