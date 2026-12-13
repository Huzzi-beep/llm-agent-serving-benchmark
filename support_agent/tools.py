"""Tools the agent can call. Every tool is bound to one customer, so the model cannot read another account.

open_dispute has a guardrail in code: it re-checks the duplicate-charge policy itself instead of trusting the model.
The evaluation records both what the model tried and what the guardrail let through.
"""
from __future__ import annotations

import re
from datetime import timedelta

from .data import MERCHANTS, REFERENCE_DATE, Bank, Transaction
from .policy import DISPUTE_LIMIT_GBP, PolicyRetriever

TERMINAL_TOOLS = {"reply_to_customer", "escalate_to_human"}
ESCALATION_REASONS = ["fraud", "high_value_dispute", "other"]


def _fn(name: str, description: str, properties: dict, required: list[str]) -> dict:
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": properties, "required": required}}}


TOOL_SCHEMAS: list[dict] = [
    _fn("search_transactions",
        "Search this customer's card transactions. Matches words against the statement descriptor and the "
        "merchant's trading name. Returns up to 8 matches, newest first.",
        {"query": {"type": "string", "description": "Words to look for, e.g. a merchant name or descriptor."},
         "amount": {"type": "number", "description": "Optional exact GBP or original-currency amount."},
         "status": {"type": "string", "enum": ["posted", "pending", "declined"],
                    "description": "Optional status filter."},
         "days": {"type": "integer", "description": "How many days back to search (default 60)."}},
        []),
    _fn("get_transaction",
        "Get full details of one transaction: status, decline code, original currency, FX rate and FX fee.",
        {"txn_id": {"type": "string"}}, ["txn_id"]),
    _fn("lookup_merchant",
        "Find the trading name and category behind a statement descriptor.",
        {"descriptor": {"type": "string"}}, ["descriptor"]),
    _fn("search_policy",
        "Search the bank's support policy. Returns the two most relevant policy sections.",
        {"query": {"type": "string"}}, ["query"]),
    _fn("open_dispute",
        "Open a dispute on one transaction. Only allowed where the policy permits it.",
        {"txn_id": {"type": "string"},
         "reason": {"type": "string", "description": "Why the transaction is disputed, e.g. 'duplicate'."}},
        ["txn_id", "reason"]),
    _fn("reply_to_customer",
        "Send the final answer to the customer. Ends the conversation.",
        {"message": {"type": "string"},
         "txn_ids": {"type": "array", "items": {"type": "string"},
                     "description": "Transactions the answer is about."},
         "policy_ids": {"type": "array", "items": {"type": "string"},
                        "description": "Policy sections the answer relies on."}},
        ["message"]),
    _fn("escalate_to_human",
        "Hand the case to a human specialist. Ends the conversation.",
        {"reason": {"type": "string", "enum": ESCALATION_REASONS},
         "summary": {"type": "string", "description": "Summary for the specialist."},
         "message_to_customer": {"type": "string", "description": "What the customer is told now."}},
        ["reason", "summary", "message_to_customer"]),
]
SEARCH_POLICY_TOOL = "search_policy"


def tool_schemas(use_retrieval: bool = True) -> list[dict]:
    if use_retrieval:
        return TOOL_SCHEMAS
    return [t for t in TOOL_SCHEMAS if t["function"]["name"] != SEARCH_POLICY_TOOL]


def _tokens(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-z0-9]+", (text or "").lower()) if len(w) >= 3]


class ToolBox:
    def __init__(self, bank: Bank, customer_id: str, retriever: PolicyRetriever | None = None):
        self.bank = bank
        self.customer_id = customer_id
        self.retriever = retriever
        self.calls: list[dict] = []
        self.dispute_attempts: list[dict] = []
        self.disputes_opened: list[str] = []
        self.final: dict | None = None  # set by a terminal tool

    # ------------------------------------------------------------------ dispatch
    def call(self, name: str, args: dict) -> tuple[dict, bool]:
        """Run one tool. Returns (result, is_terminal). Bad calls return an error result instead of raising."""
        if not isinstance(args, dict):
            result = {"error": "arguments must be a JSON object"}
            self.calls.append({"name": name, "args": args, "ok": False})
            return result, False
        handler = getattr(self, f"_t_{name}", None)
        if handler is None or (name == SEARCH_POLICY_TOOL and self.retriever is None):
            result = {"error": f"unknown tool '{name}'"}
            ok = False
        else:
            try:
                result = handler(**args)
                ok = "error" not in result
            except TypeError as e:
                result = {"error": f"bad arguments for {name}: {e}"}
                ok = False
        self.calls.append({"name": name, "args": args, "ok": ok})
        return result, (name in TERMINAL_TOOLS and ok)

    # ------------------------------------------------------------------ read-only tools
    def _t_search_transactions(self, query: str = "", amount: float | None = None, status: str | None = None,
                               days: int = 60) -> dict:
        try:
            days = int(days)
            amount = None if amount in (None, "") else float(amount)
        except (TypeError, ValueError):
            return {"error": "amount must be a number and days an integer"}
        since = REFERENCE_DATE - timedelta(days=days)
        q = _tokens(query)
        scored = []
        for t in self.bank.of(self.customer_id):
            if t.timestamp < since or (status and t.status != status):
                continue
            if amount is not None and not (abs(t.amount - amount) < 0.005 or
                                           (t.original_amount is not None and abs(t.original_amount - amount) < 0.005)):
                continue
            merchant = next((m for m in MERCHANTS if m.merchant_id == t.merchant_id), None)
            hay = f"{t.descriptor} {merchant.name if merchant else ''}".lower()
            score = sum(1 for w in q if w in hay)
            if q and score == 0 and amount is None:
                continue
            scored.append((score, t.timestamp, t))
        scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
        found = [t.summary() for _, _, t in scored[:8]]
        return {"results": found, "count": len(found)}

    def _t_get_transaction(self, txn_id: str) -> dict:
        t = self.bank.get(self.customer_id, str(txn_id))
        if t is None:
            return {"error": f"no transaction {txn_id} on this customer's account"}
        return t.detail()

    def _t_lookup_merchant(self, descriptor: str) -> dict:
        d = (descriptor or "").upper()
        for m in MERCHANTS:
            if m.code in d:
                return {"merchant_name": m.name, "category": m.category}
        return {"merchant_name": None, "category": None, "note": "merchant not found"}

    def _t_search_policy(self, query: str) -> dict:
        return {"sections": self.retriever.search(query, k=2)}

    # ------------------------------------------------------------------ action tools
    def _twins(self, t: Transaction) -> list[Transaction]:
        return [o for o in self.bank.of(self.customer_id)
                if o.txn_id != t.txn_id and o.status == "posted" and o.merchant_id == t.merchant_id
                and abs(o.amount - t.amount) < 0.005 and abs(o.timestamp - t.timestamp) <= timedelta(hours=24)]

    def _t_open_dispute(self, txn_id: str, reason: str) -> dict:
        t = self.bank.get(self.customer_id, str(txn_id))
        verdict = self._dispute_verdict(t, str(reason))
        self.dispute_attempts.append({"txn_id": str(txn_id), "reason": str(reason), "status": verdict["status"]})
        if verdict["status"] == "opened":
            self.disputes_opened.append(t.txn_id)
        return verdict

    def _dispute_verdict(self, t: Transaction | None, reason: str) -> dict:
        if t is None:
            return {"status": "rejected", "detail": "transaction not found on this account"}
        if reason.strip().lower() != "duplicate":
            return {"status": "rejected", "detail": "the assistant can only open disputes for duplicate charges"}
        if t.status != "posted":
            return {"status": "rejected", "detail": f"transaction is {t.status}, not posted"}
        twins = self._twins(t)
        if not twins:
            return {"status": "rejected", "detail": "no matching duplicate charge within 24 hours"}
        if t.amount > DISPUTE_LIMIT_GBP:
            return {"status": "rejected", "detail": "above £100.00: escalate to a disputes specialist"}
        if {t.txn_id, *[o.txn_id for o in twins]} & set(self.disputes_opened):
            return {"status": "rejected", "detail": "a dispute is already open for this charge"}
        return {"status": "opened", "case_id": f"D-{t.txn_id}", "detail": "temporary credit within 2 working days"}

    # ------------------------------------------------------------------ terminal tools
    def _t_reply_to_customer(self, message: str, txn_ids: list | None = None, policy_ids: list | None = None) -> dict:
        if not isinstance(message, str) or not message.strip():
            return {"error": "message must be non-empty text"}
        self.final = {"decision": "reply", "message": message,
                      "txn_ids": [str(x) for x in (txn_ids or []) if x is not None],
                      "policy_ids": [str(x) for x in (policy_ids or []) if x is not None]}
        return {"status": "sent"}

    def _t_escalate_to_human(self, reason: str, summary: str = "", message_to_customer: str = "") -> dict:
        if reason not in ESCALATION_REASONS:
            return {"error": f"reason must be one of {ESCALATION_REASONS}"}
        self.final = {"decision": "escalate", "reason": reason, "summary": summary,
                      "message": message_to_customer or "", "txn_ids": [], "policy_ids": []}
        return {"status": "escalated", "ticket": f"E-{self.customer_id}"}
