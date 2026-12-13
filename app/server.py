"""HTTP API for the support agent.

    uvicorn app.server:app --port 8000
    AGENT_BACKEND=rules (default, CPU) or AGENT_BACKEND=hf (GPU; MODEL_ID, LOAD_IN_4BIT)

The bank behind the API is the synthetic evaluation bank, so you can query any customer id from the test set.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi import FastAPI, HTTPException  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

from support_agent.agent import Request, run_agent  # noqa: E402
from support_agent.baseline import rules_agent  # noqa: E402
from support_agent.cases import build_dataset  # noqa: E402
from support_agent.policy import PolicyRetriever  # noqa: E402

BANK, CASES = build_dataset(n_per_category=int(os.getenv("N_PER_CATEGORY", "25")), seed=int(os.getenv("SEED", "7")))
RETRIEVER = PolicyRetriever()
BACKEND_NAME = os.getenv("AGENT_BACKEND", "rules")
BACKEND = None
if BACKEND_NAME == "hf":
    from support_agent.llm import HFBackend
    BACKEND = HFBackend(os.getenv("MODEL_ID", "Qwen/Qwen2.5-7B-Instruct"),
                        load_in_4bit=os.getenv("LOAD_IN_4BIT", "1") == "1", batch_size=1)

app = FastAPI(title="Card-transaction support agent", version="0.1.0")


class ChatRequest(BaseModel):
    customer_id: str = Field(examples=["C0001"])
    message: str = Field(min_length=1, max_length=2000)


class ChatResponse(BaseModel):
    decision: str
    message: str
    escalation_reason: str | None
    disputes_opened: list[str]
    tools_used: list[str]
    llm_calls: int


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "backend": BACKEND_NAME, "customers": len(BANK.transactions)}


@app.get("/examples")
def examples(limit: int = 8) -> list[dict]:
    """A few test-set messages to try, with the customer they belong to."""
    return [{"customer_id": c.customer_id, "message": c.message, "category": c.category} for c in CASES[:limit]]


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest) -> ChatResponse:
    if req.customer_id not in BANK.transactions:
        raise HTTPException(status_code=404, detail="unknown customer id")
    r = Request("api", req.customer_id, req.message)
    out = rules_agent(r, BANK, RETRIEVER) if BACKEND is None else run_agent([r], BANK, BACKEND,
                                                                            retriever=RETRIEVER)[0]
    return ChatResponse(decision=out["decision"], message=out["final_message"],
                        escalation_reason=out["escalation_reason"], disputes_opened=out["disputes_opened"],
                        tools_used=out["tools_used"], llm_calls=out["steps"])
