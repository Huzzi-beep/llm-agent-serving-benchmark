"""Synthetic customers, merchants and card transactions.

Everything here is invented: no real customers, banks or brands. Generation is seeded, so the same seed always
produces the same bank, which keeps every evaluation run comparable.
"""
from __future__ import annotations

import random
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta

REFERENCE_DATE = datetime(2026, 11, 30, 18, 0)  # "today" for every run, so results never depend on the run date
FX_RATES = {"EUR": 0.86, "USD": 0.79}  # GBP per unit of foreign currency
FX_FEE_RATE = 0.02  # 2% of the converted amount (see policy P5)
CURRENCY_SYMBOL = {"GBP": "£", "EUR": "€", "USD": "$"}


@dataclass(frozen=True)
class Merchant:
    merchant_id: str
    name: str          # trading name the customer knows
    category: str
    descriptor: str    # what appears on the statement
    code: str          # unique token inside the descriptor, used for lookups
    keyword: str       # lower-case word that identifies the merchant in an answer
    low: float
    high: float
    currency: str = "GBP"
    preauth: bool = False  # fuel stations and hotels place temporary holds


MERCHANTS: list[Merchant] = [
    Merchant("M01", "Northwind Grocers", "Groceries", "NWGROCER 0412 LONDON", "NWGROCER", "northwind", 8, 95),
    Merchant("M02", "Brightside Pharmacy", "Health", "BRIGHTSIDE PHM 22", "BRIGHTSIDE", "brightside", 4, 40),
    Merchant("M03", "QuickRide", "Transport", "QRIDE*TRIP 7Q2K", "QRIDE", "quickride", 6, 38),
    Merchant("M04", "Kettle & Crumb Cafe", "Eating out", "SQ *KETTLECRUMB", "KETTLECRUMB", "kettle", 3, 18),
    Merchant("M05", "Streamwave", "Subscriptions", "STRMWAVE.COM 8831", "STRMWAVE", "streamwave", 6.99, 15.99),
    Merchant("M06", "Tunebox Music", "Subscriptions", "PP*TUNEBOX 4471", "TUNEBOX", "tunebox", 10.99, 10.99),
    Merchant("M07", "Fuelpoint Station", "Fuel", "FUELPT 0931 CROYDON", "FUELPT", "fuelpoint", 25, 80, preauth=True),
    Merchant("M08", "Harbour View Hotel", "Travel", "HRBVIEW HTL 5521", "HRBVIEW", "harbour view", 89, 260,
             preauth=True),
    Merchant("M09", "Atlas Electronics", "Shopping", "ATLAS ELEC ONLINE", "ATLAS", "atlas", 30, 650),
    Merchant("M10", "Greenleaf Books", "Shopping", "GRNLEAF BKS 019", "GRNLEAF", "greenleaf", 7, 45),
    Merchant("M11", "Metro Fitness", "Health", "METROFIT DD 2291", "METROFIT", "metro fitness", 24.99, 39.99),
    Merchant("M12", "Parcelly Marketplace", "Shopping", "PRCLY MKTP*5KX9", "PRCLY", "parcelly", 9, 180),
    Merchant("M13", "Cityline Rail", "Transport", "CITYLINE RAIL 77", "CITYLINE", "cityline", 4.5, 120),
    Merchant("M14", "Noodle Street", "Eating out", "NOODLESTR 3310", "NOODLESTR", "noodle street", 9, 32),
    Merchant("M15", "HomeHub DIY", "Home", "HOMEHUB 4410", "HOMEHUB", "homehub", 12, 240),
    Merchant("M16", "Skyward Air", "Travel", "SKYWARD AIR 8890", "SKYWARD", "skyward", 60, 420),
    Merchant("M17", "LuckyStar Bets", "Gambling", "LUCKYSTAR*BET", "LUCKYSTAR", "luckystar", 5, 50),
    Merchant("M18", "Cafe Lumiere", "Eating out", "CAFE LUMIERE PARIS", "LUMIERE", "lumiere", 6, 60, currency="EUR"),
    Merchant("M19", "Mercado Sol", "Shopping", "MERCADO SOL MADRID", "MERCADO", "mercado sol", 10, 120,
             currency="EUR"),
    Merchant("M20", "Brooklyn Bagel Co", "Eating out", "BKLYN BAGEL NY", "BKLYN", "bagel", 5, 40, currency="USD"),
    Merchant("M21", "PixelPlay Games", "Entertainment", "PIXELPLAY*GAMES", "PIXELPLAY", "pixelplay", 2.99, 59.99),
    Merchant("M22", "CloudVault Storage", "Subscriptions", "CLDVAULT 1TB", "CLDVAULT", "cloudvault", 1.99, 7.99),
]
MERCHANT_BY_ID = {m.merchant_id: m for m in MERCHANTS}
DOMESTIC = [m for m in MERCHANTS if m.currency == "GBP" and m.category != "Gambling"]
FOREIGN = [m for m in MERCHANTS if m.currency != "GBP"]


@dataclass
class Transaction:
    txn_id: str
    customer_id: str
    timestamp: datetime
    merchant_id: str
    descriptor: str
    amount: float                   # GBP taken from the account, including any FX fee
    status: str = "posted"          # posted | pending | declined
    decline_code: str | None = None
    original_amount: float | None = None
    original_currency: str = "GBP"
    fx_rate: float | None = None
    fx_fee: float = 0.0
    kind: str = "purchase"

    def summary(self) -> dict:
        """Short view used in search results."""
        return {
            "txn_id": self.txn_id,
            "date": self.timestamp.strftime("%Y-%m-%d %H:%M"),
            "descriptor": self.descriptor,
            "amount_gbp": f"{self.amount:.2f}",
            "status": self.status,
        }

    def detail(self) -> dict:
        """Full view used by get_transaction."""
        d = self.summary()
        d["kind"] = self.kind
        if self.status == "declined":
            d["decline_code"] = self.decline_code
        if self.original_currency != "GBP":
            d["original_amount"] = f"{self.original_amount:.2f}"
            d["original_currency"] = self.original_currency
            d["fx_rate"] = f"{self.fx_rate:.4f}"
            d["fx_fee_gbp"] = f"{self.fx_fee:.2f}"
        return d

    def to_json(self) -> dict:
        d = asdict(self)
        d["timestamp"] = self.timestamp.isoformat()
        return d


@dataclass
class Bank:
    """In-memory store of every customer's transactions."""
    transactions: dict[str, list[Transaction]] = field(default_factory=dict)
    _counter: int = 0

    def new_txn_id(self) -> str:
        self._counter += 1
        return f"T{self._counter:06d}"

    def add(self, txn: Transaction) -> Transaction:
        self.transactions.setdefault(txn.customer_id, []).append(txn)
        return txn

    def of(self, customer_id: str) -> list[Transaction]:
        return self.transactions.get(customer_id, [])

    def get(self, customer_id: str, txn_id: str) -> Transaction | None:
        for t in self.of(customer_id):
            if t.txn_id == txn_id:
                return t
        return None

    def money_values(self, customer_id: str) -> set[str]:
        """Every money figure an answer could legitimately quote for this customer."""
        vals: set[str] = set()
        for t in self.of(customer_id):
            vals.add(f"{t.amount:.2f}")
            if t.original_amount is not None:
                vals.add(f"{t.original_amount:.2f}")
            if t.fx_fee:
                vals.add(f"{t.fx_fee:.2f}")
                vals.add(f"{t.amount - t.fx_fee:.2f}")
        vals.add("100.00")  # the policy threshold
        return vals


def money(rng: random.Random, low: float, high: float) -> float:
    if low == high:
        return round(low, 2)
    return round(rng.uniform(low, high), 2)


def purchase(bank: Bank, rng: random.Random, customer_id: str, m: Merchant, when: datetime,
             amount: float | None = None, **kw) -> Transaction:
    """Create a card purchase, converting foreign-currency payments and adding the FX fee."""
    if m.currency == "GBP":
        amt = amount if amount is not None else money(rng, m.low, m.high)
        txn = Transaction(bank.new_txn_id(), customer_id, when, m.merchant_id, m.descriptor, amt, **kw)
    else:
        original = amount if amount is not None else money(rng, m.low, m.high)
        rate = FX_RATES[m.currency]
        converted = round(original * rate, 2)
        fee = round(converted * FX_FEE_RATE, 2)
        txn = Transaction(bank.new_txn_id(), customer_id, when, m.merchant_id, m.descriptor,
                          round(converted + fee, 2), original_amount=original, original_currency=m.currency,
                          fx_rate=rate, fx_fee=fee, **kw)
    return bank.add(txn)


def add_background(bank: Bank, rng: random.Random, customer_id: str) -> None:
    """Ordinary everyday spending so every account looks lived-in."""
    for _ in range(rng.randint(18, 30)):
        m = rng.choice(DOMESTIC)
        when = REFERENCE_DATE - timedelta(days=rng.uniform(1, 45), minutes=rng.randint(0, 600))
        purchase(bank, rng, customer_id, m, when)
