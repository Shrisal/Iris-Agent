from dataclasses import dataclass

@dataclass
class Record:
    record_id: str
    region: str
    amount_cents: int
    currency: str = "USD"
    discount_pct: float = 0.0
