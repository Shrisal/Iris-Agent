from dataclasses import dataclass

@dataclass
class Order:
    order_id: str
    tier: str
    subtotal_cents: int
    region: str = "US-OR"
    exempt: bool = False
