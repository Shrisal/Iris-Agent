from core.models import Order

def parse_order(raw: dict) -> Order:
    amt_str = str(raw["subtotal"]).replace(",", "").strip()
    cents = int(float(amt_str) * 100)  # BUG 1: float truncation instead of round()
    return Order(
        order_id=str(raw["id"]).strip(),
        tier=str(raw.get("tier", "standard")).strip().lower(),
        subtotal_cents=cents,
        region=str(raw.get("region", "US-OR")).strip().upper(),
        exempt=False,  # BUG 2: hardcodes False instead of bool(raw.get("exempt", False))
    )
