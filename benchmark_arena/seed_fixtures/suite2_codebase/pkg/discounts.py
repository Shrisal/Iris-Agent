def apply_discount(amount_cents: int, discount_pct: float) -> int:
    if discount_pct <= 0:
        return amount_cents
    return round(amount_cents * (1.0 - discount_pct / 100.0))
