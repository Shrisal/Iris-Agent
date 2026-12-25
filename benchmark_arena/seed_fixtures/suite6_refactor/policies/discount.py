TIER_DISCOUNTS = {"vip": 0.10, "gold": 0.05, "standard": 0.0}

def calc_discount_cents(subtotal_cents: int, tier: str) -> int:
    return round(subtotal_cents * TIER_DISCOUNTS.get(tier.lower(), 0.0))
