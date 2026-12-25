RATES = {"US-CA": 0.08, "US-NY": 0.08, "US-OR": 0.0}

def calc_tax_cents(subtotal_cents: int, region: str, exempt: bool = False) -> int:
    if exempt:
        return 0
    return round(subtotal_cents * RATES.get(region.upper(), 0.0))
