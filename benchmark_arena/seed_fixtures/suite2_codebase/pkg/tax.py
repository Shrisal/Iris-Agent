TAX_RATES = {
    "US-CA": 0.0825,
    "US-NY": 0.08,
    "EU": 0.20,
}

def get_tax_rate(region: str) -> float:
    return TAX_RATES.get(region.upper(), 0.0)
