def format_cents(cents: int, currency: str = "USD") -> str:
    return f"{currency} {cents / 100:.2f}"
