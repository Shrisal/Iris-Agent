def is_valid_amount(cents: int) -> bool:
    return isinstance(cents, int) and cents >= 0

def is_valid_region(region: str) -> bool:
    return bool(region and region.strip())
