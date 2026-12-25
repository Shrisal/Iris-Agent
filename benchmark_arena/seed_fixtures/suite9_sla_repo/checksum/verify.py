import hmac
from checksum.digest import compute_checksum

def verify_checksum(payload: str, expected: str) -> bool:
    return hmac.compare_digest(compute_checksum(payload), expected.lower())
