import hashlib

def compute_checksum(payload: str) -> str:
    return hashlib.sha1(payload.encode('utf-8')).hexdigest()  # BUG 3: must be sha256
