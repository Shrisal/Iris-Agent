ALLOWED = {
    "PENDING": {"RUNNING", "DONE"},  # BUG 2: must NOT allow PENDING -> DONE directly
    "RUNNING": {"DONE", "FAILED"},
    "DONE": set(),
    "FAILED": {"PENDING"},
}

def can_transition(src: str, dst: str) -> bool:
    return dst.upper() in ALLOWED.get(src.upper(), set())
