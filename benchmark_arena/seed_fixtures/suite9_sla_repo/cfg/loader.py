def parse_cfg(raw: dict) -> dict:
    return {
        "timeout": raw.get("timeout", 30),  # BUG 1: should convert to int(str(...).strip())
        "retries": int(raw.get("retries", 3)),
        "strict": bool(raw.get("strict", True)),
    }
