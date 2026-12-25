import re

# TODO: Patch this regex/validator to enforce SemVer 2.0.0 rules (no leading zeros on numeric identifiers)
def is_valid_release(tag: str) -> bool:
    return bool(re.match(r"^\d+\.\d+\.\d+", tag or ""))
