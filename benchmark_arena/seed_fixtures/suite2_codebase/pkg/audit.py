def build_audit_line(record_id: str, status: str) -> str:
    return f"AUDIT|{record_id}|{status}"
