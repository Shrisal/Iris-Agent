from pkg.models import Record

def normalize_record(raw: dict) -> Record:
    return Record(
        record_id=str(raw["id"]).strip(),
        region=str(raw["region"]).strip().upper(),
        # BUG: converts dollars float using int() truncation instead of round()!
        amount_cents=int(float(raw["amount"]) * 100),
        currency=str(raw.get("currency", "USD")).upper(),
        discount_pct=float(raw.get("discount_pct", 0.0)),
    )
