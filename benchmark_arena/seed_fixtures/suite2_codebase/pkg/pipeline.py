from pkg.ingest import ingest_batch
from pkg.aggregator import compute_total_cents
from pkg.formatters import format_cents

def run_pipeline(raw_records: list[dict]) -> dict:
    records = ingest_batch(raw_records)
    total_cents = compute_total_cents(records)
    return {"count": len(records), "total_cents": total_cents, "formatted": format_cents(total_cents)}
