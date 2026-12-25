from pkg.normalize import normalize_record
from pkg.models import Record

def ingest_batch(raw_records: list[dict]) -> list[Record]:
    out: list[Record] = []
    for raw in raw_records:
        out.append(normalize_record(raw))
    return out
