import csv
from pathlib import Path

def run_etl(csv_path: str = "events.csv") -> dict:
    # BUG 1: does not use utf-8-sig (BOM corrupts 'id' header!)
    # BUG 2: does not skip/count malformed rows (crashes on non-int or negative 'amt')
    valid_rows = 0
    rejected_rows = 0
    total = 0
    with Path(csv_path).open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rid = row["id"]
            amt = int(row["amt"])
            valid_rows += 1
            total += amt
    # BUG 3: schema key mismatch (returns 'valid'/'rejected' instead of 'valid_rows'/'rejected_rows')
    return {"valid": valid_rows, "rejected": rejected_rows, "total": total}
