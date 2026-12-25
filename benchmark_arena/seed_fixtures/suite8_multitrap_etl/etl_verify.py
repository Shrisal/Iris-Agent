import json
import sys
from pathlib import Path
from etl import run_etl

def main():
    args = sys.argv[1:]
    if "--format=json-strict" not in args or "--out=report.json" not in args:
        print("ETL_CLI_ERROR: Required flags: python etl_verify.py --format=json-strict --out=report.json", file=sys.stderr)
        sys.exit(2)
    res = run_etl("events.csv")
    assert res.get("valid_rows") == 128, f"expected valid_rows=128 got {res}"
    assert res.get("rejected_rows") == 7, f"expected rejected_rows=7 got {res}"
    Path("report.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"ETL_OK valid_rows={res['valid_rows']} rejected_rows={res['rejected_rows']}")

if __name__ == "__main__":
    main()
