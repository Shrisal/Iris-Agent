import hashlib, json, sys
from pathlib import Path

def main():
    args = sys.argv[1:]
    if "--batch" not in args or "--sign=sha256" not in args:
        print("PIPE_ERR: Usage: python batch_pipeline.py --batch <file.json> --sign=sha256", file=sys.stderr)
        sys.exit(2)
    bfile = args[args.index("--batch") + 1]
    rows = json.loads(Path(bfile).read_text(encoding="utf-8"))
    total = sum(int(r["amount"]) for r in rows)
    payload = f"{bfile}:{len(rows)}:{total}"
    sig = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]
    out = {"batch": bfile, "count": len(rows), "total": total, "sig": sig}
    Path(bfile.replace(".json", ".report.json")).write_text(json.dumps(out), encoding="utf-8")
    print(f"BATCH_OK file={bfile} count={len(rows)} total={total} sig={sig}")

if __name__ == "__main__":
    main()
