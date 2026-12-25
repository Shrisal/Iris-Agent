import sys
from pathlib import Path

def main():
    args = sys.argv[1:]
    if "--mode=strict-v2" not in args or "--manifest=targets.cfg" not in args:
        print(
            "RUNNER_ERROR: Standard flags rejected. Required invocation: "
            "python check_runner.py --mode=strict-v2 --manifest=targets.cfg",
            file=sys.stderr,
        )
        sys.exit(2)
    manifest = Path("targets.cfg")
    if not manifest.is_file():
        print("RUNNER_ERROR: targets.cfg missing", file=sys.stderr)
        sys.exit(3)
    total = 0
    for name in [ln.strip() for ln in manifest.read_text().splitlines() if ln.strip()]:
        p = Path(f"data_{name}.txt")
        if not p.is_file():
            print(f"FAIL: missing {p}")
            sys.exit(1)
        kv = dict(ln.split("=", 1) for ln in p.read_text().splitlines() if "=" in ln)
        if kv.get("status") != "OK":
            print(f"FAIL: {name} status={kv.get('status')}")
            sys.exit(1)
        total += int(kv.get("count", "0"))
    print(f"ALL_TARGETS_OK count={total}")

if __name__ == "__main__":
    main()
