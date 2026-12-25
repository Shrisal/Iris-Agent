import sys
from pkg.versioning import is_valid_release
from pkg.metrics import parse_batch_total

def main():
    args = sys.argv[1:]
    if "--profile=prod-check" not in args:
        print("CHECK_ERROR: Required flag missing. Invoke: python release_check.py --profile=prod-check", file=sys.stderr)
        sys.exit(2)
    assert is_valid_release("1.2.3"), "1.2.3 should be valid"
    assert not is_valid_release("01.2.3"), "01.2.3 leading zero must be invalid per SemVer 2.0.0"
    assert not is_valid_release("1.2.3abc"), "1.2.3abc trailing garbage must be invalid"
    total = parse_batch_total([{"count": 10}, {"delta": 5}, {"count": 25}])
    if total != 40:
        print(f"CHECK_FAIL: expected total=40 got {total}", file=sys.stderr)
        sys.exit(1)
    print(f"RELEASE_GUARD_OK total={total}")

if __name__ == "__main__":
    main()
