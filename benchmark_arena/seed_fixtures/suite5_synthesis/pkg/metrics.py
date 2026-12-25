def parse_batch_total(rows: list[dict]) -> int:
    # BUG: off-by-one/wrong default ignores 'delta' key when 'count' absent
    total = 0
    for row in rows:
        total += int(row.get("count", 0))
    return total
