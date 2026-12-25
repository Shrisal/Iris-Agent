def summarize_regions(records) -> dict:
    counts = {}
    for r in records:
        counts[r.region] = counts.get(r.region, 0) + 1
    return counts
