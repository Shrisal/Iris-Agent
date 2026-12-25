from ingest.parser import parse_order

def load_orders(rows: list[dict]):
    return [parse_order(r) for r in rows]
