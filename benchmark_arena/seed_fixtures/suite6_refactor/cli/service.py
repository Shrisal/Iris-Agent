from ingest.loader import load_orders
from policies.pricing import price_order

def process_batch(rows: list[dict]) -> dict:
    orders = load_orders(rows)
    total = sum(price_order(o) for o in orders)
    return {"count": len(orders), "total_cents": total}
