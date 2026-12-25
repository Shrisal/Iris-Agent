from pkg.discounts import apply_discount
from pkg.tax import get_tax_rate
from pkg.models import Record

def compute_total_cents(records: list[Record]) -> int:
    total = 0
    for rec in records:
        discounted = apply_discount(rec.amount_cents, rec.discount_pct)
        tax = round(discounted * get_tax_rate(rec.region))
        total += discounted + tax
    return total
