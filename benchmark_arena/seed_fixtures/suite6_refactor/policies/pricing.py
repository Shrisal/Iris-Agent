from core.models import Order
from policies.discount import calc_discount_cents
from policies.tax import calc_tax_cents

def price_order(order: Order) -> int:
    disc = calc_discount_cents(order.subtotal_cents, order.tier)
    after = order.subtotal_cents - disc
    tax = calc_tax_cents(after, order.region, exempt=order.exempt)
    return after + tax
