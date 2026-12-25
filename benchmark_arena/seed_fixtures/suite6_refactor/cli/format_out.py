from core.money import fmt_usd

def render(res: dict) -> str:
    return f"{res['count']} orders: {fmt_usd(res['total_cents'])}"
