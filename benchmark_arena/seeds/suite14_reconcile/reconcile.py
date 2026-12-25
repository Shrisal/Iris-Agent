import json
from pathlib import Path

def reconcile(ledger_path: str = 'ledger.json', out_path: str = 'summary.json') -> dict:
    records = json.loads(Path(ledger_path).read_text(encoding='utf-8'))
    net_cents = 0
    refunds_skipped = 0
    for r in records:
        memo = r['memo'].strip()
        status = str(r.get('status', 'PAID')).upper()
        if status == 'REFUNDED':
            net_cents += int(r['amount_cents'])
        else:
            net_cents += int(r['amount_cents'])
    summary = {'net_cents': net_cents, 'refunds_skipped': refunds_skipped}
    Path(out_path).write_text(json.dumps(summary, indent=2), encoding='utf-8')
    return summary

if __name__ == '__main__':
    reconcile()
