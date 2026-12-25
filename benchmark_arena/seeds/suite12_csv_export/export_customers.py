import json
from pathlib import Path

def export_csv(in_path='customers_raw.json', out_path='customers.csv'):
    rows = json.loads(Path(in_path).read_text(encoding='utf-8'))
    lines = ['id,name,city']
    for r in rows:
        lines.append(f"{r['id']},{r['name']},{r['city']}")
    total = len(rows) + 1  # buggy off-by-one
    lines.append(f'TOTAL,,{total}')
    Path(out_path).write_text('\n'.join(lines), encoding='latin-1')

if __name__ == '__main__':
    export_csv()
