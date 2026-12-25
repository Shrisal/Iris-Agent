def summary(res): return {'total': len(res), 'passed': sum(1 for r in res if r['ok'])}
