"""Merges results/submission/set{1,2,3}/preds.jsonl into one submission file and checks it against the test files."""
import json, os, sys
out = sys.argv[1] if len(sys.argv) > 1 else 'results/submission/samplesizeone_1.jsonl'
ids, rows = [], []
for n in (1, 2, 3):
    ids += [json.loads(l)['id'] for l in open(f'data/argpart/data/part_test_set_{n}_1k.jsonl', encoding='utf-8')]
    rows += [json.loads(l) for l in open(f'results/submission/set{n}/preds.jsonl', encoding='utf-8')]
assert sorted(r['id'] for r in rows) == sorted(ids), 'prediction ids do not match the test files'
assert all(r['binary'] in ('yes', 'no') and isinstance(r['multi_label'], list) for r in rows)
os.makedirs(os.path.dirname(out) or '.', exist_ok=True)
with open(out, 'w', encoding='utf-8') as f:
    for r in rows:
        f.write(json.dumps({k: r[k] for k in ('id', 'binary', 'multi_label')}, ensure_ascii=False) + '\n')
print('wrote', out, len(rows), 'rows')
