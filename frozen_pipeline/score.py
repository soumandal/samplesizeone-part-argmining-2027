"""Score predictions against a labeled file (EVALUATION ONLY - the pipeline never reads labels).
    python score.py preds.jsonl labeled.jsonl
Binary accuracy, multi-label exact match of the answer set, and both-correct; lists the first failing ids."""
import json, sys
labels = {json.loads(l)['id']: json.loads(l) for l in open(sys.argv[2])}
preds = {json.loads(l)['id']: json.loads(l) for l in open(sys.argv[1])}
missing = [i for i in labels if i not in preds]
binary_ok = multi_ok = 0
failing = []
for i, gold in labels.items():
    p = preds.get(i)
    if not p:
        continue
    b = p['binary'] == gold['binary']
    m = sorted(p['multi_label']) == sorted(gold['multi_label'])
    binary_ok += b; multi_ok += m
    if not (b and m):
        failing.append((i, b, m))
n = len(labels) - len(missing)
print(f'n={n} missing={len(missing)} binary_acc={binary_ok / n:.4f} ({n - binary_ok} wrong) multi_EM={multi_ok / n:.4f} ({n - multi_ok} wrong) both_ok={(n - len(failing)) / n:.4f}')
print('first failing ids:', failing[:10])
