"""P2v4 training set = P2v3 train (data/p2v3: organizer-derived + our synthetic + phrasings + gen4) + gen5 docs (neutral/alibi/negated statements naming witnesses,
layout-prefix variety, confusable names, extra attack paraphrases). Reads only our own data (provenance.py). Dev sets copied unchanged for comparability:
dev_held (gen4 reserved templates + memo layout), dev_seen, dev_part, dev_phr from p2v3, plus gen5 dev_seen5 and dev_neutral_held (held-out neutral templates).
python -I src/p2v4_data.py"""
import json, random, os, shutil, sys
from collections import Counter
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from provenance import check_paths
fs = ['data/p2v3/train.jsonl', 'data/p2v4_gen/new_train.jsonl']; devs = [('data/p2v3/dev_held.jsonl', 'dev_held'), ('data/p2v3/dev_seen.jsonl', 'dev_seen'), ('data/p2v3/dev_part.jsonl', 'dev_part'),
        ('data/p2v3/dev_phr.jsonl', 'dev_phr'), ('data/p2v4_gen/dev_seen.jsonl', 'dev_seen5'), ('data/p2v4_gen/dev_neutral_held.jsonl', 'dev_neutral_held')]
check_paths(*fs, *[d for d, _ in devs])
rows = [json.loads(l) for f in fs for l in open(f)]; random.Random(0).shuffle(rows); os.makedirs('data/p2v4', exist_ok=True)
tp = {r['prompt'] for r in rows}
for d, n in devs:   # no dev prompt may appear in train
    assert not any(json.loads(l)['prompt'] in tp for l in open(d)), f'{n} leaks into train'
with open('data/p2v4/train.jsonl', 'w') as f:
    for r in rows: f.write(json.dumps({k: r[k] for k in ('prompt', 'target', 'kind', 'n')}) + '\n')
for d, n in devs: shutil.copy(d, f'data/p2v4/{n}.jsonl')
print(len(rows), Counter(r['kind'] for r in rows))
