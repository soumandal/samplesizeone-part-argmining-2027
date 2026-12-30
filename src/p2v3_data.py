"""P2v3 training set = P2v2 train (organizer-derived + our synthetic + phrasings) + gen4 docs (support statements, novel phrasings, new layouts, multi-asserter).
Reads only data/p2v2 and data/p2v3_gen (ours). Never eval data (provenance.py). python -I src/p2v3_data.py"""
import json, random, os, shutil, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from provenance import check_paths
fs = ['data/p2v2/train.jsonl', 'data/p2v3_gen/new_train.jsonl']; check_paths(*fs, 'data/p2v2/dev_part.jsonl', 'data/p2v2/dev_phr.jsonl', 'data/p2v3_gen/dev_held.jsonl', 'data/p2v3_gen/dev_seen.jsonl')
rows = [json.loads(l) for f in fs for l in open(f)]; random.Random(0).shuffle(rows); os.makedirs('data/p2v3', exist_ok=True)
with open('data/p2v3/train.jsonl', 'w') as f:
    for r in rows: f.write(json.dumps({k: r[k] for k in ('prompt', 'target', 'kind', 'n')}) + '\n')
for src, dst in (('data/p2v2/dev_part.jsonl', 'dev_part'), ('data/p2v2/dev_phr.jsonl', 'dev_phr'), ('data/p2v3_gen/dev_held.jsonl', 'dev_held'), ('data/p2v3_gen/dev_seen.jsonl', 'dev_seen')): shutil.copy(src, f'data/p2v3/{dst}.jsonl')
from collections import Counter; print(len(rows), Counter(r['kind'] for r in rows))
