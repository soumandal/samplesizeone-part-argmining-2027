"""Build P2 (document parser) training data. P2 reads a whole puzzle prompt and emits the attack graph:
  one line per testimony, in order:   Name>Target   (says Target is <rule>)   |   Name=CLAIM   (anything else)
  final line:                          ASSERTERS: a, b   (witnesses whose statement is exactly the queried claim; '-' if none / multi-label prompt)
Sources: train.jsonl (5% of puzzles held out as dev, same split as P1) + fresh synthetic puzzles from gen.gen_item
with train/AUG rules only (NEW_RULES, NEW_CLAIMS, synthetic names are never used -> 'newlex' stays held out;
data/synth is never read). Targets are the P0 parse of each prompt (exact on train 3000/3000).
Usage: python -I src/p2_data.py <outdir> [n_synth_puzzles] [seed]"""
import json, random, re, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gen
from gen import gen_item, RULES, CLAIMS, NAMES
from p1_data import AUG_RULES

INSTR = ('Extract the attack graph from the puzzle below. For each witness line output "Name>Target" if the witness says '
         'that Target is the rule phrase from the puzzle header, otherwise "Name=CLAIM". '
         'Then output "ASSERTERS: ..." listing the witnesses whose statement is exactly the claim asked about in the final '
         'question ("-" if the question asks which witnesses can be believed).\n\n')

def doc_prompt(p): return INSTR + p

def target_of(p):
    flat = p.replace('\n', ' '); rule = re.search(r'they are (.*?)\. Now', flat).group(1)
    body = p.split('following facts:\n\n')[1].split('\n\nFinal question')[0].split('\n')
    q = re.sub(r'\s+', ' ', p.split('Final question:')[1].split('End your')[0]).strip()
    qm = re.match(r'can we believe that (.*)\?$', q); query = qm.group(1) if qm else None
    out, askers = [], []
    for l in body:
        m = re.match(r'Witness (\S+) says that (.*)$', l.strip()); w = m.group(1); s = re.sub(r'\s+', ' ', m.group(2)).strip()
        a = re.match(r'([A-Z][\w\'-]*) is (.+)$', s)
        if a and a.group(2) == rule: out.append(f'{w}>{a.group(1)}')
        else:
            out.append(f'{w}=CLAIM')
            if s == query: askers.append(w)
    out.append('ASSERTERS: ' + (', '.join(askers) if askers else '-'))
    return '\n'.join(out)

def main(out, n_synth=2500, seed=0):
    rng = random.Random(seed); os.makedirs(out, exist_ok=True)
    rows = [json.loads(l) for l in open('data/argpart/data/train.jsonl')]
    ids = sorted(r['id'] for r in rows); random.Random(0).shuffle(ids); dev_ids = set(ids[:150])   # same split as P1
    train, dev = [], []
    def add(dst, p, kind):
        dst.append(dict(prompt=doc_prompt(p), target=target_of(p), kind=kind, n=len(re.findall(r'^Witness ', p, re.M))))
    for r in rows:
        for k in ('binary_prompt', 'multi_label_prompt'):
            add(dev if r['id'] in dev_ids else train, r[k], 'train')
    gen.RULES[:] = sorted(set(RULES) | set(AUG_RULES))      # training-only lexicon (no NEW_RULES)
    specs = [dict(name='s_small', size=(5, 80), comps=(1, 4), shapes=['random', 'chain', 'star', 'wide'], traps=False),
             dict(name='s_trap', size=(5, 80), comps=(1, 4), shapes=['random', 'chain', 'wide'], traps=True),
             dict(name='s_mid', size=(60, 150), comps=(1, 6), shapes=['random', 'wide', 'deep', 'chain', 'star'], traps=False),
             dict(name='s_big', size=(150, 220), comps=(1, 8), shapes=['random', 'wide', 'deep'], traps=False)]
    weights = [0.35, 0.2, 0.3, 0.15]
    for i in range(n_synth):
        spec = rng.choices(specs, weights)[0]; it = gen_item(rng, spec, i)
        for k in ('binary_prompt', 'multi_label_prompt'): add(train, it[k], spec['name'])
    rng.shuffle(train)
    for name, d in (('train', train), ('dev', dev)):
        with open(f'{out}/{name}.jsonl', 'w') as f:
            for e in d: f.write(json.dumps(e) + '\n')
    from collections import Counter
    print('train', len(train), Counter(e['kind'] for e in train), 'dev', len(dev),
          'mean witnesses', sum(e['n'] for e in train) / len(train), 'max', max(e['n'] for e in train))

if __name__ == '__main__':
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 2500, int(sys.argv[3]) if len(sys.argv) > 3 else 0)
