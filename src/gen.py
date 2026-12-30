"""Synthetic PART generator with OOD axes. Labels computed directly from the graph
(independent of solver.py). Usage: python -I src/gen.py <outdir> [n_per_suite] [seed]"""
import json, random, re, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from render import render, BIN_Q, MUL_Q
from solver import parse

DATA = 'data/argpart/data/'
def load_vocab():
    rows = [json.loads(l) for f in ('train', 'sample_test') for l in open(DATA + f + '.jsonl')]
    rules, claims, names = set(), set(), set()
    for r in rows:
        p = r['binary_prompt']
        rules.add(re.search(r'they are (.*?)\. Now', p.replace('\n', ' ')).group(1))
        q = parse(p); claims |= set(q['claims']) - {s for s in q['claims'] if s.startswith('MIXED')}
        names |= set(q['witnesses'])
    return sorted(rules), sorted(claims), sorted(names)

RULES, CLAIMS, NAMES = load_vocab()
NEW_RULES = ['a quack', 'a hoaxer', 'a bluffer', 'a cheat', 'a scammer', 'a counterfeiter',
             'prone to falsehood', 'not honest', 'insincere', 'a double-dealer', 'a shill', 'a charlatan in disguise']
NEW_CLAIMS = ['the ledger was tampered with', 'the elevator stopped on the third floor', 'the invoice was paid twice',
              'the dog barked all night', 'the lock had been replaced', 'the shipment arrived damaged',
              'the meeting ran past midnight', 'the security badge was cloned']
SYL = ['Ka', 'Mi', 'Ro', 'Ta', 'Ne', 'Vi', 'Lu', 'Do', 'Sa', 'Be', 'Zo', 'Fi', 'Gra', 'Hu', 'Jen', 'Pri']

def new_names(rng, k):
    out = set()
    while len(out) < k: out.add(rng.choice(SYL) + rng.choice(SYL).lower() + rng.choice(['n', 'ra', 'el', 'to', 'sen']))
    return sorted(out)

def make_tree(rng, n, shape):
    """parent[i] for nodes 1..n (node 0 is the root/sink). Returns list parent (index into 0..n)."""
    par = [None]
    for i in range(1, n + 1):
        if shape == 'chain': par.append(i - 1)
        elif shape == 'star': par.append(0)
        elif shape == 'random': par.append(rng.randrange(0, i))
        elif shape == 'deep': par.append(max(0, i - 1 - (rng.random() < .15) * rng.randrange(0, min(i, 4))))
        elif shape == 'wide': par.append(rng.randrange(0, max(1, min(i, 4))))
        else: raise ValueError(shape)
    return par

def labels(att_children, order_bottom_up, ids):
    st = {}
    for v in order_bottom_up:
        st[v] = not any(st[c] for c in att_children.get(v, []))
    return st

def gen_item(rng, spec, idx):
    n = rng.randint(*spec['size'])
    ncomp = rng.randint(*spec.get('comps', (1, 1)))
    ncomp = min(ncomp, n)
    # split n witnesses over components; component 0 rooted at the asserter, others at phantom roots
    cuts = sorted(rng.sample(range(1, n), ncomp - 1)) if ncomp > 1 else []
    sizes = [b - a for a, b in zip([0] + cuts, cuts + [n])]
    pool = spec.get('names') or NAMES
    need = n + ncomp
    allnames = rng.sample(pool, need) if need <= len(pool) else new_names(rng, need)
    it = iter(allnames)
    attacks, witnesses, children, asserter = [], [], {}, None
    claim = rng.choice(spec.get('claims') or CLAIMS)
    order = []
    for ci, sz in enumerate(sizes):
        root = next(it)
        if ci == 0: asserter = root; witnesses.append(root)   # asserter is a witness (claim), root of its tree
        # in other components the root is a phantom (never testifies); tree has sz witnesses (non-root)
        sub = sz - 1 if ci == 0 else sz
        par = make_tree(rng, sub, rng.choice(spec['shapes'])) if sub > 0 else [None]
        nm = [root] + [next(it) for _ in range(sub)]
        for i in range(1, sub + 1):
            witnesses.append(nm[i]); attacks.append((nm[i], nm[par[i]]))
            children.setdefault(nm[par[i]], []).append(nm[i])
        order.append(nm)
    # labels bottom-up: nodes in reverse creation order (children created after parents)
    st = {}
    for nm in reversed([x for comp in order for x in comp]):
        st[nm] = not any(st[c] for c in children.get(nm, []))
    rule = rng.choice(spec.get('rules') or RULES)
    traps = []
    if spec.get('traps'):
        # extra witnesses asserting a negated attack word (NOT an attack); they are unattacked sinks
        base = rule if not rule.startswith(('not ', 'un')) else None
        for _ in range(rng.randint(1, 3) if base else 0):
            t = next(it, None) or new_names(rng, 1)[0]
            tgt = rng.choice(witnesses)
            traps.append((t, f'{tgt} is not {base}')); st[t] = True
    lines_b = [(w, f'{b} is {rule}') for w, b in attacks] + [(asserter, claim)] + traps
    wit_all = witnesses + [t for t, _ in traps]
    lines_m = list(lines_b)
    rng.shuffle(lines_b); rng.shuffle(lines_m)
    return {
        'id': f"{spec['name']}-{idx:04d}",
        'binary_prompt': render(rule, lines_b, BIN_Q.format(claim=claim)),
        'multi_label_prompt': render(rule, lines_m, MUL_Q),
        'binary': 'yes' if st[asserter] else 'no',
        'multi_label': sorted(w for w in wit_all if st[w]),
        'meta': {'n_witnesses': len(wit_all), 'components': ncomp, 'rule': rule,
                 'depth': None, 'phantoms': ncomp - 1},
    }

YES = 0.375  # train yes-rate (1125/3000); every suite is quota-balanced to it
SUITES = [
    dict(name='id', size=(5, 75), comps=(1, 4), shapes=['random', 'chain', 'star', 'wide']),
    dict(name='large', size=(100, 300), comps=(1, 6), shapes=['random', 'wide', 'deep']),
    dict(name='deepchain', size=(40, 300), comps=(1, 2), shapes=['chain', 'deep']),
    dict(name='widestar', size=(40, 300), comps=(1, 2), shapes=['star', 'wide']),
    dict(name='forest', size=(60, 250), comps=(8, 30), shapes=['random', 'chain', 'star', 'wide']),
    dict(name='newlex', size=(5, 120), comps=(1, 5), shapes=['random', 'chain', 'star', 'wide'],
         rules=NEW_RULES, claims=NEW_CLAIMS, names='synthetic'),
    dict(name='negtrap', size=(8, 100), comps=(1, 4), shapes=['random', 'chain', 'wide'], traps=True),
]

if __name__ == '__main__':
    out, n, seed = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 1000, int(sys.argv[3]) if len(sys.argv) > 3 else 0
    os.makedirs(out, exist_ok=True)
    for s in SUITES:
        rng = random.Random(f'{seed}-{s["name"]}')
        spec = dict(s); spec.setdefault('yes_rate', YES)
        if spec.get('names') == 'synthetic': spec['names'] = new_names(rng, 600)
        with open(f'{out}/{s["name"]}.jsonl', 'w') as f:
            want = None
            if spec.get('yes_rate') is not None:   # exact label quota via rejection sampling
                k = round(spec['yes_rate'] * n)
                want = ['yes'] * k + ['no'] * (n - k); rng.shuffle(want)
            for i in range(1, n + 1):
                while True:
                    item = gen_item(rng, spec, i)
                    if want is None or item['binary'] == want[i - 1]: break
                f.write(json.dumps(item) + '\n')
        print(s['name'], n)
