"""Shift suites from organizer answers (Dec 4): multiple asserters, irrelevant testimonies, multi-target attackers,
paraphrased attack words, ordered (non-shuffled) testimony. Labels from graph via an independent grounded fixed point.
Usage: python -I src/gen2.py <outdir> [n_per_suite] [seed]   (suites are quota-balanced to the train yes-rate)"""
import json, random, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from render import render, BIN_Q, MUL_Q
from gen import RULES, CLAIMS, NAMES, NEW_CLAIMS, new_names, make_tree

# attack wordings that differ from the rule sentence (only used with lying-family rules so they stay attacks)
LIE_RULES = [r for r in RULES if r in ('lying', 'a liar', 'dishonest', 'untruthful', 'a perjurer', 'a fabricator')] or ['lying']
PARAPHRASE = ['{b} is not telling the truth', '{b} is being dishonest', '{b} made that up', "{b}'s account is false",
              '{b} is fabricating things', '{b} is a fibber', '{b} cannot be trusted to tell the truth', '{b} is deceiving everyone']

def grounded_in(nodes, att):
    """least fixed point: in = all attackers out; out = some attacker in. att[v] = set of attackers of v."""
    inn, out = set(), set()
    while True:
        new_in = {v for v in nodes if v not in inn and v not in out and att.get(v, set()) <= out}
        new_out = {v for v in nodes if v not in inn and v not in out and att.get(v, set()) & inn}
        if not new_in and not new_out: return inn
        inn |= new_in; out |= new_out

def build_graph(rng, spec):
    n = rng.randint(*spec['size'])
    names = rng.sample(NAMES, n + 6) if n + 6 <= len(NAMES) else new_names(rng, n + 6)
    edges, wit = [], names[:n]
    if spec['graph'] == 'tree':
        par = make_tree(rng, n - 1, rng.choice(spec['shapes']))
        edges = [(wit[i], wit[par[i]]) for i in range(1, n)]
    else:  # dag with multi-target attackers: node i attacks 0-3 lower-indexed nodes
        for i in range(1, n):
            k = rng.choices([0, 1, 2, 3], [.12, .55, .25, .08])[0]
            for j in rng.sample(range(i), min(k, i)): edges.append((wit[i], wit[j]))
    phantoms = []
    if spec.get('phantoms'):   # some attacks aimed at named people who never testify
        for p in names[n:n + rng.randint(1, 3)]:
            phantoms.append(p); edges.append((rng.choice(wit), p))
    return wit, phantoms, edges

def gen_item(rng, spec, idx):
    wit, phantoms, edges = build_graph(rng, spec)
    claim = rng.choice(CLAIMS)
    k = rng.randint(*spec.get('asserters', (1, 1)))
    asserters = rng.sample(wit, min(k, len(wit)))
    extra = []   # irrelevant testimonies
    if spec.get('distract'):
        pool = [c for c in CLAIMS + NEW_CLAIMS if c != claim]
        used = set(wit) | set(phantoms); more = [x for x in new_names(rng, 12) if x not in used][:rng.randint(1, 4)]
        for w in more: extra.append((w, rng.choice(pool))); wit = wit + [w]
        for w in rng.sample(wit, min(len(wit), rng.randint(1, max(1, len(wit) // 3)))): extra.append((w, rng.choice(pool)))
    rule = rng.choice(LIE_RULES if spec.get('paraphrase') else RULES)
    def att_text(b): return rng.choice(PARAPHRASE).format(b=b) if spec.get('paraphrase') else f'{b} is {rule}'
    lines = [(a, att_text(b)) for a, b in edges] + [(a, claim) for a in asserters] + extra
    speakers = {w for w, _ in lines}
    att = {}
    for a, b in edges: att.setdefault(b, set()).add(a)
    inn = grounded_in(set(wit) | set(phantoms), att)
    if not spec.get('shuffle', True):   # ordered: attacked-first (targets before attackers) by witness list order
        order = {w: i for i, w in enumerate(wit)}; lines.sort(key=lambda t: order[t[0]])
        lines_b = lines_m = lines
    else:
        lines_b, lines_m = list(lines), list(lines); rng.shuffle(lines_b); rng.shuffle(lines_m)
    return {
        'id': f"{spec['name']}-{idx:04d}",
        'binary_prompt': render(rule, lines_b, BIN_Q.format(claim=claim)),
        'multi_label_prompt': render(rule, lines_m, MUL_Q),
        'binary': 'yes' if any(a in inn for a in asserters) else 'no',
        'multi_label': sorted(w for w in speakers if w in inn),   # only people who testify (organizer Q5)
        'meta': {'n_witnesses': len(speakers), 'asserters': len(asserters), 'phantoms': len(phantoms),
                 'multi_target': len({a for a, _ in edges}) < len(edges), 'rule': rule},
    }

YES = 0.375
SUITES = [
    dict(name='multiasserter', size=(6, 80), graph='tree', shapes=['random', 'chain', 'wide'], asserters=(2, 4), phantoms=True),
    dict(name='distract', size=(6, 80), graph='tree', shapes=['random', 'chain', 'wide'], distract=True, phantoms=True),
    dict(name='multitarget', size=(6, 80), graph='dag', phantoms=True),
    dict(name='paraphrase', size=(6, 80), graph='tree', shapes=['random', 'chain', 'wide'], paraphrase=True, phantoms=True),
    dict(name='ordered', size=(6, 80), graph='tree', shapes=['random', 'chain', 'wide'], shuffle=False),
    dict(name='combo', size=(10, 120), graph='dag', asserters=(1, 3), distract=True, paraphrase=True, phantoms=True),
]

if __name__ == '__main__':
    out, n, seed = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 100, int(sys.argv[3]) if len(sys.argv) > 3 else 0
    os.makedirs(out, exist_ok=True)
    for s in SUITES:
        rng = random.Random(f'{seed}-{s["name"]}'); k = round(YES * n)
        want = ['yes'] * k + ['no'] * (n - k); rng.shuffle(want)
        with open(f'{out}/{s["name"]}.jsonl', 'w') as f:
            for i in range(1, n + 1):
                for _ in range(2000):
                    item = gen_item(rng, s, i)
                    if item['binary'] == want[i - 1]: break
                else: raise SystemExit(f'cannot hit label quota for {s["name"]}')
                f.write(json.dumps(item) + '\n')
        print(s['name'], n)
