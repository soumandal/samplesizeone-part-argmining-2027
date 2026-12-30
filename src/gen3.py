"""Shift suites v3 (organizer Q3: attack words / relation types / prompt configs / graph shapes shift in Tests 2-3). EVAL ONLY (data/synth3, data/eval/manifest3).
Differences from gen2: attack statements use NEW relation phrasings (none is "X is <rule word>" and none is in gen2.PARAPHRASE), multi-target
single statements, support/negated non-attack statements that mention witnesses, five NON-PART prompt layouts (and a re-worded PART shell),
dense layered DAGs and very large puzzles. Labels: independent grounded fixed point from the graph (same as gen2).
Policy (as in negtrap): a statement that supports or negates an attack ("X is honest", "X is not lying") is NOT an attack.
Usage: python -I src/gen3.py <outdir> [n_per_suite] [seed] [--manifest data/eval/manifest3.jsonl]"""
import json, random, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from render import render, BIN_Q, MUL_Q
from gen import RULES, CLAIMS, NAMES, NEW_CLAIMS, new_names, make_tree
from gen2 import grounded_in

NOVEL = ['{b} lied under oath', '{b} gave false testimony', '{b} is not credible', '{b} deliberately misled the court', '{b} has a history of perjury',
         'I do not believe a word {b} says', "{b}'s story does not add up", 'nothing {b} says can be trusted', '{b} was caught lying',
         '{b} invented their account', 'the court should disregard {b}']
MULTI2 = ['neither {b} nor {c} is telling the truth', '{b} and {c} both gave false testimony', 'both {b} and {c} lied under oath', 'I do not believe {b} or {c}']
MULTI3 = ['{b}, {c} and {d} all lied under oath', 'none of {b}, {c} or {d} is credible', '{b}, {c} and {d} all gave false testimony']
SUPPORT = ['{b} is telling the truth', '{b} is honest', 'I trust {b} completely', '{b} is not lying', '{b} was standing next to me at the time',
           'I spoke with {b} earlier today', 'there is no reason to doubt {b}']
RULES_V3 = [r for r in RULES if r in ('lying', 'a liar', 'dishonest', 'untruthful', 'a perjurer', 'a fabricator')] or ['lying']

def cap(s): return s[0].upper() + s[1:]

# ---- layouts: (rule, lines[(w, text)], claim) -> (binary_prompt, multi_prompt) ----
def lay_shell(rule, lines, claim):   # PART-like shell, re-worded header and questions
    body = '\n'.join(f'Witness {w} says that {t}' for w, t in lines)
    hdr = f'Here is a logic puzzle. A witness counts as reliable unless a reliable witness testifies that they are {rule}. The testimony:\n\n'
    return (hdr + body + f'\n\nQuestion: is it safe to say that {claim}? Finish with "Answer: yes or no".',
            hdr + body + '\n\nQuestion: which witnesses are reliable? Finish with "Answer: [list of names]".')
def lay_dialogue(rule, lines, claim):
    body = '\n'.join(f'{w}: "{cap(t)}."' for w, t in lines)
    hdr = f'Transcript of a hearing. By the usual convention a speaker is trusted unless a trusted speaker says they are {rule}.\n\n'
    return (hdr + body + f'\n\nQ: Should the court accept that {claim}? Reply "Answer: yes" or "Answer: no".',
            hdr + body + '\n\nQ: Which speakers should the court trust? Reply "Answer: [names]".')
def lay_bullets(rule, lines, claim):
    body = '\n'.join(f'- {w} -> {cap(t)}.' for w, t in lines)
    hdr = f'Rules: everybody is believed by default; they stop being believed if someone who is believed says they are {rule}.\nStatements:\n'
    return (hdr + body + f'\nTo decide: is it true that {claim}? End with "Answer: yes/no".',
            hdr + body + '\nTo decide: list everybody who is believed. End with "Answer: [names]".')
def lay_prose(rule, lines, claim):
    body = ' '.join(f'{w} said that {t}.' for w, t in lines)
    hdr = f'A detective collects testimony. She trusts a person unless someone she trusts says that person is {rule}. '
    return (hdr + body + f' Does she accept that {claim}? End with "Answer: yes or no".',
            hdr + body + ' Whom does she trust? End with "Answer: [list of names]".')
def lay_numbered(rule, lines, claim):
    body = '\n'.join(f'{i}. {w} says {t}.' for i, (w, t) in enumerate(lines, 1))
    hdr = f'Credibility check. Default: credible. Exception: someone credible says the person is {rule}.\n\n'
    return (hdr + body + f'\n\nClaim under review: {claim}. Is the claim credible? End with "Answer: yes or no".',
            hdr + body + '\n\nWhich people are credible? End with "Answer: [list of names]".')
def lay_part(rule, lines, claim):
    return render(rule, lines, BIN_Q.format(claim=claim)), render(rule, lines, MUL_Q)
LAYOUTS = dict(part=lay_part, shell=lay_shell, dialogue=lay_dialogue, bullets=lay_bullets, prose=lay_prose, numbered=lay_numbered)

def build_graph(rng, spec):
    n = rng.randint(*spec['size']); names = rng.sample(NAMES, n + 6) if n + 6 <= len(NAMES) else new_names(rng, n + 6)
    wit, edges = names[:n], []
    if spec['graph'] == 'tree':
        par = make_tree(rng, n - 1, rng.choice(spec['shapes'])); edges = [(wit[i], wit[par[i]]) for i in range(1, n)]
    elif spec['graph'] == 'layered':   # dense: layers, every node attacks 1-3 nodes of the next layer down
        layers, i = [], 0
        while i < n:
            w = rng.randint(2, max(3, n // 4)); layers.append(wit[i:i + w]); i += w
        for L in range(1, len(layers)):
            for a in layers[L]:
                for t in rng.sample(layers[L - 1], min(len(layers[L - 1]), rng.randint(1, 3))): edges.append((a, t))
    else:  # dag
        for i in range(1, n):
            for j in rng.sample(range(i), min(rng.choices([0, 1, 2, 3], [.12, .55, .25, .08])[0], i)): edges.append((wit[i], wit[j]))
    phantoms = []
    for p in names[n:n + rng.randint(1, 3)]: phantoms.append(p); edges.append((rng.choice(wit), p))
    return wit, phantoms, edges

INFO = []   # side channel for analysis: (attacker, targets, template) of the statements of the item being built
def attack_lines(rng, spec, edges):
    """edges -> [(speaker, text)]; with spec['multi_stmt'] an attacker's 2-3 targets may share one statement."""
    by = {}
    for a, b in edges: by.setdefault(a, []).append(b)
    out = []
    for a, ts in by.items():
        ts = list(ts)
        while ts:
            k = min(len(ts), 3) if spec.get('multi_stmt') and len(ts) >= 2 and rng.random() < .7 else 1
            grp, ts = ts[:k], ts[k:]
            if k == 1: t = rng.choice(NOVEL); out.append((a, t.format(b=grp[0]))); INFO.append((a, grp, 'N:' + t))
            elif k == 2: t = rng.choice(MULTI2); out.append((a, t.format(b=grp[0], c=grp[1]))); INFO.append((a, grp, 'M2:' + t))
            else: t = rng.choice(MULTI3); out.append((a, t.format(b=grp[0], c=grp[1], d=grp[2]))); INFO.append((a, grp, 'M3:' + t))
    return out

def gen_item(rng, spec, idx):
    wit, phantoms, edges = build_graph(rng, spec); INFO.clear()
    claim = rng.choice(CLAIMS); asserters = rng.sample(wit, min(rng.randint(*spec.get('asserters', (1, 2))), len(wit)))
    lines = attack_lines(rng, spec, edges) + [(a, claim) for a in asserters]
    if spec.get('support'):   # non-attacks that mention witnesses (positive or negated), spoken by existing witnesses
        for _ in range(rng.randint(2, max(3, len(wit) // 4))): lines.append((rng.choice(wit), rng.choice(SUPPORT).format(b=rng.choice(wit))))
    if spec.get('distract'):
        pool = [c for c in CLAIMS + NEW_CLAIMS if c != claim]
        for w in rng.sample(wit, min(len(wit), rng.randint(1, max(1, len(wit) // 3)))): lines.append((w, rng.choice(pool)))
    rule = rng.choice(RULES_V3); rng.shuffle(lines)
    speakers = {w for w, _ in lines}
    att = {}
    for a, b in edges: att.setdefault(b, set()).add(a)
    inn = grounded_in(set(wit) | set(phantoms), att)
    lb, lm = list(lines), list(lines); rng.shuffle(lb); rng.shuffle(lm)
    lay = LAYOUTS[spec.get('layout', 'part')]
    return {'id': f"{spec['name']}-{idx:04d}", 'binary_prompt': lay(rule, lb, claim)[0], 'multi_label_prompt': lay(rule, lm, claim)[1],
            'binary': 'yes' if any(a in inn for a in asserters) else 'no', 'multi_label': sorted(w for w in speakers if w in inn),
            'meta': {'n_witnesses': len(speakers), 'asserters': len(asserters), 'phantoms': len(phantoms), 'layout': spec.get('layout', 'part'),
                     'atk': [[a, g, t] for a, g, t in INFO], 'phantoms_list': phantoms, 'graph': spec['graph'], 'multi_stmt': bool(spec.get('multi_stmt')), 'support': bool(spec.get('support')), 'rule': rule}}

YES = 0.375
B = dict(size=(6, 80), graph='tree', shapes=['random', 'chain', 'wide'])
SUITES = [
    dict(name='rel_novel', **B),
    dict(name='rel_multi', multi_stmt=True, size=(8, 80), graph='dag'),
    dict(name='rel_support', support=True, **B),
    dict(name='lay_shell', layout='shell', **B), dict(name='lay_dialogue', layout='dialogue', **B), dict(name='lay_bullets', layout='bullets', **B),
    dict(name='lay_prose', layout='prose', **B), dict(name='lay_numbered', layout='numbered', **B),
    dict(name='shape_layered', size=(12, 100), graph='layered'),
    dict(name='shape_big', size=(120, 250), graph='tree', shapes=['random', 'chain', 'wide'], n=40),
    dict(name='combo3', layout='dialogue', multi_stmt=True, support=True, distract=True, size=(10, 100), graph='dag', asserters=(1, 3)),
]

if __name__ == '__main__':
    args = [x for x in sys.argv[1:] if not x.startswith('--')]; man = sys.argv[sys.argv.index('--manifest') + 1] if '--manifest' in sys.argv else None
    if man: args.remove(man)
    out, n, seed = args[0], int(args[1]) if len(args) > 1 else 100, int(args[2]) if len(args) > 2 else 0
    os.makedirs(out, exist_ok=True); allrows = []
    for s in SUITES:
        rng = random.Random(f'{seed}-{s["name"]}'); m = s.get('n', n); k = round(YES * m)
        want = ['yes'] * k + ['no'] * (m - k); rng.shuffle(want); rows = []
        for i in range(1, m + 1):
            for _ in range(2000):
                item = gen_item(rng, s, i)
                if item['binary'] == want[i - 1]: break
            else: raise SystemExit(f'cannot hit label quota for {s["name"]}')
            rows.append(item)
        with open(f'{out}/{s["name"]}.jsonl', 'w') as f:
            for r in rows: f.write(json.dumps(r) + '\n')
        allrows += [dict(id=r['id'], binary_prompt=r['binary_prompt'], multi_label_prompt=r['multi_label_prompt'], binary=r['binary'],
                         multi_label=r['multi_label'], source='synth3_' + s['name'], n_witnesses=r['meta']['n_witnesses'], note=json.dumps(r['meta'])) for r in rows]
        print(s['name'], m)
    if man:
        with open(man, 'w') as f:
            for r in allrows: f.write(json.dumps(r) + '\n')
        print('manifest', man, len(allrows))
