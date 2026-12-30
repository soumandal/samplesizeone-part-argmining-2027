"""Fresh-wording EVAL pack (manifest4) for P2v3 and later. Same machinery as gen3 but every attack / multi-target / support template and two layouts are NEW:
asserted disjoint from gen3 (eval pack 1) and gen4 (P2v3 training). EVAL ONLY - never train on data/synth4 or data/eval/manifest4.jsonl (provenance.py blocks both).
Same policy as gen3: support / negated statements are NOT attacks. python -I src/gen_eval4.py <outdir> [n_per_suite] [seed] [--manifest path]"""
import json, random, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gen3, gen4

ATTACK = ['{b} is a notorious fabricator', 'I have caught {b} in several lies', 'nothing that {b} reported actually happened', 'do not put any faith in {b}',
          '{b} concocted this story', "{b}'s version of events is bogus", '{b} deceived the whole room', 'whoever believes {b} is being fooled',
          '{b} deliberately gave a misleading account', 'the claims of {b} are baseless', '{b} swore to something untrue', 'I distrust {b} entirely']
MULTI2 = ['I put no stock in {b} or {c}', '{b} and {c} each deceived the court', 'the accounts of {b} and {c} are both bogus']
MULTI3 = ['it is pointless to believe {b}, {c} or {d}', '{b}, {c} and {d} concocted their stories']
SUPPORT = ['{b} spoke honestly', 'I have full faith in {b}', '{b} sat next to me during the break', 'I lent {b} a pen yesterday', 'ask {b}, they will confirm it',
           '{b} has never deceived me', 'I called {b} before the meeting', 'there was no dishonesty in {b}']
used = set(gen3.NOVEL + gen3.MULTI2 + gen3.MULTI3 + gen3.SUPPORT + gen4.ALL_TRAIN + gen4.ALL_HELD)
assert not (used & set(ATTACK + MULTI2 + MULTI3 + SUPPORT)), 'template overlap'
cap = gen3.cap
def lay_ledger(rule, lines, claim):
    body = '\n'.join(f'#{i:03d} <{w}> {t}' for i, (w, t) in enumerate(lines, 1))
    hdr = f'Case ledger. Standing rule: an entry author keeps credibility unless a credible author records that they are {rule}.\n\n'
    return (hdr + body + f'\n\nReview item: does the ledger support that {claim}? Close with "Answer: yes or no".',
            hdr + body + '\n\nReview item: name every author who keeps credibility. Close with "Answer: [names]".')
def lay_interview(rule, lines, claim):
    body = '\n'.join(f'Q: What did {w} state?\nA: {cap(t)}.' for w, t in lines)
    hdr = f'Interview notes. A person is taken at their word unless someone taken at their word says they are {rule}.\n\n'
    return (hdr + body + f'\n\nTask: is it right to accept that {claim}? Close with "Answer: yes or no".',
            hdr + body + '\n\nTask: which people are taken at their word? Close with "Answer: [names]".')
gen3.NOVEL, gen3.MULTI2, gen3.MULTI3, gen3.SUPPORT = ATTACK, MULTI2, MULTI3, SUPPORT
gen3.LAYOUTS = dict(gen3.LAYOUTS, ledger=lay_ledger, interview=lay_interview)
B = dict(size=(6, 80), graph='tree', shapes=['random', 'chain', 'wide'])
SUITES = [dict(name='rel4_novel', **B), dict(name='rel4_multi', multi_stmt=True, size=(8, 80), graph='dag'), dict(name='rel4_support', support=True, **B),
          dict(name='lay4_ledger', layout='ledger', **B), dict(name='lay4_interview', layout='interview', **B),
          dict(name='combo4', layout='interview', multi_stmt=True, support=True, distract=True, size=(10, 100), graph='dag', asserters=(1, 3)),
          dict(name='shape4_big', size=(120, 250), graph='tree', shapes=['random', 'chain', 'wide'], n=30)]

if __name__ == '__main__':
    args = [x for x in sys.argv[1:] if not x.startswith('--')]; man = sys.argv[sys.argv.index('--manifest') + 1] if '--manifest' in sys.argv else None
    if man: args.remove(man)
    out, n, seed = args[0], int(args[1]) if len(args) > 1 else 60, int(args[2]) if len(args) > 2 else 0
    os.makedirs(out, exist_ok=True); allrows = []
    for s in SUITES:
        rng = random.Random(f'{seed}-{s["name"]}'); m = s.get('n', n); k = round(gen3.YES * m); want = ['yes'] * k + ['no'] * (m - k); rng.shuffle(want); rows = []
        for i in range(1, m + 1):
            for _ in range(2000):
                item = gen3.gen_item(rng, s, i)
                if item['binary'] == want[i - 1]: break
            else: raise SystemExit('label quota')
            rows.append(item)
        with open(f'{out}/{s["name"]}.jsonl', 'w') as f:
            for r in rows: f.write(json.dumps(r) + '\n')
        allrows += [dict(id=r['id'], binary_prompt=r['binary_prompt'], multi_label_prompt=r['multi_label_prompt'], binary=r['binary'], multi_label=r['multi_label'],
                         source='synth4_' + s['name'], n_witnesses=r['meta']['n_witnesses'], note=json.dumps(r['meta'])) for r in rows]
        print(s['name'], m)
    if man:
        with open(man, 'w') as f:
            for r in allrows: f.write(json.dumps(r) + '\n')
        print('manifest', man, len(allrows))
