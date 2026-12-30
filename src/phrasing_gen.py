"""Varied-phrasing puzzle generator (TRAINING data for P1/P2 retraining; the external varied set stays EVAL ONLY).
Reads data/phrasings/templates.json (teacher-written), applies a keyword gate for explicit accusations, splits TEMPLATES
train/dev (dev templates never appear in train), and builds puzzles with gold graphs (incl. two-target accusations,
neutral mentions that are NOT attacks, extra factual statements). Labels come from an independent bottom-up pass.
python -I src/phrasing_gen.py [outdir=data/phrasings] [n_train=3000] [n_dev=300] [seed=0]"""
import json, re, random, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gen import NAMES, CLAIMS
from solver import grounded

STRONG = re.compile(r"\b(lie|lies|lied|lying|liar|liars|false|falsely|falsehood|falsehoods|untruth\w*|not truthful|dishonest\w*|honesty|fabricat\w*|invent\w*|made up|making things up|fib|fibbing|deceiv\w*|deceit\w*|mislead\w*|misled|cannot be trusted|can't be trusted|not be trusted|untrustworthy|unreliable|not believable|credib\w*|trustworth\w*|truth)\b", re.I)
WEAK = re.compile(r"inconsisten|conflicting|contradict|selectively|omit|failed to mention|skewed|lacks|evasive|biases", re.I)

HEADERS = [
 "Read the testimony below. A witness should be trusted unless some trusted witness accuses them of lying or of being unreliable. Statements about the facts of the case are not accusations. There are no circular accusations.",
 "Courtroom puzzle: someone's word is accepted only if none of the people accusing them of dishonesty is themselves accepted. Remarks that merely mention a witness, or that describe events, do not count as accusations. No chain of accusations loops back.",
 "Below are statements from several witnesses. Take a witness at their word unless a witness who is taken at their word says they are dishonest or unreliable. Neutral remarks about a witness are not accusations, and accusations never form a cycle.",
 "Credibility task. Each witness is believable provided that no believable witness calls them a liar or otherwise attacks their honesty. Facts about the case and friendly or neutral remarks are not attacks. The accusations contain no loops.",
 "Evaluate the following testimony. Rule: a witness stands unless a standing witness impugns their honesty. Only accusations of dishonesty count; everything else is background. Accusations are never circular.",
 "Puzzle. Whoever is accused of dishonesty by a believable witness is not believable; everybody else is. Statements that only describe events or mention a witness neutrally are not accusations, and there are no cycles.",
]
CLAIM_T = ["Witness {S} reports that {C}.", "Witness {S} states that {C}.", "{S} told the court that {C}.", "According to {S}, {C}.",
           "Witness {S} says: {C}.", "{S} testified that {C}.", "It is {S} who says that {C}.", "{S} maintains that {C}."]
QUESTION_T = ["The claim in question is: {C}.", "We want to know whether the following can be believed: {C}.", "Question: should we believe that {C}?",
              "Can the claim that {C} be believed?", "Decide whether this is believable: {C}."]

def load_bank(path='data/phrasings/templates.json'):
    b = json.load(open(path)); out = {}; stats = {}
    for st, v in b.items():
        if st == 'neutral': keep = v
        else: keep = [t for t in v if STRONG.search(t) and not (WEAK.search(t) and not re.search(r'lie|lying|liar|false|dishonest|fabricat|invent|made up|untrust|cannot be trusted|honesty', t, re.I))]
        stats[st] = (len(v), len(keep)); out[st] = sorted(set(keep))
    return out, stats

def split_templates(bank, seed=0, dev_frac=0.15):
    rng = random.Random(seed); tr, dv = {}, {}
    for st, v in bank.items():
        v = v[:]; rng.shuffle(v); k = max(1, int(len(v) * dev_frac)); dv[st], tr[st] = v[:k], v[k:]
    return tr, dv

def fill(t, **kw): return re.sub(r'\{([A-Za-z0-9]+)\}', lambda m: kw[m.group(1)], t)

def build(rng, tpl, idx, size=(5, 40)):
    n = rng.randint(*size); names = rng.sample(NAMES, n); claim = rng.choice(CLAIMS)
    atk_styles = [s for s in tpl if s not in ('neutral', 'two_target')]
    stm = []; edges = []                                   # witness i attacks only witnesses j < i  => acyclic by construction
    for i in range(n):
        S = names[i]
        if i == 0: stm.append(dict(speaker=S, kind='claim', text=fill(rng.choice(CLAIM_T), S=S, C=claim), targets=[], template='claim')); continue
        r = rng.random()
        if r < 0.12:      # neutral mention (not an attack) or extra factual statement
            if rng.random() < 0.5 and tpl['neutral']:
                t = rng.choice(tpl['neutral']); T = names[rng.randrange(i)]
                stm.append(dict(speaker=S, kind='neutral', text=fill(t, S=S, T=T), targets=[], template=t))
            else:
                c2 = rng.choice([c for c in CLAIMS if c != claim])
                stm.append(dict(speaker=S, kind='other_claim', text=fill(rng.choice(CLAIM_T), S=S, C=c2), targets=[], template='claim'))
        elif r < 0.27 and i >= 2:   # two-target accusation
            t = rng.choice(tpl['two_target']); a, b = rng.sample(range(i), 2); T1, T2 = names[a], names[b]
            stm.append(dict(speaker=S, kind='attack', text=fill(t, S=S, T1=T1, T2=T2), targets=[T1, T2], template=t)); edges += [(S, T1), (S, T2)]
        else:
            st = rng.choice(atk_styles); t = rng.choice(tpl[st]); j = rng.randrange(max(0, i - 6), i) if rng.random() < .5 else rng.randrange(i)
            T = names[j]; stm.append(dict(speaker=S, kind='attack', text=fill(t, S=S, T=T), targets=[T], template=t)); edges.append((S, T))
    # labels: attackers have larger index -> process from the end
    pos = {w: k for k, w in enumerate(names)}; IN = {}
    att = {w: [] for w in names}
    for u, v in edges: att[v].append(u)
    for w in sorted(names, key=lambda w: -pos[w]): IN[w] = not any(IN[u] for u in att[w])
    order = list(range(n)); rng.shuffle(order); stm_shuf = [stm[k] for k in order]
    ws_listed = names[:]; rng.shuffle(ws_listed)
    lines = [f'{k + 1}. {s["text"]}' for k, s in enumerate(stm_shuf)]
    hdr = rng.choice(HEADERS)
    prompt = (hdr + '\n\nWitnesses: ' + ', '.join(ws_listed) + '.\n\nStatements:\n' + '\n'.join(lines) + '\n\n' + fill(rng.choice(QUESTION_T), C=claim))
    return dict(id=f'phr-{idx:05d}', prompt=prompt, witnesses=sorted(names), claim=claim, claim_speaker=names[0], gold_edges=[list(e) for e in edges],
                gold_binary='yes' if IN[names[0]] else 'no', gold_accepted=sorted(w for w in names if IN[w]), n_witnesses=n,
                statements=[dict(text=s['text'], speaker=s['speaker'], kind=s['kind'], targets=s['targets']) for s in stm_shuf])

def main(out='data/phrasings', n_train=3000, n_dev=300, seed=0):
    bank, stats = load_bank(); tr, dv = split_templates(bank, seed)
    print('template bank (raw, kept):', stats); print('train templates', {k: len(v) for k, v in tr.items()}, 'dev', {k: len(v) for k, v in dv.items()})
    rng = random.Random(seed)
    for name, tpl, n in (('train', tr, n_train), ('dev', dv, n_dev)):
        rows = []
        for i in range(n):   # rejection-sample the binary label to ~40% yes (PART train is 37.5%)
            want = 'yes' if rng.random() < 0.4 else 'no'
            while True:
                r = build(rng, tpl, i)
                if r['gold_binary'] == want: break
            rows.append(r)
        with open(f'{out}/{name}.jsonl', 'w') as f:
            for r in rows: f.write(json.dumps(r) + '\n')
        # independent verification of gold labels via solver.grounded
        bad = 0
        for r in rows:
            st = grounded(r['witnesses'], [tuple(e) for e in r['gold_edges']])
            acc = sorted(w for w in r['witnesses'] if st.get(w) == 'in')
            bad += acc != r['gold_accepted'] or ('yes' if st.get(r['claim_speaker']) == 'in' else 'no') != r['gold_binary']
        ys = sum(r['gold_binary'] == 'yes' for r in rows) / n; two = sum(any(len(s['targets']) == 2 for s in r['statements']) for r in rows) / n
        print(f'{name}: n={n} label_mismatch_vs_solver={bad} yes_rate={ys:.2f} puzzles_with_two_target={two:.2f} mean_witnesses={sum(r["n_witnesses"] for r in rows)/n:.1f}')
    # contamination check vs held-out external set
    def norm(t): return re.sub(r'\s+', ' ', t.lower()).strip(' .')
    ev = set()
    ext = 'data/external_varied/varied_attacks_50.jsonl'   # third-party eval set, not redistributed: check skipped if absent
    for l in (open(ext) if os.path.exists(ext) else []):
        r = json.loads(l)
        for s in re.findall(r'^\d+\. (.*)$', r['prompt'], re.M):
            for nme in r['witnesses']: s = re.sub(r'\b' + nme + r'\b', 'N', s)
            ev.add(norm(s))
    allt = {re.sub(r'\{[A-Za-z0-9]+\}', 'N', t).lower().strip(' .') for v in bank.values() for t in v}
    print('exact template overlap with external eval set:', len(allt & {e.lower().strip(' .') for e in ev}))

if __name__ == '__main__':
    a = sys.argv; main(*(a[1:2] or ['data/phrasings']), *(int(x) for x in a[2:5]))
