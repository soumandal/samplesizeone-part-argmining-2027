"""P2v3 TRAINING data (not eval). Targets the measured P2 failures on manifest3: (1) support / neutral statements that mention witnesses must be
'=CLAIM', not attacks; (2) novel attack phrasings and multi-target statements; (3) non-PART prompt layouts; (4) several asserters.
Held-out rule (PROVENANCE.md): NO attack/support/multi template and NO layout here may equal one in gen3.py (eval manifest3/3h) - asserted below.
Some train templates share a STRUCTURE with eval ones (first-person disbelief, 'nothing X says', imperative) with different words; that is deliberate
(we train the capability) and is why a separately written eval pack (gen_eval4.py) exists for a clean generalisation measure.
A few train templates/layouts are RESERVED (never in train.jsonl) and only appear in dev_held.jsonl to monitor generalisation.
Output per doc: prompt = doc_prompt2(PART-like or alternative puzzle text), target = one line per statement + ASSERTERS line.
python -I src/gen4.py <outdir> [n_docs] [seed]"""
import json, random, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from render import render, BIN_Q, MUL_Q
from gen import RULES, CLAIMS, NEW_CLAIMS, NAMES, new_names, make_tree
import gen3
from p2v2_data import doc_prompt2

TR_ATTACK = ['{b} cannot be relied upon', '{b} made the whole thing up', '{b} perjured themselves', '{b} is a known fraud', '{b} told the court nothing but falsehoods',
             'I would not trust anything {b} says', 'everything {b} says is invented', 'disregard the testimony of {b}', 'the account given by {b} is a fabrication',
             'the story {b} told is untrue', '{b} was lying to the investigators', '{b} twisted the facts on purpose', '{b} is an unreliable witness',
             'I know for a fact that {b} lied', 'you cannot believe a word from {b}', '{b} gave a deliberately false statement', 'nobody should take {b} at their word',
             '{b} falsified their account', 'it is clear that {b} is being untruthful', '{b} lied to everyone present', 'what {b} claims is simply false',
             '{b} has been caught in a lie before', '{b} misrepresented what happened', '{b} is not telling the truth about this']
HELD_ATTACK = ['{b} spun a tale that never happened', 'I refuse to accept what {b} says', 'the word of {b} is worthless', '{b} testified falsely']
TR_MULTI2 = ['{b} and {c} cannot be relied upon', 'neither {b} nor {c} told the truth', 'I would not trust {b} or {c}', '{b} and {c} both made it up',
             'both {b} and {c} are unreliable witnesses', '{b} as well as {c} perjured themselves']
TR_MULTI3 = ['{b}, {c} and {d} all made the account up', 'I do not trust {b}, {c} or {d}', '{b}, {c} and {d} are all unreliable witnesses', 'not one of {b}, {c} or {d} told the truth']
HELD_MULTI = ['{b} and {c} spun the same false tale', '{b}, {c} and {d} all testified falsely']
TR_SUPPORT = ['{b} told the truth', 'I vouch for {b}', '{b} is reliable', '{b} was with me all evening', 'I saw {b} at the station', '{b} did not lie',
              'I have never doubted {b}', '{b} has always been straight with me', '{b} confirmed the time to me', 'I believe everything {b} said', '{b} is a friend of mine',
              'I was sitting beside {b}', 'no one can call {b} a liar', '{b} arrived after I did', 'I asked {b} about it yesterday']
HELD_SUPPORT = ['I stand by {b}', '{b} was nowhere near the building', 'there is nothing false in what {b} said']
ALL_TRAIN = TR_ATTACK + TR_MULTI2 + TR_MULTI3 + TR_SUPPORT
ALL_HELD = HELD_ATTACK + HELD_MULTI + HELD_SUPPORT
_g3 = set(gen3.NOVEL + gen3.MULTI2 + gen3.MULTI3 + gen3.SUPPORT)
assert not (_g3 & set(ALL_TRAIN + ALL_HELD)), 'template overlap with gen3 eval pack'
assert not (set(ALL_TRAIN) & set(ALL_HELD))

def cap(s): return s[0].upper() + s[1:]
HDR = ['The following is a reasoning puzzle. Witnesses should always be believed\nunless there is believable testimony that they are {r}. Now consider the\nfollowing facts:\n\n',
       'Puzzle: a witness is to be believed unless a believed witness says they are {r}.\nTestimony:\n\n', 'Rule of the case: people are believed by default; they are not believed if someone believed calls them {r}.\n\n',
       'Reliability puzzle. Nobody is doubted unless a reliable person testifies that they are {r}.\n\n']
QB = ['Final question: can we believe that {c}?\nEnd your answer with: "Answer: yes or no".', 'Question: is it true that {c}? Give "Answer: yes" or "Answer: no".',
      'Decide whether {c}. End with "Answer: yes/no".', 'Is the following claim believable: {c}? End your answer with "Answer: yes or no".']
QM = ['Final question: which witnesses can be believed?\nEnd your answer with: "Answer: list of names that can be believed".\nE.g. Answer: [\'Alice\', \'Bob\']',
      'Question: who is believed? Give "Answer: [names]".', 'List everybody who can be believed. End with "Answer: [list of names]".', 'Which people are reliable? End your answer with "Answer: [names]".']

# layouts: (header, [(w, text)], question) -> prompt.  'minutes','report','table','verbose' are train; 'memo' is reserved (dev_held only).
def L_part(h, ls, q): return h + '\n'.join(f'Witness {w} says that {t}' for w, t in ls) + '\n\n' + q
def L_minutes(h, ls, q): return h + '\n'.join(f'[{i}] {w} (testimony): {cap(t)}.' for i, (w, t) in enumerate(ls, 1)) + '\n\n' + q
def L_report(h, ls, q): return h + '\n'.join(f'Report from {w}: "{cap(t)}."' for w, t in ls) + '\n\n' + q
def L_table(h, ls, q): return h + 'witness | statement\n' + '\n'.join(f'{w} | {t}' for w, t in ls) + '\n\n' + q
def L_verbose(h, ls, q): return h + ' '.join(f'{w} declared the following: {t}.' for w, t in ls) + '\n\n' + q
def L_listed(h, ls, q):
    names = sorted({w for w, _ in ls}); return h + 'Witnesses: ' + ', '.join(names) + '.\n\n' + '\n'.join(f'{i}. {w}: {t}' for i, (w, t) in enumerate(ls, 1)) + '\n\n' + q
def L_memo(h, ls, q): return h + '\n'.join(f'MEMO {w} >> {t}' for w, t in ls) + '\n\n' + q
TRAIN_LAYOUTS = dict(part=L_part, minutes=L_minutes, report=L_report, table=L_table, verbose=L_verbose, listed=L_listed)
HELD_LAYOUTS = dict(memo=L_memo)
LAY_W = dict(part=3, minutes=2, report=2, table=2, verbose=2, listed=2)

def build(rng, n, shape):
    names = rng.sample(NAMES, n + 6) if n + 6 <= len(NAMES) else new_names(rng, n + 6)
    wit, edges = names[:n], []
    if shape == 'dag':
        for i in range(1, n):
            for j in rng.sample(range(i), min(rng.choices([0, 1, 2, 3], [.12, .55, .25, .08])[0], i)): edges.append((wit[i], wit[j]))
    else:
        par = make_tree(rng, n - 1, shape); edges = [(wit[i], wit[par[i]]) for i in range(1, n)]
    ph = names[n:n + rng.randint(0, 3)]
    for p in ph: edges.append((rng.choice(wit), p))
    return wit, ph, edges

def gen_doc(rng, held=False):
    A, M2, M3, S = (HELD_ATTACK, HELD_MULTI[:1], HELD_MULTI[1:], HELD_SUPPORT) if held else (TR_ATTACK, TR_MULTI2, TR_MULTI3, TR_SUPPORT)
    r = rng.random(); n = rng.randint(4, 45) if r < .8 else (rng.randint(46, 110) if r < .96 else rng.randint(111, 200))
    wit, ph, edges = build(rng, n, rng.choice(['dag', 'dag', 'random', 'chain', 'wide']))
    rule = rng.choice(RULES); by = {}
    for a, b in edges: by.setdefault(a, []).append(b)
    lines, tgt = [], []   # (speaker, text), target line
    for a, ts in by.items():
        ts = list(ts)
        while ts:
            k = min(len(ts), 3) if len(ts) >= 2 and rng.random() < .35 else 1
            grp, ts = ts[:k], ts[k:]
            if k == 1: txt = f'{grp[0]} is {rule}' if (not held and rng.random() < .15) else rng.choice(A).format(b=grp[0])
            elif k == 2: txt = rng.choice(M2).format(b=grp[0], c=grp[1])
            else: txt = rng.choice(M3).format(b=grp[0], c=grp[1], d=grp[2])
            lines.append((a, txt)); tgt.append(f'{a}>{",".join(grp)}')
    claim = rng.choice(CLAIMS + NEW_CLAIMS); k = min(len(wit), rng.choices([1, 2, 3], [.6, .28, .12])[0])
    asserters = rng.sample(wit, k)
    for a in asserters: lines.append((a, claim)); tgt.append(f'{a}=CLAIM')
    for _ in range(int(len(edges) * rng.choice([0, .1, .2, .3]))):   # support / neutral mentions of witnesses: NOT attacks
        lines.append((rng.choice(wit), rng.choice(S).format(b=rng.choice(wit + ph)))); tgt.append(f'{lines[-1][0]}=CLAIM')
    pool = [c for c in CLAIMS + NEW_CLAIMS if c != claim]
    for _ in range(rng.choice([0, 0, rng.randint(1, max(1, n // 4))])): lines.append((rng.choice(wit), rng.choice(pool))); tgt.append(f'{lines[-1][0]}=CLAIM')
    order = list(range(len(lines))); rng.shuffle(order); lines = [lines[i] for i in order]; tgt = [tgt[i] for i in order]
    lay_names = list(HELD_LAYOUTS) if held else list(TRAIN_LAYOUTS)
    lay = rng.choice(lay_names) if held else rng.choices(lay_names, [LAY_W[x] for x in lay_names])[0]
    fn = (HELD_LAYOUTS if held else TRAIN_LAYOUTS)[lay]; binary = rng.random() < .5; h = rng.choice(HDR).format(r=rule)
    if binary: q = rng.choice(QB).format(c=claim); asr = [w for w, t in lines if t == claim]
    else: q = rng.choice(QM); asr = []
    prompt = fn(h, lines, q)
    return dict(prompt=doc_prompt2(prompt), target='\n'.join(tgt) + '\nASSERTERS: ' + (', '.join(dict.fromkeys(asr)) if asr else '-'), kind='gen4' + ('_held' if held else ''),
                n=len({w for w, _ in lines}), layout=lay)

def main(out, n, seed):
    os.makedirs(out, exist_ok=True); rng = random.Random(seed)
    for name, cnt, held in (('new_train', n, False), ('dev_held', 300, True), ('dev_seen', 200, False)):
        with open(f'{out}/{name}.jsonl', 'w') as f:
            for _ in range(cnt): f.write(json.dumps(gen_doc(rng, held)) + '\n')
        print(name, cnt)

if __name__ == '__main__':
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 6000, int(sys.argv[3]) if len(sys.argv) > 3 else 0)
