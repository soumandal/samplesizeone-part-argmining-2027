"""P2v4 TRAINING data (not eval). Targets the measured P2v3 failures (PARSER_SUMMARY.md, dev_held breakdown):
 (1) neutral / alibi / negated-attack statements that MENTION another witness were parsed as attacks (dev_held 'was nowhere near the building': 57% FP)
     -> many new neutral templates with one or two witness names, labelled Speaker=CLAIM, at 20-80% of the attack count (gen4 had 0-30%);
 (2) the model copies layout labels / indices into the speaker ('MEMO>Elsie', '#001>Kenna') -> new layouts whose statement lines carry varied tags/prefixes;
 (3) target copied from a similar name (varied-026 Fatima/Farah) -> confusable-name pairs in 25% of docs;
 (4) weakest attack paraphrases (invented-account, 'do not believe a word') -> extra attack templates.
HELD-OUT RULES (PROVENANCE.md): no template here equals one in gen3 / gen4 (train+held) / gen_eval4 (asserted below). Held out of TRAIN forever:
 the gen4 dev_held items (memo layout; 'nowhere near the building', 'I stand by', 'nothing false in', 4 attack + 2 multi templates), the ledger and interview layouts
 (manifest4), and HELD_NEUTRAL below (only in dev_neutral_held.jsonl). No layout here uses 'LABEL Name >> text' (memo), '#NNN <Name> text' (ledger) or Q:/A: (interview).
NEG templates (negated attacks such as 'X is not a liar') follow the current default policy = NOT an attack (as negtrap / gen3 SUPPORT 'not lying'); pass --no_neg
to drop them if the Dec 8-9 ambiguity-policy decision changes. python -I src/gen5.py <outdir> [n_docs] [seed] [--no_neg]"""
import json, random, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gen import RULES, CLAIMS, NEW_CLAIMS, NAMES, new_names
import gen3, gen4
from gen4 import HDR, QB, QM, build, cap, L_part, L_minutes, L_report, L_table, L_verbose, L_listed
from p2v2_data import doc_prompt2
import gen_eval4   # only for its template lists (disjointness assertion); never for data

NEUTRAL = ['I saw {b} at the harbor around nine', 'I watched {b} lock the front door', 'I ran into {b} outside the library', '{b} was on the night shift that day',
           '{b} took the morning train with me', '{b} told me the meeting moved to ten', 'I lent a ladder to {b}', '{b} lives two streets from me', '{b} was out of town last week',
           '{b} left the party before eleven', 'I was at the gym with {b}', 'I met {b} for the first time yesterday', 'I emailed {b} the documents on Monday',
           '{b} was wearing a red coat', 'I gave {b} a lift home', '{b} was in the meeting room when I arrived', 'I had lunch with {b} at noon', '{b} works at the same firm as I do',
           '{b} drove past the shop at six', 'I waved at {b} across the street', 'it was {b} who opened the door for me', 'I passed {b} on the stairs', '{b} asked me for directions',
           'I borrowed a book from {b}', '{b} was far from the scene that afternoon', '{b} sat in the back row', 'I overheard {b} on the phone but caught nothing', 'I handed the keys to {b}']
NEUTRAL2 = ['{b} and {c} were together at the cafe', 'I saw {b} talking to {c}', '{b} introduced me to {c}', '{b} and {c} left the hall together', 'I sat between {b} and {c}']
NEG = ['{b} is not a liar', 'I do not think {b} is untruthful', '{b} has never been caught lying', 'it would be wrong to call {b} dishonest', 'I am not accusing {b} of anything',
       'nobody has shown that {b} fabricated anything']
HELD_NEUTRAL = ['{b} was away from the premises at that hour', 'I can place {b} at the market that morning', '{b} never set foot in that room', 'I spoke to {b} by phone at noon']
NEW_ATTACK = ['I do not give any credit to {b}', 'you will find {b} is making it all up', 'the testimony of {b} is a pack of lies', 'the story from {b} was cooked up',
              'if {b} says it, it is false', '{b} invented the whole account', 'treat everything from {b} as untrue', 'what {b} told them was a deception',
              'I am sure {b} has not been honest here', '{b} gave them a false version of events', '{b} should not be taken seriously, they lie', 'every word from {b} is a falsehood']
NEW_MULTI2 = ['I give no credit to {b} or {c}', 'the stories of {b} and {c} were both cooked up', '{b} and {c} each gave a false version of events']
NEW_MULTI3 = ['{b}, {c} and {d} invented the whole thing', 'treat nothing from {b}, {c} or {d} as true']
_used = set(gen3.NOVEL + gen3.MULTI2 + gen3.MULTI3 + gen3.SUPPORT + gen4.ALL_TRAIN + gen4.ALL_HELD + gen_eval4.ATTACK + gen_eval4.MULTI2 + gen_eval4.MULTI3 + gen_eval4.SUPPORT)
_new = NEUTRAL + NEUTRAL2 + NEG + HELD_NEUTRAL + NEW_ATTACK + NEW_MULTI2 + NEW_MULTI3
assert not (_used & set(_new)), f'template overlap: {_used & set(_new)}'
assert len(_new) == len(set(_new)) and not (set(HELD_NEUTRAL) & set(NEUTRAL + NEUTRAL2 + NEG))
for t in NEUTRAL + NEUTRAL2 + NEG + NEW_ATTACK:
    assert not any(w in t.lower() for w in ('nowhere near', 'stand by', 'nothing false', 'building')), t   # keep the dev_held families out of training

CONF = [('Fatima', 'Farah'), ('Hassan', 'Hussain'), ('Kendra', 'Kiera'), ('Jonah', 'Jonas'), ('Elena', 'Elaina'), ('Marcus', 'Markus'), ('Sara', 'Sarah'), ('Leila', 'Layla'),
        ('Aiden', 'Ayden'), ('Brian', 'Bryan'), ('Katelyn', 'Kaitlyn'), ('Mohammed', 'Mohammad'), ('Zoe', 'Zoey'), ('Isaac', 'Izaak'), ('Jaden', 'Jayden'), ('Nadia', 'Nadine'),
        ('Tomas', 'Thomas'), ('Eli', 'Elias'), ('Maya', 'Mira'), ('Owen', 'Owain'), ('Reese', 'Reece'), ('Dana', 'Dani'), ('Alina', 'Alena'), ('Declan', 'Deklan')]

# new layouts: structural prefixes that must NOT be copied into the speaker (none equals memo / ledger / interview)
def L_log(h, ls, q): return h + '\n'.join(f'LOG {i:02d} | {w}: {t}' for i, (w, t) in enumerate(ls, 1)) + '\n\n' + q
def L_entry(h, ls, q): return h + '\n'.join(f'ENTRY: {w} said {t}' for w, t in ls) + '\n\n' + q
def L_arrow(h, ls, q): return h + '\n'.join(f'>> {w}: "{cap(t)}"' for w, t in ls) + '\n\n' + q
def L_item(h, ls, q): return h + '\n'.join(f'ITEM-{i} {w} - {t}' for i, (w, t) in enumerate(ls, 1)) + '\n\n' + q
def L_note(h, ls, q): return h + '\n'.join(f'NOTE ({w}) {t}' for w, t in ls) + '\n\n' + q
def L_dialog(h, ls, q): return h + '\n'.join(f'{w}: "{cap(t)}."' for w, t in ls) + '\n\n' + q
def L_paren(h, ls, q): return h + '\n'.join(f'{i}) {w}: {t}' for i, (w, t) in enumerate(ls, 1)) + '\n\n' + q
def L_stamp(h, ls, q): return h + '\n'.join(f'[{9 + i // 60:02d}:{i % 60:02d}] {w} -> {t}' for i, (w, t) in enumerate(ls)) + '\n\n' + q
LAYOUTS = dict(part=(L_part, 2), minutes=(L_minutes, 1), report=(L_report, 1), table=(L_table, 1), verbose=(L_verbose, 1), listed=(L_listed, 1),
               log=(L_log, 2), entry=(L_entry, 2), arrow=(L_arrow, 2), item=(L_item, 2), note=(L_note, 2), dialog=(L_dialog, 2), paren=(L_paren, 1), stamp=(L_stamp, 2))

def gen_doc(rng, held_neutral=False, use_neg=True):
    r = rng.random(); n = rng.randint(4, 45) if r < .8 else (rng.randint(46, 110) if r < .96 else rng.randint(111, 200))
    shape = rng.choice(['dag', 'dag', 'random', 'chain', 'wide'])
    conf = rng.choice([1, 1, 2, 3]) if (n >= 6 and rng.random() < .25) else 0
    wit, ph, edges = gen4.build(rng, n, shape)
    if conf:   # rename conf pairs into the witness list (both members), consistently across edges and phantoms
        used = set(wit + ph); pairs = [p for p in rng.sample(CONF, conf) if not (set(p) & used)]; slots = rng.sample(range(len(wit)), min(len(wit), 2 * len(pairs)))
        ren = {}
        for i, p in enumerate(pairs):
            if 2 * i + 1 < len(slots): ren[wit[slots[2 * i]]] = p[0]; ren[wit[slots[2 * i + 1]]] = p[1]
        wit = [ren.get(w, w) for w in wit]; edges = [(ren.get(a, a), ren.get(b, b)) for a, b in edges]
    rule = rng.choice(RULES); by = {}
    for a, b in edges: by.setdefault(a, []).append(b)
    A, M2, M3 = gen4.TR_ATTACK + NEW_ATTACK, gen4.TR_MULTI2 + NEW_MULTI2, gen4.TR_MULTI3 + NEW_MULTI3
    lines, tgt = [], []
    for a, ts in by.items():
        ts = list(ts)
        while ts:
            k = min(len(ts), 3) if len(ts) >= 2 and rng.random() < .35 else 1
            grp, ts = ts[:k], ts[k:]
            if k == 1: txt = f'{grp[0]} is {rule}' if rng.random() < .15 else rng.choice(A).format(b=grp[0])
            elif k == 2: txt = rng.choice(M2).format(b=grp[0], c=grp[1])
            else: txt = rng.choice(M3).format(b=grp[0], c=grp[1], d=grp[2])
            lines.append((a, txt)); tgt.append(f'{a}>{",".join(grp)}')
    claim = rng.choice(CLAIMS + NEW_CLAIMS); k = min(len(wit), rng.choices([1, 2, 3], [.6, .28, .12])[0])
    asserters = rng.sample(wit, k)
    for a in asserters: lines.append((a, claim)); tgt.append(f'{a}=CLAIM')
    singles = HELD_NEUTRAL if held_neutral else NEUTRAL + (NEG if use_neg else []) + gen4.TR_SUPPORT
    pairs_t = NEUTRAL2 if not held_neutral else ['{b} and {c} spent that hour at the pier']
    allw = wit + ph
    for _ in range(max(1, int(len(edges) * rng.choice([.2, .4, .6, .8])))):   # neutral statements that mention witnesses (incl. confusable ones): NOT attacks
        sp = rng.choice(wit)
        if rng.random() < .15 and len(allw) >= 2: b, c = rng.sample(allw, 2); txt = rng.choice(pairs_t).format(b=b, c=c)
        else: txt = rng.choice(singles).format(b=rng.choice(allw))
        lines.append((sp, txt)); tgt.append(f'{sp}=CLAIM')
    pool = [c for c in CLAIMS + NEW_CLAIMS if c != claim]
    for _ in range(rng.choice([0, 0, rng.randint(1, max(1, n // 4))])): lines.append((rng.choice(wit), rng.choice(pool))); tgt.append(f'{lines[-1][0]}=CLAIM')
    order = list(range(len(lines))); rng.shuffle(order); lines = [lines[i] for i in order]; tgt = [tgt[i] for i in order]
    lay = rng.choices(list(LAYOUTS), [LAYOUTS[x][1] for x in LAYOUTS])[0]; fn = LAYOUTS[lay][0]
    binary = rng.random() < .5; h = rng.choice(HDR).format(r=rule)
    if binary: q = rng.choice(QB).format(c=claim); asr = [w for w, t in lines if t == claim]
    else: q = rng.choice(QM); asr = []
    return dict(prompt=doc_prompt2(fn(h, lines, q)), target='\n'.join(tgt) + '\nASSERTERS: ' + (', '.join(dict.fromkeys(asr)) if asr else '-'),
                kind='gen5' + ('_neutralheld' if held_neutral else ''), n=len({w for w, _ in lines}), layout=lay, conf=conf)

def main(out, n, seed, use_neg):
    os.makedirs(out, exist_ok=True); rng = random.Random(seed)
    for name, cnt, hn in (('new_train', n, False), ('dev_seen', 200, False), ('dev_neutral_held', 200, True)):
        with open(f'{out}/{name}.jsonl', 'w') as f:
            for _ in range(cnt): f.write(json.dumps(gen_doc(rng, hn, use_neg)) + '\n')
        print(name, cnt)

if __name__ == '__main__':
    a = [x for x in sys.argv[1:] if not x.startswith('--')]
    main(a[0], int(a[1]) if len(a) > 1 else 6000, int(a[2]) if len(a) > 2 else 0, '--no_neg' not in sys.argv)
