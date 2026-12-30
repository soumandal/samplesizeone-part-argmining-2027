"""Build P1 (sentence parser) training data.
P1 task: given the rule phrase and ONE testimony sentence (text after 'Witness X says that'),
output 'ATTACK <target name>' if the sentence asserts the named witness is <rule>, else 'CLAIM'.
Negated attacks ('X is not a liar') and other statements -> CLAIM (default policy: not an attack).

Sources (no eval-suite contamination: data/synth is never read, NEW_RULES/NEW_CLAIMS are excluded):
  * train.jsonl sentences (labels from the 3000/3000 solver parse), 5% of puzzles held out as dev
  * lexicon augmentation: train targets/names x AUG_RULES (disjoint from train rules and NEW_RULES)
  * negation / distractor augmentation (CLAIM), AUG_RULES only
Usage: python -I src/p1_data.py <outdir> [seed]"""
import json, random, re, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from solver import parse

AUG_RULES = ['a liar', 'a crook', 'a rogue', 'deceptive', 'false', 'a hypocrite',
             'a scoundrel', 'a manipulator', 'a conman', 'a forger', 'a rat', 'a snitch', 'a villain',
             'not honest at heart', 'not dependable', 'not sincere', 'a deceitful person', 'a shady character',
             'an infiltrator', 'a plant', 'a defector', 'unfaithful', 'disloyal', 'a backstabber', 'a bad actor',
             'shifty', 'a dissembler', 'a pretender', 'a fibber', 'a rogue agent', 'untrue', 'an operative', 'a charlatan type']
AUG_RULES = sorted({r.strip() for r in AUG_RULES})
from gen import RULES, NEW_RULES
assert not set(AUG_RULES) & (set(RULES) | set(NEW_RULES)), set(AUG_RULES) & (set(RULES) | set(NEW_RULES))
NEG_FORMS = ['{t} is not {r}', '{t} is not {r}', "{t} isn't {r}", '{t} is definitely not {r}', '{t} was never {r}']
OTHER_FORMS = ['{t} was at the scene', '{t} is a neighbour', '{t} is a friend of the suspect', '{t} arrived late',
               '{t} is the manager', '{t} is honest', '{t} is trustworthy', '{t} is innocent', '{t} is tall',
               '{t} saw the whole thing', '{t} is an accountant', '{t} is new here']

def prompt(rule, s):
    return (f'Rule phrase: they are {rule}\nTestimony: {s}\n'
            f'If the testimony says a named witness is {rule}, answer "ATTACK <name>". Otherwise answer "CLAIM".')

def ex(rule, s, label, kind):
    return dict(rule=rule, sentence=s, prompt=prompt(rule, s), target=label, kind=kind)

def label_of(rule, s):
    a = re.match(r'([A-Z][\w\'-]*) is (.+)$', s)
    return f'ATTACK {a.group(1)}' if a and a.group(2) == rule else 'CLAIM'

def main(out, seed=0):
    rng = random.Random(seed); os.makedirs(out, exist_ok=True)
    rows = [json.loads(l) for l in open('data/argpart/data/train.jsonl')]
    ids = sorted(r['id'] for r in rows); rng.shuffle(ids); dev_ids = set(ids[:150])
    train, dev, seen, names = [], [], set(), set()
    for r in rows:
        p = r['binary_prompt']; flat = p.replace('\n', ' ')
        rule = re.search(r'they are (.*?)\. Now', flat).group(1)
        body = p.split('following facts:\n\n')[1].split('\n\nFinal question')[0].split('\n')
        for l in body:
            m = re.match(r'Witness (\S+) says that (.*)$', l.strip())
            s = re.sub(r'\s+', ' ', m.group(2)).strip(); names.add(m.group(1))
            e = ex(rule, s, label_of(rule, s), 'train')
            if r['id'] in dev_ids: dev.append(e); continue
            if (rule, s) in seen: continue
            seen.add((rule, s)); train.append(e)
    names = sorted(names); n_real = len(train)
    claims = sorted({e['sentence'] for e in train if e['target'] == 'CLAIM'})
    # lexicon augmentation: new rule phrases, positives + negations + other statements + claims
    for rule in AUG_RULES:
        for _ in range(450):
            t = rng.choice(names); train.append(ex(rule, f'{t} is {rule}', f'ATTACK {t}', 'aug_attack'))
        for _ in range(120):
            t = rng.choice(names)
            train.append(ex(rule, rng.choice(NEG_FORMS).format(t=t, r=rule), 'CLAIM', 'aug_neg'))
        for _ in range(40):
            train.append(ex(rule, rng.choice(OTHER_FORMS).format(t=rng.choice(names)), 'CLAIM', 'aug_other'))
        for _ in range(20):
            train.append(ex(rule, rng.choice(claims), 'CLAIM', 'aug_claim'))
    rng.shuffle(train)
    for name, d in (('train', train), ('dev', dev)):
        with open(f'{out}/{name}.jsonl', 'w') as f:
            for e in d: f.write(json.dumps(e) + '\n')
    from collections import Counter
    print('train', len(train), Counter(e['kind'] for e in train), 'dev', len(dev), Counter(e['target'][:6] for e in train))

if __name__ == '__main__':
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 0)
