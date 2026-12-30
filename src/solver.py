"""P0 regex parser + grounded-semantics solver for PART. Usage: python -I src/solver.py <jsonl> [--eval]"""
import json, re, sys

def parse(prompt):
    flat = prompt.replace('\n', ' ')
    rule = re.search(r'believable testimony that they are (.*?)\. Now', flat).group(1)
    body = prompt.split('following facts:\n\n')[1].split('\n\nFinal question')[0].split('\n')
    q = re.sub(r'\s+', ' ', prompt.split('Final question:')[1].split('End your')[0]).strip()
    witnesses, attacks, claims, odd = [], [], {}, []
    for l in body:
        m = re.match(r'Witness (\S+) says that (.*)$', l.strip())
        if not m: odd.append(l); continue
        w, s = m.groups(); s = re.sub(r'\s+', ' ', s).strip()
        if w not in witnesses: witnesses.append(w)   # a witness may testify several times
        a = re.match(r'([^\W\d_][\w\'-]*) is (.+)$', s)   # a name: one token starting with a letter of any script/case; the exact rule text below is what makes it an attack
        if a and a.group(2) == rule:
            attacks.append((w, a.group(1)))
        elif a and re.match(r'(a |an |not |un)?\w', a.group(2)) and a.group(1) not in ('The',) and s.split()[0][0].isupper() and len(s.split()) <= 6:
            odd.append('MIXED?:' + l)   # possible attack with different lexicon
            claims.setdefault(s, []).append(w)
        else:
            claims.setdefault(s, []).append(w)
    qm = re.match(r'can (?:we|you|one|it) (?:be )?believe[d]? that (.*)\?$', q)   # 'can we believe that X?' / 'can it be believed that X?'
    return dict(witnesses=witnesses, attacks=attacks, claims=claims, query=qm.group(1) if qm else None, odd=odd)

def grounded(nodes, attacks):
    att = {n: set() for n in nodes}
    for a, b in attacks:
        att.setdefault(b, set()).add(a); att.setdefault(a, set())
    state = {}
    changed = True
    while changed:
        changed = False
        for n, ps in att.items():
            if n in state: continue
            if all(state.get(p) == 'out' for p in ps): state[n] = 'in'; changed = True
            elif any(state.get(p) == 'in' for p in ps): state[n] = 'out'; changed = True
    return state  # nodes missing = undecided (cycle)

def solve(item):
    pb, pm = parse(item['binary_prompt']), parse(item['multi_label_prompt'])
    st = grounded(pm['witnesses'], pm['attacks'])
    believed = sorted(w for w in pm['witnesses'] if st.get(w) == 'in')
    sb = grounded(pb['witnesses'], pb['attacks'])
    askers = pb['claims'].get(pb['query'], [])
    binary = 'yes' if any(sb.get(a) == 'in' for a in askers) else 'no'
    flags = pb['odd'] + pm['odd']
    if not askers: flags.append('NO_ASSERTER')
    if set(pb['attacks']) != set(pm['attacks']): flags.append('PROMPT_MISMATCH')
    return binary, believed, flags

if __name__ == '__main__':
    rows = [json.loads(l) for l in open(sys.argv[1])]
    ok = okb = okm = 0; fl = 0
    for r in rows:
        b, m, f = solve(r); fl += bool(f)
        if '--eval' in sys.argv:
            okb += b == r['binary']; okm += m == sorted(r['multi_label'])
            ok += (b == r['binary'] and m == sorted(r['multi_label']))
            if b != r['binary'] or m != sorted(r['multi_label']): print('MISS', r['id'], f[:2])
    n = len(rows); print(f'n={n} binary={okb}/{n} multi={okm}/{n} flagged={fl}')
