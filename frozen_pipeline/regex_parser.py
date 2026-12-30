"""REGEX - the exact regex parser for the standard template, plus the grounded-semantics solver.

REGEX reads "Witness W says that N is <rule>" lines as attacks W -> N and everything else as plain claims.
Any line it cannot read, or that looks like an attack in a different wording, is recorded in `odd`;
the pipeline then marks REGEX's graph as unreliable (flag REGEX_FLAG) so it only votes when nothing else is valid.
"""
import re


def parse(prompt):
    rule = re.search(r'believable testimony that they are (.*?)\. Now', prompt.replace('\n', ' ')).group(1)
    facts = prompt.split('following facts:\n\n')[1].split('\n\nFinal question')[0].split('\n')
    question = re.sub(r'\s+', ' ', prompt.split('Final question:')[1].split('End your')[0]).strip()
    witnesses, attacks, claims, odd = [], [], {}, []
    for line in facts:
        m = re.match(r'Witness (\S+) says that (.*)$', line.strip())
        if not m:
            odd.append(line)
            continue
        witness, text = m.groups()
        text = re.sub(r'\s+', ' ', text).strip()
        if witness not in witnesses:
            witnesses.append(witness)
        # "<Name> is <something>": a name is one token starting with a letter of any script and case.
        named = re.match(r'([^\W\d_][\w\'-]*) is (.+)$', text)
        if named and named.group(2) == rule:                      # exactly the rule text -> attack
            attacks.append((witness, named.group(1)))
        elif (named and re.match(r'(a |an |not |un)?\w', named.group(2)) and named.group(1) != 'The'
              and text.split()[0][0].isupper() and len(text.split()) <= 6):
            odd.append('MIXED?:' + line)                          # maybe an attack in another wording
            claims.setdefault(text, []).append(witness)
        else:
            claims.setdefault(text, []).append(witness)
    q = re.match(r'can (?:we|you|one) believe that (.*)\?$', question)
    return dict(witnesses=witnesses, attacks=attacks, claims=claims, query=q.group(1) if q else None, odd=odd)


def grounded(nodes, attacks):
    """Grounded semantics. Returns {node: 'in' | 'out'}; nodes missing from the result are undecided (cycle)."""
    attackers = {n: set() for n in nodes}
    for a, b in attacks:
        attackers.setdefault(b, set()).add(a)
        attackers.setdefault(a, set())
    state, changed = {}, True
    while changed:
        changed = False
        for node, atk in attackers.items():
            if node in state:
                continue
            if all(state.get(x) == 'out' for x in atk):
                state[node] = 'in'; changed = True
            elif any(state.get(x) == 'in' for x in atk):
                state[node] = 'out'; changed = True
    return state
