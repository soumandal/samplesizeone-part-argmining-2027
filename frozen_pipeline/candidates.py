"""A candidate is one extractor's answer for one prompt: an attack graph (nodes + edges) and the witnesses who asserted the queried claim.
`make_candidate` runs the label-free validity checks; a candidate with any `bad` reason does not get to vote unless nothing else is valid."""
import re
from regex_parser import grounded, parse as regex_parse

# a witness name is not a bare number, has no brackets/separators and is not an ALL-CAPS token (layout artefacts such as '#001', '[3]', 'MEMO')
STRUCTURAL = re.compile(r'^#?\d+$|[<>\[\](){}|#:=]|^[A-Z]{3,}(?:-\d+)?$')


def occurs(name, text):
    return re.search(r'(?<!\w)' + re.escape(name) + r'(?!\w)', text) is not None


def is_acyclic(nodes, edges):
    all_nodes = set(nodes) | {x for e in edges for x in e}
    return len(grounded(list(all_nodes), edges)) == len(all_nodes)


def make_candidate(method, doc, edges, nodes, askers, reasons=None):
    edges = [tuple(e) for e in edges]
    nodes = list(dict.fromkeys(nodes))
    bad = list(reasons or [])
    if any(u == v for u, v in edges):
        bad.append('SELFLOOP')
    elif not is_acyclic(nodes, edges):
        bad.append('CYCLE')
    names = set(nodes) | {x for e in edges for x in e}
    if not all(occurs(n, doc['body']) for n in names):
        bad.append('NAME')                       # a name that is not in the prompt
    if any(STRUCTURAL.search(n) for n in names):
        bad.append('STRUCTNAME')
    if any(u not in set(nodes) for u, _ in edges):
        bad.append('ATTACKER_NOT_WITNESS')
    return dict(method=method, edges=frozenset(edges), nodes=frozenset(nodes), askers=list(askers), bad=bad)


def regex_candidate(doc, prompt):
    try:
        r = regex_parse(prompt)
    except Exception:
        return None
    reasons = ['REGEX_FLAG'] if r['odd'] or not r['witnesses'] else []
    askers = r['claims'].get(r['query'], []) if r['query'] else []
    return make_candidate('REGEX', doc, r['attacks'], r['witnesses'], askers, reasons)


def verdict(cand, askers=None):
    """Solve a candidate: ('yes'/'no' for the binary question, sorted believed witnesses)."""
    nodes = list(cand['nodes'])
    state = grounded(list(set(nodes) | {x for e in cand['edges'] for x in e}), list(cand['edges']))
    asserters = cand['askers'] if askers is None else askers
    return ('yes' if any(state.get(x) == 'in' for x in asserters) else 'no'), sorted(w for w in nodes if state.get(w) == 'in')
