"""Voting: pick one attack graph from the valid candidates, then solve it.

Candidates: LLM and REGEX for the binary prompt, LLM and REGEX for the multi-label prompt (up to four).
* Candidates with a validity problem (see candidates.py) are ignored while any valid one exists; if none is valid, all vote (mode ALL_INVALID).
* Each distinct graph gets the summed weight of its candidates: LLM = 1, REGEX = 0.5 (REGEX is exact on the standard template but fragile elsewhere).
* Ties between graphs go to the graph with most edges (LLM mostly loses edges, rarely invents them), then to LLM over REGEX.
* The binary answer is 'yes' when any asserter of the queried claim is believed ('in') in the winning graph.
"""
import collections
from candidates import verdict
from document import normalize
import re

WEIGHT = {'LLM': 1.0, 'REGEX': 0.5}
PRIORITY = ['LLM', 'REGEX']


def asserters_from_text(doc):
    """Speakers whose statement is exactly the queried claim (independent of any graph)."""
    q = normalize(doc['query']) if doc['query'] else None
    return sorted({s for s, text, _ in doc['statements'] if s and q and normalize(text) == q})


def asserters_from_lines(doc, nodes):
    """Layout-free: statements containing the queried claim; the one witness named in the rest of that statement is the asserter."""
    if not doc['query']:
        return []
    claim = re.compile(r'\s+'.join(re.escape(t) for t in doc['query'].rstrip('.').split()), re.I)
    found = set()
    for segment in re.split(r'(?<=[.!?])\s+|\n', doc['body']):
        if not claim.search(segment):
            continue
        rest = claim.sub(' ', segment)
        named = [n for n in nodes if re.search(r'(?<!\w)' + re.escape(n) + r'(?!\w)', rest)]
        if len(named) == 1:
            found.add(named[0])
    return sorted(found)


def vote(binary_cands, multi_cands, binary_doc):
    """binary_cands / multi_cands: {'LLM': cand, 'REGEX': cand}. Returns (binary_answer, believed_list, audit_info)."""
    everyone = [c for group in (binary_cands, multi_cands) for c in group.values() if c is not None]
    valid = [c for c in everyone if not c['bad']]
    pool, mode = (valid, 'valid') if valid else (everyone, 'ALL_INVALID')
    key = lambda c: (c['edges'], c['nodes'])
    votes = collections.Counter()
    for c in pool:
        votes[key(c)] += WEIGHT[c['method']]
    top = max(votes.values())
    tied = [g for g, v in votes.items() if v == top]
    best_method = lambda g: min(PRIORITY.index(c['method']) for c in pool if key(c) == g)
    winner = min(tied, key=lambda g: (-len(g[0]), best_method(g)))        # most edges, then priority
    kind = 'unanimous' if len(votes) == 1 else ('plurality' if len(tied) == 1 else 'tie-prio')
    win_cand = next(c for m in PRIORITY for c in [multi_cands.get(m), binary_cands.get(m)] if c is not None and key(c) == winner)

    # --- who asserted the queried claim?  (evidence, strongest first)
    asserters = None
    agreeing = [binary_cands[m] for m in PRIORITY if binary_cands.get(m) is not None and key(binary_cands[m]) == winner]
    if agreeing:                                    # per-name majority among binary candidates that built the winning graph
        counts = collections.Counter(x for c in agreeing for x in set(c['askers']))
        asserters = sorted(x for x, k in counts.items() if 2 * k > len(agreeing)) or None
    if asserters is None:                           # first binary candidate that named any asserter
        for m in PRIORITY:
            c = binary_cands.get(m)
            if c is not None and c['askers']:
                asserters = c['askers']; break
    from_text = asserters_from_text(binary_doc)
    if asserters is None and not from_text:         # statements that contain the claim
        found = asserters_from_lines(binary_doc, win_cand['nodes'])
        if found:
            asserters = found
    if asserters is None:                           # LLM's own ASSERTERS line, even from a losing/invalid candidate
        for m in PRIORITY:
            c = binary_cands.get(m)
            if c is not None and c.get('askers_raw'):
                got = [x for x in c['askers_raw'] if x in set(win_cand['nodes'])]
                if got:
                    asserters = got; break
    if from_text and set(from_text) <= set(win_cand['nodes']):
        asserters = list(from_text)                 # an exact text match beats the vote

    binary, _ = verdict(win_cand, asserters or [])
    _, believed = verdict(win_cand, [])
    audit = dict(mode=mode, kind=kind, votes=top, n_valid=len(valid), n_cands=len(everyone), winner=PRIORITY[best_method(winner)],
                 no_asserter=not asserters,
                 invalid={f'{m}{t}': c['bad'] for t, group in (('b', binary_cands), ('m', multi_cands)) for m, c in group.items() if c is not None and c['bad']},
                 grounded=sum(c.get('grounded', 0) for g in (binary_cands, multi_cands) for c in g.values() if c is not None))
    return binary, believed, audit
