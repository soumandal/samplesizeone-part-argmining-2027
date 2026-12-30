"""LLM - turn the model's text output into a candidate graph.

The model (Qwen3-4B + LoRA) reads the WHOLE document and writes one line per statement, in order:
    Speaker>Target1,Target2     the speaker attacks these witnesses
    Speaker=CLAIM               the speaker made a plain claim
    ASSERTERS: A, B             (last line) witnesses whose statement is the claim asked about ('-' for the multi-label question)

Copying long documents sometimes corrupts a name ('Malalia' -> 'Malia', 'Eygerdur' -> 'Eye'). Before validating we therefore GROUND each line
in its own statement (see `ground_lines`): a name that is not in its statement is replaced by the name that statement really contains.
"""
import re, unicodedata, collections
from candidates import make_candidate, occurs

# ----------------------------------------------------------------------------- reading the model output
LEADING_INDEX = re.compile(r'^(?:#\d+|\[\d+\]|\d+[.):])\s+')          # '#001 ', '[3] ', '4. ' copied from the layout
LEADING_LABEL = re.compile(r'^[A-Z]{2,}[:]?\s+(?=[A-Za-z])')           # 'MEMO Liana>X': an ALL-CAPS layout label before the speaker


def clean(line):
    return LEADING_LABEL.sub('', LEADING_INDEX.sub('', line.strip()))


class TailAsserters(list):
    """Asserters read from the tail of an echoed question (no 'ASSERTERS:' line): weak evidence, last resort only."""


def split_asserters(output):
    """Returns (text without the ASSERTERS line, asserter names)."""
    m = re.search(r'ASSERTERS:[ \t]*([^\n]*)', output)
    if m:
        names = [clean(x) for x in m.group(1).split(',') if x.strip() and x.strip() != '-']
        return output[:m.start()] + output[m.end():], names
    if '?' in output:   # the model echoed the question and wrote the names right after it
        tail = output.rsplit('?', 1)[1].strip().split('\n')[0]
        return output, TailAsserters(clean(x) for x in tail.split(',') if x.strip() and x.strip() != '-' and len(x.split()) <= 2)
    return output, []


def parse_lines(output):
    """[(speaker, [targets])] for every statement line. A claim has no targets; a line we cannot read has speaker None."""
    result = []
    for line in output.split('\n'):
        line = clean(line)
        if not line or line.startswith('ASSERTERS:'):
            continue
        if '=CLAIM' in line:
            result.append((line.split('=CLAIM')[0].strip(), []))
        elif '>' in line:
            speaker, targets = [x.strip() for x in line.split('>', 1)]
            result.append((speaker, [t.strip() for t in re.split(r'[,;]', targets) if t.strip()]))
        else:
            result.append((None, []))
    return result


def parse_output(output):
    """(edges, asserters, speakers, n_lines) straight from the text, no checking."""
    text, asserters = split_asserters(output)
    edges, speakers, n_lines = [], [], 0
    for line in text.split('\n'):
        line = clean(line)
        if not line:
            continue
        n_lines += 1
        if '=CLAIM' in line:
            speakers.append(line.split('=CLAIM')[0].strip())
        elif '>' in line:
            speaker, targets = [x.strip() for x in line.split('>', 1)]
            speakers.append(speaker)
            edges += [(speaker, t.strip()) for t in re.split(r'[,;]', targets) if t.strip()]
    return edges, asserters, speakers, n_lines


# ----------------------------------------------------------------------------- name helpers
def fold(name):
    """Spelling-insensitive key: drop accents, casefold ('Imran' == 'İmran', 'Ĳtsje' == 'IJtsje')."""
    return ''.join(c for c in unicodedata.normalize('NFKD', name) if not unicodedata.combining(c)).casefold()


def edit_distance(x, y, cap):
    """Levenshtein distance; returns cap+1 as soon as it is certainly larger than cap."""
    if abs(len(x) - len(y)) > cap:
        return cap + 1
    prev = list(range(len(y) + 1))
    for i, cx in enumerate(x, 1):
        cur = [i]
        for j, cy in enumerate(y, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (cx != cy)))
        if min(cur) > cap:
            return cap + 1
        prev = cur
    return prev[-1]


def recase_fn(doc):
    """Maps a name the model re-cased ('IMANI') to the prompt's spelling; everything else passes through."""
    spellings = collections.defaultdict(set)
    known = set(doc['nodes'] or []) | {s for s, _, _ in doc['statements'] if s}
    for n in known:
        spellings[n.casefold()].add(n)

    def recase(n):
        same = spellings.get(n.casefold(), ())
        return next(iter(same)) if n not in same and len(same) == 1 else n
    return recase


# ----------------------------------------------------------------------------- grounding
MAX_EDITS = 2   # fixed in advance, never tuned on evaluation data: at most 2 edits and fewer than half of the shorter name's letters


def close_enough(a, b):
    fa, fb = fold(a), fold(b)
    return edit_distance(fa, fb, MAX_EDITS) <= min(MAX_EDITS, (min(len(fa), len(fb)) - 1) // 2)


def ground_lines(doc, output, recase):
    """Check each output line against its own statement. Only when the model wrote exactly one line per statement (so lines align by position).

    * speaker: if the statement names its speaker and the model's speaker is a near-miss of it, use the statement's speaker.
    * target:  a target that is not a word of its statement is replaced by the nearest name of that statement (unique, within MAX_EDITS);
               failing that, by the statement's only other known witness (the target can only be a mis-copy of it).
    Returns (edges, n_replacements, speakers) or None when lines and statements cannot be aligned."""
    lines = parse_lines(output)
    statements = doc['statements']
    if not statements or len(lines) != len(statements):
        return None
    witnesses = set(doc['nodes'] or [])
    edges, speakers, replaced = [], [], 0
    for (speaker, targets), (true_speaker, _, text) in zip(lines, statements):
        if speaker is None:
            continue
        speaker, targets = recase(speaker), [recase(t) for t in targets]
        if true_speaker and speaker != true_speaker and close_enough(speaker, true_speaker):
            speaker = true_speaker; replaced += 1
        speakers.append(speaker)
        # names this statement could be talking about
        words = dict.fromkeys(re.sub(r"['’]s$", '', w) for w in re.findall(r"[^\W\d_][\w'’-]*", text))
        options = [w for w in words if w != speaker and w not in targets and w not in ('Witness', 'says', 'that') and not w[0].islower()]
        fixed = []
        for t in targets:
            if occurs(t, text) or not options:
                fixed.append(t); continue
            ranked = sorted((edit_distance(fold(t), fold(o), MAX_EDITS), o) for o in options)
            dist, best = ranked[0]
            unique = len(ranked) == 1 or ranked[1][0] > dist
            if close_enough(t, best) and unique:
                fixed.append(best); options.remove(best); replaced += 1; continue
            only_witness = [o for o in options if o in witnesses]
            if len(only_witness) == 1 and t not in fixed:
                fixed.append(only_witness[0]); options.remove(only_witness[0]); replaced += 1
            else:
                fixed.append(t)
        edges += [(speaker, t) for t in fixed]
    return edges, replaced, speakers


# ----------------------------------------------------------------------------- candidate
def llm_candidate(doc, output):
    edges, asserters, speakers, n_lines = parse_output(output)
    recase = recase_fn(doc)
    edges = [(recase(u), recase(v)) for u, v in edges]
    asserters = (TailAsserters if isinstance(asserters, TailAsserters) else list)(recase(x) for x in asserters)
    speakers = [recase(x) for x in speakers]
    reasons, grounded_count = [], 0
    if doc['statements'] and n_lines != len(doc['statements']):
        reasons.append('LINECOUNT')                 # the model skipped or invented lines: this output cannot be aligned
    else:
        g = ground_lines(doc, output, recase)
        if g:
            edges, grounded_count, speakers = g
    if doc['nodes']:
        nodes = list(doc['nodes'])
    else:   # unknown witness set: use the model's speakers, but a 'speaker' that never occurs outside the question is not a witness
        nodes = [n for n in speakers if occurs(n, doc['body'])]
        edges = [(u, v) for u, v in edges if occurs(u, doc['body'])]
    askers = [] if isinstance(asserters, TailAsserters) else [x for x in asserters if x in set(nodes)]
    cand = make_candidate('LLM', doc, edges, nodes, askers, reasons)
    cand['grounded'] = grounded_count
    cand['askers_raw'] = tuple(asserters)
    return cand
