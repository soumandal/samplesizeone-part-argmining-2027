"""Step 1 - read a PART prompt.

A prompt has three parts: a header (the rule, e.g. "... unless there is believable testimony that they are mendacious"),
a list of statements, and a final question. `read_prompt` returns a dict with:
  rule       the attack phrase from the header ("mendacious", "liars", ...)
  statements list of (speaker, claim_text, full_line); speaker is None when the line is not in the "Witness X says that ..." form
  query      the claim the binary question asks about, or None for the "which witnesses can be believed" question
  nodes      the witness names if EVERY statement names its speaker, else None (unknown)
  body       the prompt without its final question (a witness name must occur here)
"""
import re

DEFAULT_RULE = 'mendacious'


def normalize(text):
    """Lower-case, single-spaced, no trailing dot: used to compare claim texts."""
    return re.sub(r'\s+', ' ', text).strip().rstrip('.').lower()


def body_without_question(prompt):
    """The prompt minus its final question sentence (the sentence holding the last '?').
    Only trusted when that sentence sits within the last 600 characters."""
    i = prompt.rfind('?')
    if i < 0:
        return prompt
    start = max(prompt.rfind('. ', 0, i), prompt.rfind('\n', 0, i)) + 1
    return prompt[:start] if len(prompt) - start < 600 else prompt


def find_rule(prompt):
    m = re.search(r'they are (.*?)\. Now', prompt.replace('\n', ' '))
    return m.group(1) if m else DEFAULT_RULE


def find_statements(prompt):
    """One (speaker, claim_text, full_line) per statement line."""
    statements = []
    if 'following facts:\n\n' in prompt:
        facts = prompt.split('following facts:\n\n')[1].split('\n\nFinal question')[0].split('\n')
        for line in facts:
            line = line.strip()
            if not line:
                continue
            m = re.match(r'Witness (\S+) says that (.*)$', line)
            if m:
                statements.append((m.group(1), re.sub(r'\s+', ' ', m.group(2)).strip(), line))
            else:
                statements.append((None, line, line))
    else:  # numbered layout: "1. ..."
        for line in re.findall(r'^\d+\. (.*)$', prompt, re.M):
            statements.append((None, line, line))
    return statements


def find_query(prompt):
    """The claim the binary question asks about (None for the multi-label question)."""
    m = re.search(r'can (?:we|you|one) believe that (.*?)\?\s*\n', prompt + '\n')
    if m:
        return m.group(1).strip()
    m = re.search(r'The claim in question is: (.*?)\.?\s*$', prompt.strip())
    if m:
        return m.group(1).strip()
    # last resort: "does she accept that <claim>?", "does the ledger support that <claim>?"
    i = prompt.rfind('?')
    if i >= 0:
        start = max(prompt.rfind('. ', 0, i), prompt.rfind('\n', 0, i)) + 1
        m = re.search(r'\b(?:accept|believe|believable|credible|true|supports?|trust)\b[^?]*?\bthat (.*?)\?', prompt[start:i + 1])
        if m:
            return m.group(1).strip()
    return None


def read_prompt(prompt):
    statements = find_statements(prompt)
    speakers = [s for s, _, _ in statements]
    listed = re.search(r'^Witnesses: (.*?)\.?$', prompt, re.M)
    listed = [x.strip() for x in listed.group(1).split(',')] if listed else None
    # Only trust the speakers as the witness set when every statement has one (a partial list is not the witness set).
    explicit = speakers if statements and all(speakers) else None
    return dict(rule=find_rule(prompt), statements=statements, query=find_query(prompt),
                nodes=explicit or listed, text=prompt, body=body_without_question(prompt))
