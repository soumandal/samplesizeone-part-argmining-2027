"""Open-weight teacher (Qwen2.5-7B-Instruct, Apache-2.0; NO closed APIs) writes attack / neutral statement templates.
Slots: {S} accuser, {T} target (single), {T1}/{T2} (two targets). Templates are validated structurally, filtered for
near-duplicates of the held-out external eval templates (data/external_varied, never trained on), then judged by the same
teacher (does the sentence accuse the target(s) of lying/dishonesty? yes for attacks, no for neutral).
python -I src/phrasing_teacher.py [--out data/phrasings/templates.json] [--calls 8]"""
import json, re, random, argparse, os, sys
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

ap = argparse.ArgumentParser(); ap.add_argument('--out', default='data/phrasings/templates.json'); ap.add_argument('--calls', type=int, default=8)
ap.add_argument('--model', default='Qwen/Qwen2.5-7B-Instruct'); ap.add_argument('--seed', type=int, default=0); a = ap.parse_args()
random.seed(a.seed); torch.manual_seed(a.seed); os.makedirs(os.path.dirname(a.out), exist_ok=True)
tok = AutoTokenizer.from_pretrained(a.model, padding_side='left')
model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, device_map='cuda').eval()

STYLES = {   # name -> (slots, description, seed examples written by us)
 'direct': (['S', 'T'], 'a witness directly says another witness is lying or not telling the truth',
            ['{S} maintains that {T} is not being honest.', '{S} swears {T} is making things up.']),
 'reported': (['S', 'T'], 'a reporting verb introduces the accusation (alleges, insists, testifies, asserts, contends)',
              ['{S} testifies that {T} invented parts of the story.', 'It was {S} who insisted that {T} cannot be relied on.']),
 'passive': (['S', 'T'], 'the TARGET comes first and the accuser appears later (passive voice or "by")',
             ['{T} stands accused by {S} of fabricating the account.', 'The honesty of {T} is disputed by {S}.']),
 'possessive': (['S', 'T'], 'the accusation is about the target\'s account/story/testimony/word',
                ['{S} disputes the truthfulness of {T}\'s statement.', '{S} regards {T}\'s story as a fabrication.']),
 'opening_clause': (['S', 'T'], 'starts with a prepositional or framing clause (according to, in the view of, as far as ... is concerned)',
                    ['As {S} sees it, {T} has not told the truth.', 'To {S}, the words of {T} are simply false.']),
 'informal': (['S', 'T'], 'plain, informal or colloquial wording',
              ['{S} says {T} is full of it.', '{S} does not buy a word {T} says.']),
 'formal': (['S', 'T'], 'formal or legal register',
            ['{S} impugns the veracity of {T}.', '{S} submits that {T} gave false evidence.']),
 'two_target': (['S', 'T1', 'T2'], 'ONE witness accuses TWO named witnesses of lying in the same sentence (both targets must be accused)',
                ['{S} claims that both {T1} and {T2} are lying.', '{T1} and {T2} are both called liars by {S}.']),
 'neutral': (['S', 'T'], 'the witness mentions another witness but does NOT accuse them of anything (vouching for, praising, a neutral remark about where or when they were)',
             ['{S} vouches for {T}.', '{S} saw {T} arrive at the courthouse.']),
}

def chat(p): return tok.apply_chat_template([{'role': 'user', 'content': p}], tokenize=False, add_generation_prompt=True)

def gen(prompts, temp=0.9, max_new=700, bs=16):
    out = []
    for i in range(0, len(prompts), bs):
        enc = tok([chat(p) for p in prompts[i:i + bs]], return_tensors='pt', padding=True).to('cuda')
        with torch.no_grad():
            o = model.generate(**enc, max_new_tokens=max_new, do_sample=temp > 0, temperature=temp if temp > 0 else None, top_p=0.95 if temp > 0 else None)
        out += [tok.decode(s, skip_special_tokens=True) for s in o[:, enc['input_ids'].shape[1]:]]
        print(f'  gen {min(i + bs, len(prompts))}/{len(prompts)}', flush=True)
    return out

def make_prompt(style):
    slots, desc, seeds = STYLES[style]
    sl = ', '.join('{' + s + '}' for s in slots)
    return (f'Write 20 NEW, varied one-sentence templates for a witness-testimony puzzle. In each, {desc}.\n'
            f'Use exactly the placeholders {sl} (each exactly once, written with curly braces) and no real names. '
            f'Vary vocabulary, sentence structure and length. Each template must be a single sentence ending with a period.\n'
            f'Examples of the style (do not copy them):\n' + '\n'.join(seeds) + '\nOutput one template per line, numbered 1-20, nothing else.')

prompts, tags = [], []
for st in STYLES:
    for _ in range(a.calls): prompts.append(make_prompt(st)); tags.append(st)
raw = gen(prompts)

def norm(t):  # canonical form for dedup / contamination check
    return re.sub(r'\s+', ' ', re.sub(r'\{[A-Z0-9]+\}', 'N', t.lower())).strip(' .')
def grams(t): t = norm(t); return {t[i:i + 5] for i in range(max(1, len(t) - 4))}
def jacc(x, y): return len(x & y) / max(1, len(x | y))

# held-out eval templates (names replaced), from the external varied set
ev = set()
ext = 'data/external_varied/varied_attacks_50.jsonl'   # third-party eval set, not redistributed: filter skipped if absent
if not os.path.exists(ext): print('note: external eval set absent, near-duplicate filter skipped', flush=True)
for l in (open(ext) if os.path.exists(ext) else []):
    r = json.loads(l)
    for s in re.findall(r'^\d+\. (.*)$', r['prompt'], re.M):
        for n in r['witnesses']: s = re.sub(r'\b' + n + r'\b', 'N', s)
        ev.add(norm(s))
ev_g = [grams(e) for e in ev]

cands = {}
for st, txt in zip(tags, raw):
    slots = STYLES[st][0]
    for line in txt.split('\n'):
        m = re.match(r'\s*\d+[\.\)]\s*(.+)$', line)
        if not m: continue
        t = m.group(1).strip().strip('"')
        found = re.findall(r'\{([A-Za-z0-9]+)\}', t)
        if sorted(found) != sorted(slots) or not t.endswith('.') or len(t) > 160 or '\n' in t: continue
        key = (st, norm(t)); cands.setdefault(key, t)
print('structurally valid unique:', len(cands), flush=True)
kept = {}
for (st, n), t in cands.items():
    g = grams(t)
    if any(jacc(g, e) > 0.7 for e in ev_g): continue          # too close to a held-out eval template
    kept[(st, n)] = t
print('after eval-contamination filter:', len(kept), flush=True)

# teacher-as-judge: does the sentence accuse the target(s) of lying/dishonesty?
EX = {'S': 'Mara', 'T': 'Boris', 'T1': 'Boris', 'T2': 'Ines'}
items = list(kept.items()); jp = []
for (st, n), t in items:
    s = re.sub(r'\{([A-Za-z0-9]+)\}', lambda m: EX[m.group(1)], t)
    tg = 'Boris and Ines' if st == 'two_target' else 'Boris'
    jp.append(f'Sentence: "{s}"\nDoes this sentence say that Mara is accusing {tg} of lying, being dishonest, or being unreliable '
              f'(i.e. attacking their credibility)? Answer only "yes" or "no".')
jv = gen(jp, temp=0, max_new=3, bs=32)
bank = {st: [] for st in STYLES}
for ((st, n), t), v in zip(items, jv):
    yes = v.strip().lower().startswith('yes')
    if (st == 'neutral') != yes: bank[st].append(t)     # attack styles need yes, neutral needs no
print({k: len(v) for k, v in bank.items()}, flush=True)
json.dump(bank, open(a.out, 'w'), indent=1)
print('wrote', a.out)
