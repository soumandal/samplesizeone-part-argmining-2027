"""The frozen PART pipeline: LLM graph extractor + REGEX parser -> validity checks -> vote -> grounded solver.

    python run.py --in items.jsonl --out_dir results/my_run                 # generate with vLLM (resumable)
    python run.py --in items.jsonl --out_dir results/my_run --from_raw raw.jsonl   # re-score saved LLM outputs, no GPU

Input rows need `id`, `binary_prompt`, `multi_label_prompt`. Labels, if present in the file, are NEVER read.
Output (in --out_dir): preds.jsonl {id, binary, multi_label}; audit.jsonl (why each item was decided as it was); llm_raw.jsonl (the LLM text used).

Steps
  1. read both prompts of every item            (document.py)
  2. REGEX graphs from the regex parser             (regex_parser.py, candidates.py)
  3. LLM pass 1: whole document through the model   (generate.py), parse + ground names -> candidate   (llm_extractor.py)
  4. LLM pass 2: items whose LLM answer is invalid or inconsistent between the two prompts are re-generated in chunks of 80 statements
  5. vote between the valid candidates and solve  (vote.py)
"""
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from document import read_prompt
from candidates import regex_candidate
from llm_extractor import llm_candidate
from vote import vote
import generate

ap = argparse.ArgumentParser()
ap.add_argument('--in', dest='inp', required=True)
ap.add_argument('--out_dir', required=True)
ap.add_argument('--adapter', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'models', 'p2v4_4b'), help='LLM LoRA adapter directory')
ap.add_argument('--base', default='Qwen/Qwen3-4B-Instruct-2507', help='base model of the adapter')
ap.add_argument('--vllm_python', default=os.path.expanduser('~/vllm_env/bin/python'))
ap.add_argument('--batch', type=int, default=32, help='generations per checkpoint write')
ap.add_argument('--no_retry', action='store_true', help='skip pass 2 (chunked retry)')
ap.add_argument("--from_raw", default=None, help="saved LLM outputs (llm_raw.jsonl of an earlier run): no generation, no retry")
ap.add_argument('--limit', type=int, default=0)
args = ap.parse_args()

os.makedirs(args.out_dir, exist_ok=True)
rows = [json.loads(l) for l in open(args.inp, encoding='utf-8')]
if args.limit:
    rows = rows[:args.limit]
prompts = [(r['binary_prompt'], r['multi_label_prompt']) for r in rows]
docs = [(read_prompt(b), read_prompt(m)) for b, m in prompts]
print(f'{len(rows)} items', flush=True)

# ---- REGEX: one graph per prompt, no model needed
regex = {(i, j): regex_candidate(docs[i][j], prompts[i][j]) for i in range(len(rows)) for j in (0, 1)}

# ---- LLM outputs: (item, prompt 0=binary / 1=multi-label) -> text
if args.from_raw:
    saved = {json.loads(l)['id']: json.loads(l) for l in open(args.from_raw, encoding='utf-8')}
    # llm_raw.jsonl of this pipeline has key 'llm'; raw files of the older research code call it 'p2'
    llm_text = {(i, j): (saved[r['id']].get('llm') or saved[r['id']]['p2'])[j] for i, r in enumerate(rows) for j in (0, 1)}
else:
    gen = generate.LLMGenerator(args.base, args.adapter, args.vllm_python, args.out_dir, args.batch)
    # pass 1: whole document
    jobs = [(f'{i}|{j}|whole', prompts[i][j], generate.token_budget(docs[i][j]['body'], len(docs[i][j]['statements'])))
            for i in range(len(rows)) for j in (0, 1)]
    done = gen.generate(jobs)
    llm_text = {(i, j): done[f'{i}|{j}|whole'] for i in range(len(rows)) for j in (0, 1)}

llm = {k: llm_candidate(docs[k[0]][k[1]], text) for k, text in llm_text.items()}

# ---- pass 2: chunked retry for items whose LLM answer looks unreliable
# A whole-document output can pass every validity check and still be wrong (e.g. one statement dropped and one invented), so besides an invalid graph
# we also retry when the two prompts of the same document gave two different graphs. Both prompts of the item are retried together.
def looks_unreliable(i):
    b, m = llm[(i, 0)], llm[(i, 1)]
    return bool(b['bad'] or m['bad'] or (b['edges'], b['nodes']) != (m['edges'], m['nodes']))


retried = set()
if not args.from_raw and not args.no_retry:
    jobs, chunked = [], {}
    for i in range(len(rows)):
        if looks_unreliable(i):
            for j in (0, 1):
                pieces = generate.split_into_chunks(prompts[i][j])
                if pieces:
                    chunked[(i, j)] = len(pieces)
                    jobs += [(f'{i}|{j}|{c}', piece, generate.token_budget(piece)) for c, piece in enumerate(pieces)]
    print(f'retry: {len(chunked)} prompts, {len(jobs)} chunk generations', flush=True)
    if jobs:
        done = gen.generate(jobs)
        for (i, j), n in chunked.items():
            llm_text[(i, j)] = generate.merge_chunk_outputs([done[f'{i}|{j}|{c}'] for c in range(n)])
            llm[(i, j)] = llm_candidate(docs[i][j], llm_text[(i, j)])
            retried.add((i, j))

# ---- vote and write
with open(os.path.join(args.out_dir, 'preds.jsonl'), 'w', encoding='utf-8') as fp, \
     open(os.path.join(args.out_dir, 'audit.jsonl'), 'w', encoding='utf-8') as fa, \
     open(os.path.join(args.out_dir, 'llm_raw.jsonl'), 'w', encoding='utf-8') as fr:
    for i, r in enumerate(rows):
        binary_cands = {'LLM': llm[(i, 0)], 'REGEX': regex[(i, 0)]}
        multi_cands = {'LLM': llm[(i, 1)], 'REGEX': regex[(i, 1)]}
        binary, believed, info = vote(binary_cands, multi_cands, docs[i][0])
        info.update(id=r['id'], retried=[j for j in (0, 1) if (i, j) in retried])
        fp.write(json.dumps({'id': r['id'], 'binary': binary, 'multi_label': believed}, ensure_ascii=False) + '\n')
        fa.write(json.dumps(info, ensure_ascii=False) + '\n')
        fr.write(json.dumps({'id': r['id'], 'llm': [llm_text[(i, 0)], llm_text[(i, 1)]]}, ensure_ascii=False) + '\n')
print('done ->', args.out_dir)
