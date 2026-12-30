"""Running LLM on the GPU (vLLM + LoRA adapter, greedy decoding).

Two passes (see run.py):
  1. whole document        -> one generation per prompt
  2. chunked retry         -> only for prompts whose pass-1 graph failed validation: the statements are split into chunks of CHUNK_SIZE,
                              each chunk gets the header and the final question back, and the chunk outputs are concatenated.
Every finished batch is written to a checkpoint file, so a killed run resumes where it stopped (just run the same command again).
"""
import json, os, re, subprocess, sys

INSTRUCTION = ('Extract the attack graph from the puzzle below. For each witness statement, in the order given, output one line: '
               '"Speaker>Target" if the speaker accuses the named witness of lying or dishonesty (the rule phrase from the header, when one is given); '
               'if the speaker accuses several witnesses, separate the targets with commas ("Speaker>Target1,Target2"); otherwise output "Speaker=CLAIM". '
               'Then output "ASSERTERS: ..." listing the witnesses whose statement is exactly the claim asked about in the final question '
               '("-" if the question asks which witnesses can be believed).\n\n')

CHUNK_SIZE = 80       # statements per chunk in the retry pass
CHUNK_MIN = 60        # documents with at most this many statements are never chunked
TOKENS_PER_LINE = 11  # generation budget: 11 tokens per statement + 40; the model stops by itself at the end of its answer


def split_into_chunks(prompt):
    """[chunk_prompt, ...] for a long document, or None if it is short or has no header/facts/question structure."""
    blocks = [b for b in re.split(r'\n\s*\n', prompt.strip()) if b.strip()]
    if len(blocks) < 3:
        return None
    header, question, middle = blocks[0], blocks[-1], blocks[1:-1]
    lines = [l for b in middle for l in b.split('\n') if l.strip()]
    if len(lines) > CHUNK_MIN:
        units, joiner = lines, '\n'
    else:   # one-paragraph prose layout: split into sentences
        sentences = re.split(r'(?<=[.!?])(?<!\b\d\.)(?<!\b\d\d\.)(?<!\b\d\d\d\.)\s+', ' '.join(lines))
        units, joiner = [s.strip() for s in sentences if s.strip()], ' '
        if len(units) <= CHUNK_MIN:
            return None
    return [header + '\n\n' + joiner.join(units[i:i + CHUNK_SIZE]) + '\n\n' + question for i in range(0, len(units), CHUNK_SIZE)]


def merge_chunk_outputs(outputs):
    """Concatenate the statement lines of all chunks; merge the ASSERTERS lines into one."""
    lines, asserters = [], []
    for out in outputs:
        for line in out.split('\n'):
            m = re.match(r'\s*ASSERTERS:[ \t]*(.*)$', line)
            if m:
                asserters += [x.strip() for x in m.group(1).split(',') if x.strip() and x.strip() != '-' and x.strip() not in asserters]
            elif line.strip():
                lines.append(line)
    return '\n'.join(lines) + '\nASSERTERS: ' + (', '.join(dict.fromkeys(asserters)) if asserters else '-')


def token_budget(text, n_statements=0):
    """Upper bound on the answer length: one line per statement (count the text's lines and sentences too, for layouts without a statement list)."""
    n = max(n_statements, sum(1 for l in text.split('\n') if l.strip()), len(re.findall(r'[.!?](?:\s|$)', text)), 1)
    return int(n * TOKENS_PER_LINE + 40)


class LLMGenerator:
    def __init__(self, base_model, adapter, vllm_python, work_dir, batch=32):
        from transformers import AutoTokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(base_model, padding_side='left')
        self.base, self.adapter, self.python, self.batch = base_model, adapter, vllm_python, batch
        self.ckpt = os.path.join(work_dir, 'llm_checkpoint.jsonl')   # shared by both passes; keys are unique per (item, prompt, chunk)
        self.jobs_file = os.path.join(work_dir, 'llm_jobs.jsonl')

    def generate(self, jobs):
        """jobs: [(key, prompt_text, max_new_tokens)] -> {key: output_text}. Resumes from the checkpoint."""
        with open(self.jobs_file, 'w') as f:
            for key, prompt, max_new in jobs:
                text = self.tokenizer.apply_chat_template([{'role': 'user', 'content': INSTRUCTION + prompt}], tokenize=False,
                                                          add_generation_prompt=True, enable_thinking=False)
                f.write(json.dumps({'key': key, 'prompt': text, 'max_new': max_new}) + '\n')
        worker = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'vllm_worker.py')
        done = subprocess.run([self.python, '-I', worker, '--jobs', self.jobs_file, '--ckpt', self.ckpt, '--base', self.base,
                               '--adapter', self.adapter, '--chunk', str(self.batch)])
        if done.returncode:
            sys.exit(f'vLLM worker failed ({done.returncode}); run the same command again to resume from {self.ckpt}')
        results = {}
        for line in open(self.ckpt):
            try:
                d = json.loads(line); results[d['key']] = d['out'].strip()
            except Exception:
                pass   # half-written last line of a killed run
        return {key: results[key] for key, _, _ in jobs}
