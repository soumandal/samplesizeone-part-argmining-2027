"""vLLM generation worker (runs in the separate vllm venv, started by generate.py).
jobs file: jsonl {key, prompt (already chat-templated), max_new}. Results are APPENDED to the checkpoint file after every chunk (fsync), keyed by `key`;
keys already present are skipped, so a killed run resumes from the last finished chunk."""
import json, sys, os, argparse
ap = argparse.ArgumentParser()
ap.add_argument('--jobs', required=True); ap.add_argument('--ckpt', required=True); ap.add_argument('--base', required=True); ap.add_argument('--adapter', required=True)
ap.add_argument('--chunk', type=int, default=64); ap.add_argument('--gpu_util', type=float, default=0.80); ap.add_argument('--max_seqs', type=int, default=32)
a = ap.parse_args()
jobs = [json.loads(l) for l in open(a.jobs)]
done = set()
if os.path.exists(a.ckpt):
    for l in open(a.ckpt):
        try: done.add(json.loads(l)['key'])
        except Exception: pass   # truncated last line from a kill
todo = [j for j in jobs if j['key'] not in done]
print(f'vllm worker: {len(jobs)} jobs, {len(done)} already done, {len(todo)} to go', flush=True)
if not todo: sys.exit(0)
from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest
llm = LLM(a.base, dtype='bfloat16', enable_lora=True, max_lora_rank=64, gpu_memory_utilization=a.gpu_util, max_num_seqs=a.max_seqs, enable_prefix_caching=True,
          max_model_len=min(32768, max(len(j['prompt']) // 2 + j['max_new'] for j in todo) + 512))
lora = LoRARequest('llm', 1, os.path.abspath(a.adapter))
todo.sort(key=lambda j: len(j['prompt']))
n = len(done)
for s in range(0, len(todo), a.chunk):
    ch = todo[s:s + a.chunk]
    outs = llm.generate([j['prompt'] for j in ch], [SamplingParams(temperature=0, max_tokens=j['max_new']) for j in ch], lora_request=lora, use_tqdm=False)
    with open(a.ckpt, 'a') as f:
        for j, o in zip(ch, outs): f.write(json.dumps({'key': j['key'], 'out': o.outputs[0].text}) + '\n')
        f.flush(); os.fsync(f.fileno())
    n += len(ch); print(f'  LLM {n}/{len(jobs)}', flush=True)
