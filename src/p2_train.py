"""LoRA-train P2 document parser on Qwen3-1.7B. python -I src/p2_train.py [--out models/p2] [--epochs 1] [--tok_budget 24000]
Length-bucketed batches under a token budget; loss only on the answer tokens."""
import json, random, time, argparse, math, os, sys
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model

ap = argparse.ArgumentParser()
ap.add_argument('--model', default='Qwen/Qwen3-1.7B'); ap.add_argument('--data', default='data/p2')
ap.add_argument('--out', default='models/p2'); ap.add_argument('--epochs', type=int, default=1)
ap.add_argument('--tok_budget', type=int, default=24000); ap.add_argument('--lr', type=float, default=2e-4)
ap.add_argument('--r', type=int, default=32); ap.add_argument('--seed', type=int, default=0)
a = ap.parse_args()
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from provenance import check_paths; check_paths(a.data)
random.seed(a.seed); torch.manual_seed(a.seed)

tok = AutoTokenizer.from_pretrained(a.model)
model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, device_map='cuda')
model.gradient_checkpointing_enable(); model.enable_input_require_grads()
model = get_peft_model(model, LoraConfig(r=a.r, lora_alpha=2 * a.r, lora_dropout=0.05, task_type='CAUSAL_LM',
                       target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj']))
base = sum(p.numel() for n, p in model.named_parameters() if 'lora_' not in n)
lora = sum(p.numel() for n, p in model.named_parameters() if 'lora_' in n)
print(f'base={base/1e9:.3f}B lora={lora/1e6:.1f}M total={(base+lora)/1e9:.3f}B', flush=True)

def encode(e):
    p = tok.apply_chat_template([{'role': 'user', 'content': e['prompt']}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    pi = tok(p, add_special_tokens=False)['input_ids']
    ai = tok(e['target'] + '<|im_end|>', add_special_tokens=False)['input_ids']
    return pi + ai, [-100] * len(pi) + ai

data = [encode(json.loads(l)) for l in open(f'{a.data}/train.jsonl')]
print('docs', len(data), 'max_len', max(len(x[0]) for x in data), 'mean_len', sum(len(x[0]) for x in data) / len(data), flush=True)

def batches():
    idx = sorted(range(len(data)), key=lambda i: len(data[i][0]) + random.random() * 40)   # near-sorted, with jitter
    out, cur, mx = [], [], 0
    for i in idx:
        L = len(data[i][0])
        if cur and max(mx, L) * (len(cur) + 1) > a.tok_budget: out.append(cur); cur, mx = [], 0
        cur.append(i); mx = max(mx, L)
    if cur: out.append(cur)
    random.shuffle(out); return out

nb = len(batches()); total = nb * a.epochs
params = [p for p in model.parameters() if p.requires_grad]
opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0, betas=(0.9, 0.99))
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / 20) * max(0.0, 0.5 * (1 + math.cos(math.pi * s / total))))
model.train(); step = 0; t0 = time.time(); ema = None
os.makedirs(a.out, exist_ok=True)   # reproducibility logs (additive: no effect on training): args + per-step raw loss / lr / grad norm
json.dump(dict(args=vars(a), argv=sys.argv, torch=torch.__version__), open(f'{a.out}/train_args.json', 'w'), indent=1)
steplog = open(f'{a.out}/train_steps.csv', 'w'); steplog.write('step,loss,loss_ema,lr,grad_norm,max_len,batch_size,elapsed_s\n')
for ep in range(a.epochs):
    for b in batches():
        batch = [data[i] for i in b]; L = max(len(x[0]) for x in batch)
        ids = torch.tensor([x[0] + [tok.pad_token_id] * (L - len(x[0])) for x in batch], device='cuda')
        lab = torch.tensor([x[1] + [-100] * (L - len(x[1])) for x in batch], device='cuda')
        att = torch.tensor([[1] * len(x[0]) + [0] * (L - len(x[0])) for x in batch], device='cuda')
        loss = model(input_ids=ids, attention_mask=att, labels=lab).loss
        loss.backward(); gn = torch.nn.utils.clip_grad_norm_(params, 1.0); lr_now = sched.get_last_lr()[0]
        opt.step(); sched.step(); opt.zero_grad(set_to_none=True); step += 1
        ema = loss.item() if ema is None else 0.95 * ema + 0.05 * loss.item()
        steplog.write(f'{step},{loss.item():.6g},{ema:.6g},{lr_now:.6g},{float(gn):.6g},{L},{len(batch)},{time.time()-t0:.1f}\n')
        if step % 20 == 0: steplog.flush()
        if step % 20 == 0 or step == total:
            print(f'step {step}/{total} loss_ema={ema:.5f} L={L} bs={len(batch)} t={time.time()-t0:.0f}s', flush=True)
model.save_pretrained(a.out); tok.save_pretrained(a.out)
print('saved', a.out, f'time={time.time()-t0:.0f}s', flush=True)
