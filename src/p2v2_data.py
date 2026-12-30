"""P2 v2 training data = P2 v1 docs (organizer train + our synthetic PART-format puzzles) re-prompted with a UNIFIED instruction
+ phrasing-generator puzzles (varied statements, multi-target). Output format unchanged: one line per statement in order
'Speaker>T1,T2' (attack; several targets comma-separated) or 'Speaker=CLAIM', then 'ASSERTERS: ...'.
Sources: data/p2 (ours, from organizer train + gen), data/phrasings (ours). Never reads eval-only data (see PROVENANCE.md).
python -I src/p2v2_data.py [outdir=data/p2v2]"""
import json, sys, os, random
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from provenance import check_paths
import p2_data

INSTR2 = ('Extract the attack graph from the puzzle below. For each witness statement, in the order given, output one line: '
          '"Speaker>Target" if the speaker accuses the named witness of lying or dishonesty (the rule phrase from the header, when one is given); '
          'if the speaker accuses several witnesses, separate the targets with commas ("Speaker>Target1,Target2"); otherwise output "Speaker=CLAIM". '
          'Then output "ASSERTERS: ..." listing the witnesses whose statement is exactly the claim asked about in the final question '
          '("-" if the question asks which witnesses can be believed).\n\n')
def doc_prompt2(p): return INSTR2 + p
OLD = p2_data.INSTR

def main(out='data/p2v2'):
    os.makedirs(out, exist_ok=True); fs = ['data/p2/train.jsonl', 'data/p2/dev.jsonl', 'data/phrasings/train.jsonl', 'data/phrasings/dev.jsonl']; check_paths(*fs)
    rng = random.Random(0); train, dev_part, dev_phr = [], [], []
    for f, dst in ((fs[0], train), (fs[1], dev_part)):
        for l in open(f):
            e = json.loads(l); assert e['prompt'].startswith(OLD)
            dst.append(dict(prompt=INSTR2 + e['prompt'][len(OLD):], target=e['target'], kind=e['kind'], n=e['n']))
    def phr(f, dst):
        for l in open(f):
            r = json.loads(l)
            lines = [f"{s['speaker']}>{','.join(s['targets'])}" if s['kind'] == 'attack' else f"{s['speaker']}=CLAIM" for s in r['statements']]
            lines.append(f"ASSERTERS: {r['claim_speaker']}")
            dst.append(dict(prompt=doc_prompt2(r['prompt']), target='\n'.join(lines), kind='phrasing', n=r['n_witnesses']))
    phr(fs[2], train); phr(fs[3], dev_phr); rng.shuffle(train)
    for name, d in (('train', train), ('dev_part', dev_part), ('dev_phr', dev_phr)):
        with open(f'{out}/{name}.jsonl', 'w') as f:
            for e in d: f.write(json.dumps(e) + '\n')
    from collections import Counter
    print('train', len(train), Counter(e['kind'] for e in train), 'dev_part', len(dev_part), 'dev_phr', len(dev_phr))
if __name__ == '__main__': main(*sys.argv[1:2])
