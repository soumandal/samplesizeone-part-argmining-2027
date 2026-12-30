# SampleSizeOne at PART 2027: The Model Reads, a Solver Decides

Code for our system in the PART 2027 shared task on parameterized argumentative reasoning (ArgMining 2027).

- Model: https://huggingface.co/soumandal/part2027-p2-qwen3-4b-lora-v4.0
- Training data and templates: https://huggingface.co/datasets/soumandal/part2027-attack-graph-train
- Task data: https://huggingface.co/datasets/michiel/argpart

## Idea

A language model only **reads** the puzzle and writes its attack graph; an exact grounded-semantics solver **decides** who is believed.

![Pipeline: dual extraction by a regex parser and the fine-tuned model, label-free validity checks and a weighted vote, then an exact grounded-semantics solver](figures/pipeline.png)

## Official results

| Set | Binary macro-F1 | Binary acc. | Multi-label strict | Multi-label mean F1 |
|---|---|---|---|---|
| Test 1 | 1.000 | 1.000 | 1.000 | 1.000 |
| Test 2 | 1.000 | 1.000 | 1.000 | 1.000 |
| Test 3 | 0.967 | 0.975 | 0.934 | 0.982 |

## Layout

| Path | Contents |
|---|---|
| `download_assets.sh` | downloads adapter, base model and data |
| `run_submission.sh`, `make_submission.py` | run the three test sets, merge and score |
| `frozen_pipeline/run.py` | inference entry point |
| `frozen_pipeline/document.py` | splits a prompt into rule, statements, query, witnesses |
| `frozen_pipeline/regex_parser.py` | parser for the standard template |
| `frozen_pipeline/llm_extractor.py` | model output to graph, name grounding |
| `frozen_pipeline/candidates.py` | label-free validity checks |
| `frozen_pipeline/generate.py`, `vllm_worker.py` | prompt, resumable vLLM generation, chunked retry |
| `frozen_pipeline/vote.py` | weighted vote and solver |
| `frozen_pipeline/score.py` | scores predictions against a labeled file |
| `src/p2_train.py` | LoRA training |
| `src/*_data.py`, `src/gen*.py`, `src/render.py`, `src/solver.py` | training data builders |
| `src/phrasing_teacher.py` | writes the templates with Qwen2.5-7B-Instruct |
| `data/phrasings/templates.json` | the templates used for v4.0 |
| `reproduce_data.sh` | regenerates the training file |

Some generators (`gen2.py`, `gen3.py`, `gen_eval4.py`) were written as evaluation suites. They are included because the training generators import vocabulary, templates and helpers from them.

## Quick start

```bash
unzip samplesizeone-part2027.zip && cd samplesizeone-part2027
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python3 -m venv ~/vllm_env && ~/vllm_env/bin/pip install -r requirements-vllm.txt
bash download_assets.sh      # adapter, base model, test data
bash run_submission.sh       # predict, merge, score
```

(If you cloned the repository instead of unpacking the zip, start at the second line.)

## Requirements

- Linux and Python 3.10.
- An NVIDIA GPU. We ran on one A100 80GB and have not tested smaller cards. vLLM takes 80% of GPU memory (`--gpu_util` in `frozen_pipeline/vllm_worker.py`).
- About 10 GB of disk for the model files, plus the two Python environments (several GB each).
- vLLM goes in its own virtual environment. The default location is `~/vllm_env`; use `--vllm_python` for another one.

## Downloading the assets

Everything is public on Hugging Face. No account or token is needed. `download_assets.sh` fetches:

| Asset | Repository | Saved to |
|---|---|---|
| LoRA adapter v4.0 (about 270 MB) | [soumandal/part2027-p2-qwen3-4b-lora-v4.0](https://huggingface.co/soumandal/part2027-p2-qwen3-4b-lora-v4.0) | `models/p2v4_4b/` |
| Base model (about 8 GB) | [Qwen/Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) | Hugging Face cache |
| Task data | [michiel/argpart](https://huggingface.co/datasets/michiel/argpart) | `data/argpart/` |

The script pins the adapter and data revisions. The training file is only needed for training (see below).

To get only the adapter:

```bash
hf download soumandal/part2027-p2-qwen3-4b-lora-v4.0 --local-dir models/p2v4_4b
```

## Running the submission pipeline

Run every command from the repository root, with the environment from `requirements.txt` active.

`bash run_submission.sh` runs test sets 1, 2 and 3, writes `results/submission/samplesizeone_1.jsonl` (3,000 rows) and prints the scores. Our submitted run took about 2.7 hours on one A100 80GB. Expected scores are in the table above.

To run on your own file:

```bash
export VLLM_USE_FLASHINFER_SAMPLER=0   # needed on our machine
python3 -I frozen_pipeline/run.py --in test.jsonl --out_dir results/run1
```

Input rows need `id`, `binary_prompt`, `multi_label_prompt`. Labels are never read.

| Output | Contents |
|---|---|
| `preds.jsonl` | `id`, `binary`, `multi_label` |
| `audit.jsonl` | why each item was decided as it was |
| `llm_raw.jsonl` | the model text used |

- A stopped run resumes if you run the same command again.
- `--limit 10` runs only the first 10 rows, a quick check of the installation.
- `--from_raw results/run1/llm_raw.jsonl` re-runs the symbolic part without a GPU.
- `--no_retry` turns off the chunked retry.

Score with `python3 -I frozen_pipeline/score.py results/run1/preds.jsonl labeled.jsonl`.

## Troubleshooting

- `vLLM worker failed`: the vLLM error is printed above this line. Check that `~/vllm_env/bin/python` exists, then run the same command again.
- Out of GPU memory: make sure no other process is using the GPU.
- `ModuleNotFoundError`: activate the environment first. The commands use `python3 -I`, which ignores packages installed with `pip install --user`.

## Training

### 1. Get the data

Either download the published file:

```bash
hf download soumandal/part2027-attack-graph-train --repo-type dataset --include 'data/train.jsonl' --local-dir hf_data
mkdir -p data/p2v4 && cp hf_data/data/train.jsonl data/p2v4/
```

or regenerate it (CPU only):

```bash
hf download michiel/argpart --repo-type dataset --local-dir data/argpart
bash reproduce_data.sh
```

Regeneration gives a byte-identical file (SHA-256 `593d791b71428db0dd790c0fe1dcc9b56a05f9e289c2b777a0ca575a58c34594`).

### 2. Train

```bash
python3 -I src/p2_train.py --model Qwen/Qwen3-4B-Instruct-2507 --data data/p2v4 --out models/p2v4_4b --tok_budget 16000
```

One epoch, 1,966 steps, about 3.2 hours on one A100 80GB. LoRA r=32, alpha 64; AdamW lr 2e-4; seed 0. Training in bf16 is not bit-deterministic, so a retrained adapter will be close to the published one, not identical.

### Templates

The shipped templates are the ones used. To write a new set (GPU):

```bash
python3 -I src/phrasing_teacher.py --out data/phrasings/templates_new.json
```

The original run also dropped candidates that were near-duplicates of a third-party evaluation set. That set is not redistributed here, so the filter is skipped.

## License

Code is released under the Apache License 2.0 (see `LICENSE`). Copyright 2026 Soumil Mandal. The training data on Hugging Face is licensed separately (CC BY-SA 4.0).

## Citation

```bibtex
@inproceedings{mandal-2027-part,
  title     = {SampleSizeOne at {PART} 2027: The Model Reads, a Solver Decides},
  author    = {Mandal, Soumil},
  booktitle = {Proceedings of the 14th Workshop on Argument Mining (ArgMining 2027)},
  year      = {2027},
  publisher = {Association for Computational Linguistics}
}
```
