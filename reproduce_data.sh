#!/bin/bash
# Regenerates data/p2v4/train.jsonl (the 24,700 training documents) from the organizer data and the shipped templates. CPU only.
# Needs data/argpart/data/{train,sample_test}.jsonl (from https://huggingface.co/datasets/michiel/argpart).
set -euo pipefail
cd "$(dirname "$0")"
python3 -I src/phrasing_gen.py data/phrasings 3000 300 0
python3 -I src/p2_data.py data/p2
python3 -I src/p2v2_data.py
python3 -I src/gen4.py data/p2v3_gen 5000 0
python3 -I src/p2v3_data.py
python3 -I src/gen5.py data/p2v4_gen 6000 0
python3 -I src/p2v4_data.py
sha256sum data/p2v4/train.jsonl   # published: 593d791b71428db0dd790c0fe1dcc9b56a05f9e289c2b777a0ca575a58c34594
