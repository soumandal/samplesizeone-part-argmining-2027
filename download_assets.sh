#!/bin/bash
# Downloads everything inference needs from Hugging Face. All repositories are public: no account or token is required.
#   models/p2v4_4b/   our LoRA adapter (v4.0, about 270 MB), the one used for the submission
#   data/argpart/     the PART 2027 task data, including test sets 1-3
#   Hugging Face cache: the base model Qwen/Qwen3-4B-Instruct-2507 (about 8 GB)
set -euo pipefail
cd "$(dirname "$0")"
hf download soumandal/part2027-p2-qwen3-4b-lora-v4.0 --revision 9d71da07d592b7384f8b16a282afa7811eb0576c --local-dir models/p2v4_4b
hf download michiel/argpart --repo-type dataset --revision 7bb3138ec839c9cfda7b633b51415380a7994eb6 --local-dir data/argpart
hf download Qwen/Qwen3-4B-Instruct-2507
