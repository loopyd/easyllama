#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
dest=cache/models/atomic-deepseek
mkdir -p "$dest"
export HF_HOME="${HF_HOME:-$PWD/cache/atomic-hf}"
hf download AtomicChat/DeepSeek-V4.1-Flash-1214-Uncensored-GSQ-RCO-GGUF \
    --revision e16033bb865f15aa492b7ab4a8d97c23ed5d88a3 \
    --include '*-IQ1_M-*-of-00007.gguf' --local-dir "$dest" --max-workers 4
manifest="$PWD/config/deepseek.sha256"
(cd "$dest" && sha256sum --check "$manifest")
