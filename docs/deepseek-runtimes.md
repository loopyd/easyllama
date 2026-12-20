# DeepSeek V4.1 Flash 1214 runtime trials

Tested 2026-12-19 on an RTX 5090, i9-13900K and 128 GB RAM, using the
[AtomicChat uncensored IQ1_M shards](https://huggingface.co/AtomicChat/DeepSeek-V4.1-Flash-1214-Uncensored-GSQ-RCO-GGUF/tree/e16033bb865f15aa492b7ab4a8d97c23ed5d88a3)
on LIBRARY (NTFS-3G). The stack budget is 96 GB. No model edits or extra LoRA.
Both engines allocated a 1,048,576-token window. These short requests measure
interactive generation. They do not test long-context recall or throughput.

## Method

The baseline is EasyLlama's llama.cpp b13146 direct I/O configuration with 32 CPU
expert layers. The comparison used the [Abyss v1.3.282 CUDA release](https://github.com/zephel01/Abyss/releases/tag/v1.3.282)
in a network-isolated container limited to 94 GB, no swap, 24 logical CPUs and
one GPU. The packer read all seven shards using `tools/iq_pack.py --compat-bf16`.
It converted 88 small tensors to BF16 and left the expert and Engram data in the
original GGUFs. This can change rounding. The engine allocated 3.14 GB for attention.
The [Abyss-specific 1214 DSpark draft](https://huggingface.co/Lucebox/DeepSeek-V4.1-Flash-1214-ROCMFP-GGUF/tree/8b218357ba980f6f20a235683ab4084b402a58a3)
uses a different layout from AtomicChat's llama.cpp draft.

The first two Abyss runs used the CPU lane, eight disk readers, prefill auto, DSpark
chain threshold 0.6 and no tail skipping or routing bias. Each first answered
37 × 12, then ran the prompts below in order, greedy, thinking disabled, 96 tokens
each. The earlier llama.cpp run used the same four prompts without the arithmetic
warmup. Native timing conventions differ slightly. Compare total response time
alongside each engine's decode rate. Hardware cache state was not reset.

1. Explain why tides vary between neighboring ports, using a numerical example.
2. Write a Python function that merges two sorted generators lazily, with tests.
3. Write a scene in which an apprentice watchmaker finds a hidden message in a brass clock.
4. Describe the history of bridge construction in three stages with examples.

## Measurements

Decode rates in tokens/s. The combined rate uses total tokens divided by summed
decode time. The four-response time includes prompt evaluation and generation,
excluding model startup and the separate arithmetic check.

| Engine | Tides | Python | Story | Bridges | Combined | Four responses |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| llama.cpp direct I/O, prior run | 17.65 | 17.53 | 17.42 | 16.67 | 17.31 | 24.48 s |
| llama.cpp direct I/O, restored endpoint | 15.93 | 16.13 | 15.88 | 15.82 | 15.94 | 26.69 s |
| Abyss direct, 68 GiB RAM tier | 8.99 | 9.81 | 12.17 | 17.14 | 11.31 | 44.18 s |
| Abyss buffered, 74 GiB RAM tier | 9.83 | 11.43 | 13.79 | 18.93 | 12.72 | 39.17 s |

Abyss reported ready after 103 and 108 seconds. Both runs answered 444.
The larger cache and buffered reads were tested together, so this comparison
cannot isolate their individual effects. DSpark acceptance was 81.4% and 84.0%.
The engine reported 28.17 and 20.77 GB of expert reads respectively across
all five requests. The buffered run spent 28.55–80.39 ms per generated token
waiting for storage. A single fast answer does not predict mixed-prompt throughput.

The [upstream speed reports](https://github.com/zephel01/Abyss/blob/v1.3.282/docs/deepseek41/README.md)
use different storage, hardware, prompts and routing settings. Expert skipping
and routing bias can change answers. The table above excludes both.

## Compatibility checks

- [FreeToken v0.2.5](https://github.com/FlashML-org/FreeToken/releases/tag/v0.2.5)
  parsed the model as deepseek41. Its GGUF reader exposed 120 routed tensors with
  114,555,617,280 bytes. The [offload implementation](https://github.com/FlashML-org/FreeToken/blob/74060703679d958bd426499e2527accf44992043/python/freetoken/models/gguf/experts.py)
  allocates host banks for every layer. That exceeds the entire budget before the
  rest of the model. No full allocation or inference was attempted.
- [vLLM's GGUF adapter](https://github.com/vllm-project/vllm-gguf-plugin/blob/497542d12327a67f806345438238ea702cadd824/vllm_gguf_plugin/weights_adapter/transformers.py)
  failed its isolated name-map check against the [official config](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/main/config.json)
  with `Unknown gguf model_type: deepseek_v41`. This was a plugin preflight,
  not a full server run. The [native recipe](https://github.com/vllm-project/vllm/blob/main/recipes/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml)
  uses a different checkpoint format.

## Storage and expert skipping

I copied shards 4–7 to a temporary directory on PROJECTS (ext4) and checked
their hashes. Shards 1–3, including the Engram table, stayed on LIBRARY. The
Abyss pack referenced the same filenames through read-only mounts. Both trials
used buffered reads and a 74 GiB expert tier. These are different NVMe devices.
The measurements include the effects of drive, filesystem, cache state and
background activity. Basalt conversion was running on LIBRARY at the time.

| Abyss configuration | Ready | Tides | Python | Story | Bridges | Combined | Four responses |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| PROJECTS experts, full routing | 39.0 s | 20.57 | 24.03 | 23.46 | 28.84 | 23.88 | 20.18 s |
| PROJECTS experts, full routing repeat | 43.2 s | 21.29 | 26.64 | 23.13 | 26.55 | 24.18 | 19.83 s |
| PROJECTS experts, disk-only skip | 39.1 s | 25.23 | 26.96 | 26.14 | 32.94 | 27.52 | 17.35 s |

Full routing set both `STRATA_GLM_TAIL_SKIP` and `STRATA_GLM_TAIL_SKIP_DISK`
to zero. Setting them to 4 and 1 respectively lets the engine drop the fifth
and sixth experts when they are only on disk. This raised combined decode by
15%. All four outputs diverged after 61, 66, 25 and 43 common tokens. Even
full routing diverged between drives on three prompts, so these differences
alone cannot establish a quality penalty from skipping.

All three ext4 runs passed 12/12 short checks after normalizing case, whitespace and
terminal periods. These covered arithmetic, a prime, geography, a chemical
symbol, Python slicing, hexadecimal conversion, word selection, reversal,
logic and sorting. Eleven followed the timed prompts. This is a smoke test,
too small to establish quality parity. Prefer full routing. Allow about 113 GiB
of additional fast storage for the four copies. The 39–43 s startup measures
engine readiness with staged files, excluding the one-time copy and hash check.

## Atomic Engine with the AtomicChat draft

[Core v0.26.7](https://github.com/AtomicBot-ai/atomic-chat-core/releases/tag/v0.26.7)
served [Maya atomic-v0.1.66-r8](https://github.com/AtomicBot-ai/atomic-engine/releases/tag/atomic-v0.1.66-r8)
with the seven original shards, the AtomicChat 1214 DSpark GGUF (SHA-256
`d469e2c3f121d89beeb6967e9c4e487372a7d96654bcb6c5c3e7304d2322cb6c`),
`--dspark --ctx-size 1048576` and vision disabled. The public loopback API
reported 96 completion tokens per timed prompt. The streaming estimate uses
380 tokens over the sum of intervals from first content to response end.
It differs from native decoder timing. Ready time starts at the API probe.
Peak memory includes cgroup file cache.

| Expert storage | Ready | Streaming estimate (tokens/s) | Four responses | Peak GB |
| --- | ---: | ---: | ---: | ---: |
| LIBRARY, default | 92 s | 6.99 | 68.29 s | 61.60 |
| PROJECTS, default | 33 s | 10.95 | 41.42 s | 76.36 |
| PROJECTS, 68 GB LRU preload | 111 s | 16.61 | 37.12 s | 94.00 |

All three passed the 12 short checks. The last trial used
`--ssd-cache 68 --ssd-preload on --ssd-policy lru`. It reached the memory
limit with 6,564 max events and no OOM kills. The converter was paused for
the LIBRARY API test and active on LIBRARY during the PROJECTS runs.

## Basalt on LIBRARY

[Basalt v0.10.0](https://github.com/jesdga95/basalt/releases/tag/v0.10.0)
converted the original seven shards into a separate 216.155 GiB text pack.
The converter verified all 1,043 source tensors before draft attachment.
The official draft's BF16 `fc.weight` failed the loader check. The Abyss
draft also failed because its architecture differs. For Basalt I converted
25 dense BF16 projections in a copy of the official draft to Q8_0, preserving
both BF16 Markov tables and the MXFP4 experts. The combined file occupies
240,078,142,568 bytes in `cache/models/atomic-deepseek/atomic.basalt`.

To reproduce in a fresh directory, use Python 3.11+ with the converter's
dependencies, gguf 0.19.0 and numpy 2.5.5. Set BASALT_SRC to the release
source, REPO to the EasyLlama checkout, FIRST to shard 1 and DRAFT to the
official DSpark GGUF. Use a new output path and undo directory.

```bash
converter="$BASALT_SRC/tools/convert/convert.py"
python3 "$converter" --gguf "$FIRST" --out atomic.basalt --no-vision
python3 "$converter" --gguf "$FIRST" --verify atomic.basalt
python3 "$REPO/scripts/deepseek-basalt-draft.py" "$DRAFT" draft-q8.gguf
python3 "$converter" --dspark "$PWD/draft-q8.gguf" --into "$PWD/atomic.basalt" --undo-dir "$PWD/undo-q8"
```

Inside the same 94 GB no-swap container, with the Basalt release mounted at
`/lab` and the pack mounted read-only, the tested command was

```bash
/lab/bin/basalt serve --python /opt/basalt-venv/bin/python \
  --model /model/atomic.basalt --alias deepseek-chat --host 127.0.0.1 --port 9155 \
  --max-context 1048576 --max-running 1 --vision off --ram-reserve-mib 9216 \
  --ple-io direct --totals-file none --request-lines
```

The engine reported 0.97 GiB for full-context FP8 caches, a 2.41 GiB DSpark
drafter with 32 experts per stage and up to six tokens per window, 73.7 GB
of RAM experts and 3,880 experts on SSD. No lossy target routing flags.
The API listed the model after one second. The first arithmetic request
needed another 104 s to return 444. Peak cgroup usage was 93.11 GB after
two passes with zero max events or OOM kills. Both passed 12/12 checks.

| Run | Tides | Python | Story | Bridges | Combined tokens/s | Four responses |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| First pass | 22.0 | 20.0 | 19.2 | 22.2 | 20.77 | 22.32 s |
| Identical prompts repeated | 34.8 | 39.3 | 36.1 | 38.5 | 37.09 | 12.05 s |

Rates use Basalt's rounded decoder timings. The second pass reported zero
cached prompt tokens and fewer SSD misses. Repeating the same requests
can favor the expert cache.

## Fresh prompts and restoration

After a separate Basalt restart, the first arithmetic request took 95.97 s
and the original four prompts took 20.86 s at 22.21 tokens/s combined.
After the remaining controls I sent eight new prompts on erosion, an LRU cache,
a cartographer, suspension bridges, telescope optics, a letter on a train,
CSV parsing and pottery. Each generated 96 tokens. I stopped the trial and
woke EasyLlama with the original four prompts before the same eight.

| Runtime | Eight fresh prompts | Combined decode | Range |
| --- | ---: | ---: | ---: |
| Basalt with DSpark | 34.96 s | 25.14 tokens/s | 16.3–33.3 |
| Restored llama.cpp | 51.33 s | 16.35 tokens/s | 16.17–16.67 |

Basalt reduced elapsed time by 32% on this set. The extra short controls,
different cache histories and native timing conventions limit precision.
Peak Basalt cgroup use reached 93.96 GB, including file cache, with zero
max events or OOM kills. EasyLlama took 118.58 s to first content on wake,
completed all twelve requests, and reported 94.37 GB current memory and
23.6 MB swap in its model container. Startup probes and prompts differ, so
these are indicative times, not a complete Qwen-to-DeepSeek swap measurement.

Basalt is the best tested option for new requests while keeping all files on
LIBRARY. Abyss with staged experts has the shortest observed full-routing
startup of those two. The original service was restored on llama.cpp after this trial. Before
promoting a replacement, measure long-input recall, memory under sustained
load, the full model swap and API compatibility with actual clients.

## Initial DeepSeek profile with CPU retrieval

The later profile upgrade replaced the original llama.cpp chat backend with
Basalt v0.10.0. The verified pack moved to
`cache/models/atomic-deepseek/atomic.basalt`. The warmer reuses it, checks the
section directory for the expected expert, Engram and draft digests and size,
and starts all three models concurrently. Cached all-model warmup went from
6.59 s to 1.40 s. These times include the client and readiness polling.

The deployed stack reserves 89 GB for chat, 3.5 GB for Qwen3 embeddings,
2.5 GB for BGE reranking and 1 GB for llama-swap. Basalt has an 8192 MiB
RAM reserve and a 1,048,576-token elastic FP8 window. The loader reports
0.97 GiB of full-window cache and a 2.41 GiB DSpark draft. The original
32K CPU embedding pool hit the worker limit. The working profile uses an
8192-token shared embedding pool, two slots and no repacking. Both retrieval
workers run on CPU using the CUDA-linked llama.cpp binary.

With Hindsight running, twelve 96-token chats at temperature zero overlapped
24 two-input embedding calls and 24 three-document reranks. The median
embedding time was 86 ms and maximum 113 ms. Reranks took 434 ms median
and 598 ms maximum. All vectors had 1024 dimensions and all reranks put
the correct document first. Chat averaged 20.60 tokens/s by the harmonic
mean of the twelve reported decode rates. Basalt stayed loaded. During a
separate cold start, retrieval finished in 48 ms and 86 ms respectively
while Basalt still reported unloaded. This measures routing among resident
models, not replacing the entire Qwen stack or filling the 1M window.

A full proxy unload took 2.33 s. The parallel warmup then completed in
92.66 s. Embedding, reranking and the first short arithmetic response took
40 ms, 88 ms and 2.86 s. Repeating the same sequence took 37 ms, 78 ms
and 62 ms. The last result is for a repeated two-token answer.

## Hindsight compatibility and GPU reranking

In DeepSeek mode the proxy maps `qwen3-chat` to `deepseek-chat` for the existing
9router `qwen-combo`. Both names use the same 1M slot. A proxy limit of one
initially returned HTTP 429 for overlapping requests. With the limit raised
to 16, three simultaneous arithmetic requests through the two names all
succeeded, waiting 90–91 s behind background work. Basalt still runs only
one generation at a time.

The CPU reranker timed out after 120 s on a Hindsight search. The current
profile moves BGE reranking to CUDA and sets `--vram-reserve-mib 2048` on
Basalt. Embedding stays on CPU. After loading the reranker first, the chat
warmer reported 86 s to readiness. A synthetic 128-document rerank took
0.73 s before chat loaded and 0.78 s with chat loaded. Both ranked the
correct document first. The two-input embedding and two-document rerank
checks took 61 ms and 13 ms with chat resident. The authenticated gateway
Responses API returned a completed response.
