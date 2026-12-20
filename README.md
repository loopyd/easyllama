# easy llama(cpp)

Run local models behind one llama-swap API at `http://127.0.0.1:8080`. Choose a mode to
select the backend and models. Modes share the model cache and reuse downloaded weights.

[Quick start](#quick-start) · [Modes](#modes) · [API reference](API.md) ·
[Request examples](docs/api-requests.md) · [Configuration and commands](docs/configuration.md)

## Quick start

Start Qwen4 chat, embeddings, and reranking on one RTX 5090. To start another mode,
change `mode` in step 3.

### System requirements

- Linux with Bash 4.1 or later and Python 3.11 or later.
- A running Docker daemon with Buildx and the NVIDIA container runtime.
- NVIDIA drivers that work with `nvidia-smi`.
- A GPU with 32 GiB of VRAM for the tested `qwen` and `bonsai` setups with all three models.
- `curl` and `jq` for the API examples.

### Start the server

1. From the repository root, install EasyLlama in a virtual environment. `run.sh` uses that
   environment without shell activation.

   ```bash
   python3 -m venv .venv
   .venv/bin/python -m pip install .
   ```

2. If you need credentials or local settings, create `config.json` from
   [the example](config.json.example). Keep any existing `config.json`.

   ```bash
   test -f config.json || cp config.json.example config.json
   ```

   Set `credentials.hf_token` for downloads that require a Hugging Face token. To require a
   bearer token on the API, set `credentials.api_key`.

3. Build, start, and warm the selected mode. Before switching modes with the default settings,
   stop the old stack. In Qwen mode, allow about 43 GiB of disk space for the chat weights,
   plus room for the embedding and reranking weights.

   ```bash
   mode=qwen
   ./run.sh --mode "$mode" build
   ./run.sh --mode "$mode" start
   ./run.sh --mode "$mode" warmup
   ```

   `warmup` downloads missing weights and loads the configured models. Pass model IDs
   after `warmup` to load only those models.

4. Check the proxy. `/health` returns HTTP 200 when the proxy is ready. To list the models
   or send a chat request, use the [API request examples](docs/api-requests.md).

   ```bash
   curl -fsS http://127.0.0.1:8080/health
   ```

## Modes

Without a mode override, EasyLlama uses `llamacpp`. For the model IDs and endpoints each
mode exposes, see the [API reference](API.md).

| Mode | Backend | Use it for |
| --- | --- | --- |
| `llamacpp` | llama.cpp | Qwen3.6 chat and embeddings with the standard profile. |
| `deepseek` | Basalt + llama.cpp | [AtomicChat DeepSeek V4.1 Flash 1214](#deepseek-profile) with lazy Engram reads and one 1,048,576-token slot. |
| `qwen` | Basalt | [Qwen4 Abliterated](#qwen-profile) with a 1,048,576-token window, DFlash 2 drafting, and GPU embeddings and reranking. |
| `bonsai` | PrismML llama.cpp | [Ternary Bonsai 2](#bonsai-profile) with DFlash2, a 262,144-token window, and GPU embeddings and reranking. |
| `turboquant` | llama.cpp with TurboQuant | Qwen3.6 with a quantized KV cache. |
| `spiritbuun` | buun-llama-cpp | Qwen3.6 with a DFlash draft model. |
| `lucebox` | Lucebox | Qwen3.6 with DFlash and PFlash, plus the Messages API. |
| `glm5.3-flash` | FreeToken | Single-model GLM-5.3 Flash chat. The first warmup downloads about 160 GiB of weights. |

### DeepSeek profile

The `deepseek-chat` model uses [AtomicChat IQ1_M](https://huggingface.co/AtomicChat/DeepSeek-V4.1-Flash-1214-Uncensored-GSQ-RCO-GGUF/tree/e16033bb865f15aa492b7ab4a8d97c23ed5d88a3)
with Basalt v0.10.0, DSpark, direct Engram reads and one elastic FP8 slot
of 1,048,576 tokens. The Qwen3 0.6B embedder (`qwen3-embeddings`, 1024
dimensions) runs on CPU. The BGE v2 M3 reranker (`qwen3-reranker`) shares
the GPU with chat. Basalt reserves 2048 MiB of VRAM for headroom. All three use the same authenticated proxy.

Build the images once. Stop the previous stack before starting this profile.
If the systemd EasyLlama latch manages the old stack, stop that unit first.
It can adopt the new proxy after startup.

```bash
./run.sh --mode deepseek build
./run.sh --mode deepseek start
./run.sh --mode deepseek warmup
```

The first chat warmup needs `uv`, network access and about 500 GB free
with an empty cache. It downloads missing shards and the official draft,
checks SHA-256 hashes, runs the pinned Basalt converter, verifies the base
pack, and attaches the converted Q8_0 draft. Conversion can take over
35 minutes. The warmer publishes the finished pack as
`cache/models/atomic-deepseek/atomic.basalt`. Subsequent starts check
the header and reuse the pack. Keep the original GGUFs for recovery.
Move an incomplete or incompatible pack aside before rebuilding.
Use `warmup deepseek-chat` to prepare only chat.

The stack limits are 89 GB for chat, 3.5 GB for embedding, 2.5 GB for
reranking and 1 GB for the proxy, with no additional container swap.
Hindsight and its database run outside these limits. In this profile only,
`qwen3-chat` is a compatibility alias for `deepseek-chat`. Calls through
Hindsight’s existing `qwen-combo` route therefore use DeepSeek. Both names
share one backend and one context slot. The proxy admits up to 16 requests
so Basalt can queue overlapping calls. Long background jobs may delay chat.
The Qwen profile keeps its own routing. See [runtime measurements](docs/deepseek-runtimes.md).

### Qwen profile

Qwen mode runs Qwen4-35B-A3B Abliterated with one text-only chat slot. The 1,048,576-token
limit includes the input and all generated tokens. Embeddings and reranking can run during
chat. The proxy does not unload one model to start another. It unloads a model after 30
minutes idle.

Basalt keeps its NVFP4 attention cache in host memory and keeps 65,536 cache cells on the GPU.
It does not require LMCache. The DFlash 2 block drafter drafts up to eight tokens at a time, and
the runtime holds the whole 10,240-expert profile in VRAM. The embedding and reranking servers
use llama.cpp `b13146`. See
[Basalt v0.8.0](https://github.com/jesdga95/basalt/releases/tag/v0.8.0) and the
[SC117 abliterated NVFP4 model pack][qwen-pack].

[qwen-pack]: https://huggingface.co/SC117/Qwen4-35B-A3B-abliterated-Basalt/tree/799b1b64ef970a6929eaca6894907e9ef1963b65

On the tested RTX 5090, a cold request with 993,401 input tokens completed in 47.5 seconds
(20,922 tok/s) while both retrieval models served requests on the same GPU and 2.9 GiB of
VRAM stayed free. The runtime flags are in the
[Qwen template](config/config.qwen.yml.example).

### Bonsai profile

Bonsai mode runs Ternary Bonsai 2 27B PTQ1_0 with one chat slot. Each chat request gets the
full 262,144-token window, and embeddings and reranking stay available. The chat server
uses Flash Attention and Q8 KV. It keeps speculation enabled at all prompt lengths with the
[Q8_0 DFlash2 drafter](https://huggingface.co/ProCreations/Ternary-Bonsai-2-27B-DFlash2).

The [Bonsai template](config/config.bonsai.yml.example) pins both model snapshots. The build
uses [PrismML llama.cpp at `88c4bc6`][prism] for ternary weight support. See the
[RTX 5090 benchmark](docs/bonsai-benchmark.md) for the cache comparison and its limits.

[prism]: https://github.com/PrismML-Eng/llama.cpp/commit/88c4bc60b9c9578f134385be9535e853f2db9b9f

## Configure EasyLlama

In `config.json`, `runtime` selects the mode and API address, `docker` configures the
containers, and `resources` sets their limits. Use `dirs` for paths, `modes` for backend
builds, and `llama_swap_override` to select a model config. The `credentials`, `warmup`,
`locale`, and `lmcache` sections control authentication, startup checks, language settings,
and the standalone cache. See [configuration and commands](docs/configuration.md).

## Update a local profile

If you kept a local mode config, back up `config/config.<mode>.yml` before merging changes
from its `.yml.example` template. If your `config.json` still has the old Qwen vLLM settings,
update `modes.qwen` from `config.json.example`. Leave the other modes and credentials unchanged.

If systemd manages your stack, restart it through `easyllama.service`. If Hindsight depends on
that service, stop Hindsight first and start it again after EasyLlama warms up. To change the
mode for the service, update `runtime.mode` in its config before restarting it.

If you set `EASYLLAMA_LS_CONFIG_FILE`, `EASYLLAMA_LLAMA_CPP_REF`, or `EASYLLAMA_IMAGE_NAME` for a
trial, unset the override before returning to the shipped profile. For a stack you start with
`run.sh`, rebuild, restart, and warm the selected mode. The following commands update Qwen.

```bash
./run.sh --mode qwen build
./run.sh --mode qwen restart
./run.sh --mode qwen warmup qwen3-embeddings qwen3-reranker qwen3-chat
```

## Troubleshooting

| Symptom | What to check |
| --- | --- |
| The build cannot start Buildx. | Check `docker buildx version`. If the builder exists but has not started, run `docker buildx inspect --bootstrap`. |
| The first request takes a long time. | Run `warmup` for the selected mode before sending requests. Check the logs for downloads or model load progress. |
| Warmup reports `upstream command exited prematurely`. | Check the mode's logs for the backend error. If weights are missing, check the model path and Hugging Face credentials, then retry warmup. |
| `/v1/models` returns HTTP 401. | Send the configured bearer token. See [authenticate a request](docs/api-requests.md#authenticate-a-request). |
| `/v1/messages` does not work. | Check the [endpoint matrix](API.md#endpoint-matrix) for supported modes and model IDs. |
| A config change has no effect. | Check the selected mode and `EASYLLAMA_LS_CONFIG_FILE`. Restart the mode after editing its configuration. |
| A Python change has no effect in Docker. | Rebuild the affected image and restart the mode. |
| Port 8080 is busy. | Choose a free port. For example, run `EASYLLAMA_HOST_PORT=8090 ./run.sh --mode qwen start`. |

## Contribute

See the [contributor guide](CONTRIBUTING.md) and [release history](CHANGELOG.md).

## License

See [LICENSE](LICENSE).
