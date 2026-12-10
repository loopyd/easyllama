# Configuration and commands

EasyLlama applies settings in this order. Each source overrides the previous one.

1. Built-in defaults.
2. `config.json`, or the JSON file selected by `--config-file`.
3. Environment variables.
4. Explicit CLI options such as `--mode` and `--host`.

The [configuration example](../config.json.example) lists the available settings. `resources`
defines host capacity and container resource limits. `modes` defines the source repository,
revision, and service images for each mode.

## Model configuration files

For the selected mode, EasyLlama reads the first applicable path:

1. The file set by `llama_swap_override` or `EASYLLAMA_LS_CONFIG_FILE`.
2. The local file `config/config.<mode>.yml`.
3. The shipped file `config/config.<mode>.yml.example`.

An explicit override must exist. The default templates live in [`config/`](../config/). A
local YAML file replaces the template. EasyLlama does not merge the two files. The
[llama-swap configuration example](https://github.com/mostlygeek/llama-swap/blob/v280/docs/config.example.yaml)
describes the model and routing fields.

## Docker networking

The default `docker.network_mode` is `bridge`. EasyLlama puts the proxy and backends on a
private Docker network. Only llama-swap publishes a port, at `runtime.host` and
`runtime.host_port`.

With `docker.network_mode` set to `host`, all listeners share the Linux host network. The
proxy binds directly to the configured host address and port. Backends and lifecycle listeners
bind to `127.0.0.1`. Host mode removes Docker network isolation but does not change resource
limits or caches. Profiles that use a separate LMCache container do not support host mode.

Each template sets a different `startPort`. In host mode, those ports must be free. Each model
reserves its API port and the next port for a backend service such as FreeToken's distributed
store. Lifecycle listeners use separate ports.

| Mode | `startPort` |
| --- | ---: |
| `qwen` | 9000 |
| `glm5.3-flash` | 9100 |
| `llamacpp` | 9200 |
| `turboquant` | 9300 |
| `spiritbuun` | 9400 |
| `lucebox` | 9500 |
| `bonsai` | 9600 |

To change the network mode, set `EASYLLAMA_NETWORK_MODE` or edit `docker.network_mode`, then
restart the stack. A rebuild is not required. The default container name and API port are
shared, so stop the current stack before switching modes with the defaults.

## Command reference

`mode` below stands for a mode name from the [README](../README.md#modes). With no mode
setting, the CLI uses `llamacpp`. For all options, see `./run.sh --help` or the help for a
subcommand, such as `./run.sh clean --help`.

| Command | What it does |
| --- | --- |
| `./run.sh --mode <mode> build` | Builds every image in the selected stack. |
| `./run.sh --mode <mode> build --type <type>` | Builds one image role. Available roles depend on the mode. |
| `./run.sh --mode <mode> start` | Starts the stack. The default published address is `127.0.0.1:8080`. |
| `./run.sh --mode <mode> --host 0.0.0.0 start` | Publishes the API on all IPv4 interfaces. |
| `./run.sh --mode <mode> warmup [model ...]` | Loads the listed models, or all models from `/v1/models` if none are listed. |
| `./run.sh --mode <mode> status` | Shows the runtime status and available images. |
| `./run.sh --mode <mode> logs` | Follows logs from the selected stack and labels each line by container. |
| `./run.sh --mode <mode> logs --tail N` | Merges the last `N` lines per container in timestamp order. |
| `./run.sh --mode <mode> restart` | Replaces the selected stack's containers and network. |
| `./run.sh --mode <mode> stop` | Removes the selected stack's containers and network. |
| `./run.sh --mode <mode> clean` | Removes the selected stack, generated config, and its managed images. Keeps host caches. |
| `./run.sh --mode <mode> clean --all-images` | Also removes managed images and networks across modes. Keeps host caches. |
| `./run.sh --mode <mode> clean --wipe-cache jit` | Also deletes the host cache for compiled FlashInfer kernels. |
| `./run.sh --mode <mode> clean --wipe-cache models` | Also deletes the shared model cache. Models must download again. |
| `./run.sh --mode <mode> clean --wipe-cache` | Also deletes every host cache. |
| `./run.sh serve` | Runs llama-swap inside the container. |
| `./run.sh server <mode> ...` | Runs the selected upstream server directly. |

`--wipe-cache` accepts a comma-separated list. The names are `root`, `jit`, `slot`, `lmcache`,
`pkg`, `python`, and `models`. The caches are on the host. Deleting one can affect other modes
that use it.

## Environment overrides

| Variable | What it changes |
| --- | --- |
| `EASYLLAMA_MODE` | The selected [mode](../README.md#modes). |
| `EASYLLAMA_ROOT` | The project root. |
| `EASYLLAMA_MODELS_DIR` | The shared model cache directory. |
| `EASYLLAMA_LS_CONFIG_FILE` | The model configuration file. |
| `EASYLLAMA_HOST` | The API bind address. |
| `EASYLLAMA_HOST_PORT` | The API port. |
| `EASYLLAMA_NETWORK_MODE` | The Docker network mode, `bridge` or `host`. |
| `EASYLLAMA_IMAGE_NAME` | The Docker image repository. The default is `easyllama`. |
| `EASYLLAMA_CONTAINER_NAME` | The proxy container name. The default is `easyllama-server-swap`. |
| `EASYLLAMA_LLAMA_CPP_REPO`, `EASYLLAMA_LLAMA_CPP_REF` | The llama.cpp source repository and revision for mode builds. The revision can be a commit, tag, or branch. |
| `EASYLLAMA_LUCEBOX_HUB_REPO`, `EASYLLAMA_LUCEBOX_HUB_REF` | The Lucebox DFlash hub repository and revision. |
| `EASYLLAMA_CMAKE_CUDA_ARCHITECTURES` | The CUDA architectures to build instead of using detection. |
| `HF_TOKEN`, `EASYLLAMA_HF_TOKEN` | The Hugging Face token. `HF_TOKEN` takes precedence. |
| `API_KEY`, `EASYLLAMA_API_KEY` | The bearer token on the API. `API_KEY` takes precedence. |
| `EASYLLAMA_MMPROJ_FILE`, `EASYLLAMA_HF_MMPROJ` | A local or remote multimodal projector. |
| `EASYLLAMA_CHAT_TEMPLATE_DIR` | The host directory for [mounted chat templates](../chat_template/README.md). |
| `EASYLLAMA_LMCACHE_CHUNK_SIZE` | The chunk size for the standalone cache, 1,600 by default. |
| `EASYLLAMA_LMCACHE_L1_SIZE_GB` | The standalone cache's host memory in GiB, 16 by default. |
| `EASYLLAMA_AVAILABLE_CPUS` | The CPU count available for builds and container limits. |
| `EASYLLAMA_AVAILABLE_RAM_GIB` | The host memory used to calculate container limits. |
| `EASYLLAMA_AVAILABLE_SWAP_GIB` | The host swap used to calculate the containers' combined memory and swap limits. |

## Shared images and files

The proxy image uses
[llama-swap v280](https://github.com/mostlygeek/llama-swap/releases/tag/v280). The standalone
cache image uses [LMCache v0.5.9](https://github.com/LMCache/LMCache/releases/tag/v0.5.9). The
legacy vLLM image has its own connector version. The default Qwen profile does not use either
LMCache image or vLLM.

Shared images include `easyllama:cuda13-llamaswap` and `easyllama:cuda13-lmcache`.
Mode-specific backend images include the mode in the tag, as in
`easyllama:cuda13-qwen-llamacpp`.

| Path | Contents |
| --- | --- |
| `cache/models/` | Shared Hugging Face model downloads. |
| `cache/root/` | Files shared with `/root/.cache` in the containers. |
| `cache/pkg/`, `cache/python/` | Package manager and Python package downloads. |
| `chat_template/` | Chat templates that backends can load. |
| `mmproj/` | Multimodal projector files. |
| `docker/` | Dockerfile stages for each image role. |

With the default container name, the first `start`, `restart`, `stop`, or `clean` after an
upgrade removes the legacy `llamacpp-server-swap` container. EasyLlama does not migrate custom
names.
