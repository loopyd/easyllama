# API reference

The default base URL is `http://127.0.0.1:8080`. llama-swap exposes one API for the selected
mode. For setup, see the [quick start](README.md#quick-start). For `curl` commands, see the
[request examples](docs/api-requests.md).

## Authentication

When a key is configured, API clients send `Authorization: Bearer <api_key>`. `GET /health`
does not need the key. The key can come from `credentials.api_key` in the JSON config or
`apiKeys` in the llama-swap YAML. `API_KEY` and `EASYLLAMA_API_KEY` can override the JSON
value. If both environment variables are set, `API_KEY` wins.

## Endpoint matrix

`GET /v1/models` lists the model IDs configured in the running mode. The chat ID varies with
the mode.

| Endpoint | Available modes | Model or result |
| --- | --- | --- |
| `GET /health` | All | Proxy health, not model readiness. |
| `GET /v1/models` | All | Configured model IDs. |
| `POST /v1/chat/completions` | All | Chat model for the selected mode. |
| `POST /v1/responses` | All | Chat model for the selected mode. |
| `POST /v1/completions` | All except `glm5.3-flash` | Chat model for the selected mode. |
| `POST /v1/messages` | `qwen`, `lucebox`, `glm5.3-flash` | Chat model for the selected mode. |
| `POST /v1/embeddings` | All except `glm5.3-flash` | `qwen3-embeddings`. |
| `POST /v1/rerank` | `qwen`, `bonsai` | `qwen3-reranker`. |

Qwen mode serves Messages through Basalt. See the [Basalt v0.7.2 API notes][basalt-api].

FreeToken also reports statistics on its upstream `GET /v1/stats` endpoint. The path through
llama-swap is `/upstream/glm53-chat/v1/stats`.

[basalt-api]: https://github.com/jesdga95/basalt/blob/v0.7.2/docs/configuration/sampling.md

## Default model IDs

| Mode | Chat ID | Default weights |
| --- | --- | --- |
| `llamacpp` | `qwen3-chat` | `unsloth/Qwen3.6-27B-GGUF:Q4_K_M` |
| `turboquant` | `qwen3-chat` | `unsloth/Qwen3.6-27B-GGUF:UD-Q5_K_XL` |
| `qwen` | `qwen3-chat` | `Tyne-kor/Qwen4-35B-A3B-NVFP4-Heretic-Basalt`, t78 |
| `bonsai` | `bonsai-chat` | `prism-ml/Ternary-Bonsai-2-27B-gguf`, PTQ1_0, with the ProCreations Q8_0 DFlash2 drafter |
| `spiritbuun` | `qwen3-chat` | `unsloth/Qwen3.6-27B-GGUF:Q5_K_M`, with the `Ardenzard/Qwen3.6-27B-DFlash-GGUF` Q5_K_M drafter |
| `lucebox` | `qwen3-chat` | `unsloth/Qwen3.6-27B-GGUF:Q4_K_M`, with the `KingsonHO/Qwen3.6-27B-DFlash` drafter |
| `glm5.3-flash` | `glm53-chat` | `RedHatAI/GLM-5.3-Flash-NVFP4` |

| Model ID | Mode | Default weights |
| --- | --- | --- |
| `qwen3-embeddings` | `qwen`, `bonsai` | `Qwen/Qwen3-Embedding-0.6B-GGUF`, FP16 |
| `qwen3-embeddings` | Other modes with embeddings | `Qwen/Qwen3-Embedding-8B-GGUF:Q5_K_M` |
| `qwen3-reranker` | `qwen`, `bonsai` | `gpustack/bge-reranker-v2-m3-GGUF`, Q8_0 |

Qwen and Bonsai return 1,024-dimensional embeddings. Four embedding slots share a 32,768-token
pool. One request can use the full pool when capacity is available. Vectors from the 8B
embedding model are not interchangeable with vectors from the 0.6B model, even though the ID
is the same. A switch requires re-embedding the corpus and rebuilding the vector index.

Reranking requests include `model`, `query`, and `documents`. `top_n` is optional. Results
contain input document indices and relevance scores.

## Chat limits and reasoning

In Qwen and Bonsai modes, chat, embeddings, and reranking stay loaded together. The proxy can
unload a model after 30 minutes of inactivity. Chat processes one request at a time, while
embeddings and reranking can run concurrently. The proxy admits up to 16 requests per model.
Requests above the admission limit receive HTTP 429.

| Mode | Chat context | Reasoning |
| --- | ---: | --- |
| `qwen` | 1,048,576 tokens | Text-only Basalt chat. `chat_template_kwargs.enable_thinking: false` disables thinking for the request. |
| `bonsai` | 262,144 tokens | Qwen3.8 template with a server thinking budget of 1,024 tokens. |
| `glm5.3-flash` | 262,144 tokens | FreeToken chat. |

The context limit counts the formatted input, generated reasoning, and answer together.

Bonsai accepts `reasoning_effort` values `low`, `medium`, and `xhigh`. `high` is an alias for
`xhigh`, which is also the default. The backend returns thinking in `reasoning_content` for
chat completions and preserves it in history. The tested per-request way to disable thinking
is `chat_template_kwargs.enable_thinking: false`. A server reasoning budget of zero is not
equivalent.

For Bonsai reasoning requests, the output allowance must cover thinking and the answer. If the
allowance runs out during thinking, the Responses API can return a reasoning item and an empty
message without `incomplete_details.reason` set to `max_output_tokens`.

When a client requires a tool call, the response contract it needs is a matching function and
valid arguments in `message.tool_calls`. A successful HTTP response or
`tool_choice: "required"` alone does not establish that contract.
