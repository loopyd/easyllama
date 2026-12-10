# Send requests to the local API

Start a mode with the [quick start](../README.md#quick-start). Run these examples in Bash.
Check the [endpoint matrix](../API.md#endpoint-matrix) before sending a request to a different
mode.

## Authenticate a request

Run this block once per shell. Set `EASYLLAMA_BASE_URL` if the API uses a different host or
port. If you store the key in llama-swap YAML or a different JSON file, set `API_KEY` in your
shell to the configured key before running the block. If no key is configured, the examples
send no authorization header.

```bash
base_url="${EASYLLAMA_BASE_URL:-http://127.0.0.1:8080}"
api_key="${API_KEY:-${EASYLLAMA_API_KEY:-}}"
if [[ -z "$api_key" && -f config.json ]]; then
	api_key="$(jq -r '.credentials.api_key // empty' config.json)"
fi
auth=()
if [[ -n "$api_key" ]]; then
	auth=(-H "Authorization: Bearer $api_key")
fi

post_json() {
	curl -fsS "${auth[@]}" -H 'Content-Type: application/json' \
		--data-binary @- "$base_url$1"
}
```

## Check health and list models

`/health` checks the proxy. `/v1/models` lists configured IDs, even if a model has not loaded
yet.

```bash
curl -fsS "$base_url/health"
curl -fsS "${auth[@]}" "$base_url/v1/models" | jq -r '.data[].id'
```

## Send a chat request

Set `chat_model` to the ID returned for chat. Use `qwen3-chat` for Qwen, `bonsai-chat` for
Bonsai, or `glm53-chat` for GLM-5.3 Flash.

```bash
chat_model=qwen3-chat
jq -n --arg model "$chat_model" '{
	model: $model,
	messages: [{role: "user", content: "Name one moon of Jupiter."}],
	max_tokens: 256
}' | post_json /v1/chat/completions | jq '.choices[0].message'
```

## Send a Responses request

Use the same `chat_model` as in the chat example. If the model uses reasoning, allow output
tokens for both reasoning and the answer.

```bash
jq -n --arg model "$chat_model" '{
	model: $model,
	input: "Name one moon of Jupiter.",
	max_output_tokens: 256
}' | post_json /v1/responses | jq '.output'
```

## Send a Messages request

Use `qwen3-chat` in `qwen` or `lucebox` mode. Use `glm53-chat` in `glm5.3-flash` mode.

```bash
jq -n --arg model "$chat_model" '{
	model: $model,
	messages: [{role: "user", content: "Name one moon of Jupiter."}],
	max_tokens: 256
}' | post_json /v1/messages | jq '.content'
```

## Create an embedding

Use a mode that lists `qwen3-embeddings`. Check the vector size before writing to an existing
index. The same model ID can refer to different embedding weights across modes.

```bash
printf '%s\n' '{"model":"qwen3-embeddings","input":"Moons of Jupiter"}' |
	post_json /v1/embeddings | jq '.data[0].embedding | length'
```

## Rerank documents

Use `qwen` or `bonsai` mode. Each result reports the document's index in the input array and
its relevance score.

```bash
jq -n '{
	model: "qwen3-reranker",
	query: "Moons of Jupiter",
	documents: ["Europa orbits Jupiter.", "Titan orbits Saturn."],
	top_n: 1
}' | post_json /v1/rerank | jq '.results'
```
