# Use a custom chat template

EasyLlama mounts this directory at `/chat_template` inside backend containers. The model's
`--chat-template-file` argument uses the container path, not the host path.

1. Put the template in this directory. To use another directory, set
   `EASYLLAMA_CHAT_TEMPLATE_DIR` to its host path before starting EasyLlama.
2. Add `--chat-template-file /chat_template/<file>.jinja` to the model's `cmd` in your
   [local mode configuration](../docs/configuration.md#model-configuration-files). Use this
   flag only with a backend that supports it.
3. Restart the selected mode.

The [Bonsai template](../config/config.bonsai.yml.example) uses
`/chat_template/qwen3.8.jinja`. See the
[API reasoning settings](../API.md#chat-limits-and-reasoning) for the supported effort levels
and output limits. Qwen mode uses Basalt and its model pack for chat formatting, so the
llama.cpp `--chat-template-file` flag does not apply.
