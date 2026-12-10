FROM golang:alpine AS vllm-wrapper-build
ARG LS_VERSION=v280
ARG LS_COMMIT=acb9e0b6f174293c83b6739e89b0c2a8e9e1af6d
RUN apk add --no-cache git \
    && git clone --depth 1 --branch "${LS_VERSION}" https://github.com/mostlygeek/llama-swap.git /src/llama-swap \
    && cd /src/llama-swap \
    && test "$(git rev-parse HEAD)" = "${LS_COMMIT}" \
    # Preload only needs readiness; vLLM intentionally returns 404 at GET /.
    && sed -i 's|http.MethodGet, "/", nil|http.MethodGet, "/health", nil|' internal/server/api.go \
    && grep -q 'http.MethodGet, "/health", nil' internal/server/api.go \
    && CGO_ENABLED=0 go build -trimpath -ldflags="-s -w -X main.version=${LS_VERSION} -X main.commit=${LS_COMMIT}" -o /install/llama-swap .

# ── Shared builder base ────────────────────────────────────
