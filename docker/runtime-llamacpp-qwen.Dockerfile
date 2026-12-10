FROM runtime-base AS qwen-basalt-runtime
ADD --checksum=sha256:2fea0afddfc95f6860628905c8001d6bb1e65e4514ff6e923c8cc241346aa04d https://github.com/jesdga95/basalt/releases/download/v0.7.2/basalt-v0.7.2-linux-x64.tar.gz /tmp/basalt.tar.gz
RUN --mount=type=cache,id=llamacpp-pip-cache,target=/root/.cache/pip,sharing=locked \
    mkdir -p /opt/basalt \
    && tar -xzf /tmp/basalt.tar.gz -C /opt/basalt --strip-components=1 \
    && python3 -m venv /opt/basalt-venv \
    && /opt/basalt-venv/bin/pip install -r /opt/basalt/requirements.txt \
    && /opt/basalt/bin/basalt --version

FROM runtime-python AS runtime-llamacpp-qwen
COPY --from=qwen-basalt-runtime /opt/basalt/ /opt/basalt/
COPY --from=qwen-basalt-runtime /opt/basalt-venv/ /opt/basalt-venv/
COPY --from=qwen-builder /src/llama.cpp-qwen/build/bin/ /opt/llama.cpp-qwen/bin/
COPY --from=qwen-builder /src/llama.cpp-qwen/convert_hf_to_gguf.py /opt/llama.cpp/convert_hf_to_gguf.py
COPY --from=qwen-builder /src/llama.cpp-qwen/gguf-py/ /opt/llama.cpp/gguf-py/
COPY --from=qwen-builder /src/llama.cpp-qwen/models/templates/ /opt/llama.cpp/models/templates/
RUN mkdir -p /app/bin \
    && ln -sf /opt/llama.cpp-qwen/bin/llama-server /app/bin/llama-server-qwen
ENV LD_LIBRARY_PATH=/opt/llama.cpp-qwen/bin:/usr/local/cuda/lib64
