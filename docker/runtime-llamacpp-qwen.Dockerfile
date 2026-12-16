FROM runtime-base AS qwen-basalt-runtime
ADD --checksum=sha256:f398fc998b1d54136c400684607c6e0ee2bb2c4169f179c700976c7da0da85bd https://github.com/jesdga95/basalt/releases/download/v0.8.0/basalt-v0.8.0-linux-x64.tar.gz /tmp/basalt.tar.gz
RUN --mount=type=cache,id=llamacpp-pip-cache,target=/root/.cache/pip,sharing=locked \
    mkdir -p /opt/basalt \
    && tar -xzf /tmp/basalt.tar.gz -C /opt/basalt --strip-components=1 \
    && python3 -m venv /opt/basalt-venv \
    && /opt/basalt-venv/bin/pip install numpy==2.5.3 jinja2==3.1.6 markupsafe==3.0.3 regex==2026.9.10 pyyaml==6.0.3 tqdm==4.70.1 pillow==12.3.0 pypdf==7.0.1 psutil==7.2.2 \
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
