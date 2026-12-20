FROM runtime-base AS deepseek-basalt-runtime
ADD --checksum=sha256:9770620da927d1cb6e6d3e0a5235f04f3cd12d49457ae837060ded0833251392 https://github.com/jesdga95/basalt/releases/download/v0.10.0/basalt-v0.10.0-linux-x64.tar.gz /tmp/basalt.tar.gz
RUN --mount=type=cache,id=llamacpp-pip-cache,target=/root/.cache/pip,sharing=locked \
    mkdir -p /opt/basalt \
    && tar -xzf /tmp/basalt.tar.gz -C /opt/basalt --strip-components=1 \
    && python3 -m venv /opt/basalt-venv \
    && /opt/basalt-venv/bin/pip install numpy==2.5.3 jinja2==3.1.6 markupsafe==3.0.3 regex==2026.9.10 pyyaml==6.0.3 tqdm==4.70.1 pillow==12.3.0 pypdf==7.0.1 psutil==7.2.2 \
    && /opt/basalt/bin/basalt --version

FROM runtime-python AS runtime-llamacpp-deepseek
COPY --from=deepseek-basalt-runtime /opt/basalt/ /opt/basalt/
COPY --from=deepseek-basalt-runtime /opt/basalt-venv/ /opt/basalt-venv/
COPY --from=qwen-builder /src/llama.cpp-qwen/build/bin/ /opt/llama.cpp-qwen/bin/
ENV LD_LIBRARY_PATH=/opt/llama.cpp-qwen/bin:/usr/local/cuda/lib64
