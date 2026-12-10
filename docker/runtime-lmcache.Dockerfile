FROM runtime-python AS runtime-lmcache
RUN --mount=type=cache,id=llamacpp-apt-cache-lmcache,target=/var/cache/apt,sharing=locked \
    --mount=type=cache,id=llamacpp-apt-lists-lmcache,target=/var/lib/apt/lists,sharing=locked \
    apt-get update \
    && apt-get install -y --no-install-recommends \
        gcc libc6-dev cuda-nvcc-13-0 libcublas-dev-13-0 libcurand-dev-13-0 python3-dev \
    && /opt/venv/bin/pip install \
        --extra-index-url https://download.pytorch.org/whl/cu130 \
        torch==2.14.0+cu130 lmcache==0.5.9 openai \
    && /opt/venv/bin/python -c 'import torch; import lmcache.cuda_ops'
ENV PATH=/opt/venv/bin:/usr/local/bin:/app/bin:${PATH}
