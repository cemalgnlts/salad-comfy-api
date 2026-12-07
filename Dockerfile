FROM runpod/worker-comfyui:5.10.0-base

# This torch build compiles some kernels at run time.
RUN apt-get update \
    && apt-get install -y --no-install-recommends gcc g++ python3.12-dev \
    && rm -rf /var/lib/apt/lists/*

# The quantized kernels need a CUDA 13 torch build. Installed before ComfyUI, so a ComfyUI update reuses the layer.
RUN uv pip install --python /opt/venv/bin/python \
    --reinstall-package torch --reinstall-package torchvision --reinstall-package torchaudio \
    torch==2.14.1 torchvision==0.29.1 torchaudio==2.11.0 --index-url https://download.pytorch.org/whl/cu130

# MiniMax H3 nodes need ComfyUI 0.45.
RUN cd /comfyui && git fetch --depth 1 origin tag v0.45.0 --no-tags && git checkout -f v0.45.0 \
    && uv pip install --python /opt/venv/bin/python -r /comfyui/requirements.txt \
       'transformers>=4.50.3,<5' 'huggingface-hub<1.0' hf_transfer fastapi uvicorn

ADD --checksum=sha256:074a329cf6462e77fc7b72100f59d8a690831456d9420186a834a8f30634c9e4 \
    https://github.com/SaladTechnologies/salad-cloud-job-queue-worker/releases/download/v0.7.0/salad-http-job-queue-worker_x86_64.tar.gz \
    /tmp/worker.tar.gz
RUN tar -C /usr/local/bin -xzf /tmp/worker.tar.gz salad-http-job-queue-worker && rm /tmp/worker.tar.gz

ENV HF_HUB_ENABLE_HF_TRANSFER=1
COPY main.py salad_app.py /app/
CMD ["python", "/app/salad_app.py", "serve"]
