FROM pytorch/pytorch:2.14.1-cuda13.0-cudnn9-runtime

SHELL ["/bin/bash", "-o", "pipefail", "-c"]

ENV PIP_BREAK_SYSTEM_PACKAGES=1 PIP_NO_CACHE_DIR=1

RUN apt-get update \
    && apt-get install -y --no-install-recommends git g++ \
    && rm -rf /var/lib/apt/lists/*

RUN pip install torch==2.14.1 torchvision==0.29.1 torchaudio==2.11.0 --index-url https://download.pytorch.org/whl/cu130

RUN git clone --depth 1 --branch v0.45.0 https://github.com/Comfy-Org/ComfyUI.git /comfyui \
    && pip install -r /comfyui/requirements.txt \
       'transformers>=4.50.3,<5' 'huggingface-hub<1.0' hf_transfer fastapi uvicorn runpod==1.12.0 websocket-client

RUN cd /comfyui && timeout 300 python main.py --quick-test-for-ci --cpu 2>&1 | tee /tmp/quick-test.log \
    && ! grep "IMPORT FAILED" /tmp/quick-test.log

ADD --checksum=sha256:c43fcc2bfff6cbb60555d7839b902c54de8a9a55ba20caba2bbd3adf9c2886ec \
    https://raw.githubusercontent.com/runpod-workers/worker-comfyui/5.10.0/handler.py /handler.py
ADD --checksum=sha256:2793e71f2d2494b30b0e89232b38f01d012fb303aa92005a30b6dc29b52d07a0 \
    https://raw.githubusercontent.com/runpod-workers/worker-comfyui/5.10.0/src/network_volume.py /network_volume.py

ADD --checksum=sha256:074a329cf6462e77fc7b72100f59d8a690831456d9420186a834a8f30634c9e4 \
    https://github.com/SaladTechnologies/salad-cloud-job-queue-worker/releases/download/v0.7.0/salad-http-job-queue-worker_x86_64.tar.gz \
    /tmp/worker.tar.gz
RUN tar -C /usr/local/bin -xzf /tmp/worker.tar.gz salad-http-job-queue-worker && rm /tmp/worker.tar.gz

ENV HF_HUB_ENABLE_HF_TRANSFER=1
COPY common/main.py salad/salad_app.py /app/

# Fails the build, not a billed node, when the wrapper cannot import or torch is no longer the CUDA 13 build.
RUN cd /app && python -c "import main, salad_app, uvicorn, hf_transfer, huggingface_hub, torch; \
    assert torch.__version__.startswith('2.14.1') and torch.version.cuda.startswith('13.'), torch.__version__"
CMD ["python", "/app/salad_app.py"]
