import json
import os
import socket
import subprocess
import sys
import threading
import time
import urllib.request

PORT = 8000

UNET = "minimax_h3_image_pruned_int8_convrot.safetensors"
TEXT_ENCODER = "qwen3vl_32b_minimax_h3_int8_convrot.safetensors"
VAE = "minimax_h3_image_vae_fp16.safetensors"
MODELS_DIR = "/comfyui/models"
# (Hugging Face repo, path in repo); the paths are ComfyUI's own folders under MODELS_DIR.
MODELS = [
    ("Comfy-Org/MiniMax-H3-Image", f"diffusion_models/{UNET}"),
    ("Comfy-Org/MiniMax-H3", f"text_encoders/{TEXT_ENCODER}"),
    ("Comfy-Org/MiniMax-H3-Image", f"vae/{VAE}"),
]


def check_gpu():
    """Asks Salad for another node when CUDA is unusable: the CUDA 13 torch build cannot start on 570 and 575 drivers."""
    subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"])
    # In a process of its own, so this one never holds a CUDA context. It exits with 3 only when torch imports and
    # CUDA fails: a broken image must not reject nodes, because Salad drops each rejected node from the pool.
    probe = ("import sys, torch\n"
             "try: torch.zeros(1, device='cuda')\n"
             "except Exception as error: sys.exit(print(error) or 3)")
    code = subprocess.run([sys.executable, "-c", probe]).returncode
    if code == 0:
        return
    if code != 3:
        sys.exit("the GPU check itself failed")
    request = urllib.request.Request(
        "http://169.254.169.254/v1/reallocate", method="POST",
        data=json.dumps({"reason": "CUDA 13 does not initialize with this GPU driver"}).encode(),
        headers={"Content-Type": "application/json", "Metadata": "true"},
    )
    urllib.request.urlopen(request, timeout=30)
    sys.exit("CUDA is unusable on this node; asked Salad for another one")


def download():
    from huggingface_hub import hf_hub_download

    for repo, repo_path in MODELS:
        if os.path.exists(os.path.join(MODELS_DIR, repo_path)):
            continue
        started = time.time()
        # Partial downloads stay under MODELS_DIR/.cache until complete.
        hf_hub_download(repo_id=repo, filename=repo_path, local_dir=MODELS_DIR)
        print(f"[salad] downloaded {repo_path} in {time.time() - started:.0f} s", flush=True)


def serve():
    import uvicorn

    check_gpu()
    download()
    import main  # only importable in the container: it needs the base image's handler.py

    main.initialize(UNET, TEXT_ENCODER, VAE)
    # Opened only now, so an open port means ready for jobs. On IPv4 and IPv6: Salad's own traffic is IPv6.
    listener = socket.create_server(("::", PORT), family=socket.AF_INET6, dualstack_ipv6=True)
    worker = subprocess.Popen(["salad-http-job-queue-worker"])
    # No job arrives without the worker, so the container exits with it and Salad starts it again.
    threading.Thread(target=lambda: os._exit(worker.wait() or 1), daemon=True).start()
    uvicorn.Server(uvicorn.Config(main.app)).run(sockets=[listener])


if __name__ == "__main__":
    serve()
