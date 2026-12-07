import json
import os
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.request

PORT = 8000
# A node that downloads the models slower than this is given back: the instance is billed while it downloads.
MIN_MBPS = 250

UNET = "minimax_h3_image_pruned_int8_convrot.safetensors"
TEXT_ENCODER = "qwen3vl_32b_minimax_h3_int8_convrot.safetensors"
VAE = "minimax_h3_image_vae_fp16.safetensors"
MODELS_DIR = "/comfyui/models"
# (Hugging Face repo, path in repo); the paths are ComfyUI's own folders under MODELS_DIR. The first one doubles as
# the download speed test, so it is the smallest.
MODELS = [
    ("Comfy-Org/MiniMax-H3-Image", f"vae/{VAE}"),
    ("Comfy-Org/MiniMax-H3-Image", f"diffusion_models/{UNET}"),
    ("Comfy-Org/MiniMax-H3", f"text_encoders/{TEXT_ENCODER}"),
]


def reallocate(reason):
    """Gives this node back: Salad moves the instance to another one and keeps this one away from it for 48 hours."""
    request = urllib.request.Request(
        "http://169.254.169.254/v1/reallocate", method="POST",
        data=json.dumps({"reason": reason}).encode(),
        headers={"Content-Type": "application/json", "Metadata": "true"},
    )
    urllib.request.urlopen(request, timeout=30)
    sys.exit(f"{reason}; asked Salad for another node")


def received():
    """Bytes that arrived over the network so far, loopback excluded."""
    with open("/proc/net/dev") as file:
        return sum(int(line.split(":")[1].split()[0]) for line in file.readlines()[2:] if "lo:" not in line)


def check_gpu():
    """Gives the node back when CUDA is unusable: the CUDA 13 torch build cannot start on 570/575 drivers."""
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
    reallocate("CUDA 13 does not initialize with this GPU driver")


def download():
    """Downloads the models this node lacks, and gives the node back when the first one arrives too slowly."""
    from huggingface_hub import get_hf_file_metadata, hf_hub_download, hf_hub_url

    # Partial downloads stay under this folder until complete.
    partial = os.path.join(MODELS_DIR, ".cache")
    for repo, repo_path in MODELS:
        target = os.path.join(MODELS_DIR, repo_path)
        if os.path.exists(target):
            continue
        timed = (repo, repo_path) == MODELS[0]
        if timed:
            # A resumed download would finish early and pass the speed test on a slow node.
            shutil.rmtree(partial, ignore_errors=True)
        started, before = time.time(), received()
        fetch = threading.Thread(target=hf_hub_download, daemon=True,
                                 kwargs={"repo_id": repo, "filename": repo_path, "local_dir": MODELS_DIR})
        fetch.start()
        if timed:
            # How long the file takes at exactly MIN_MBPS.
            limit = get_hf_file_metadata(hf_hub_url(repo, repo_path)).size * 8 / (MIN_MBPS * 1e6)
            fetch.join(limit)
            if fetch.is_alive():
                speed = (received() - before) * 8 / 1e6 / limit
                reallocate(f"the model download ran at {speed:.0f} Mbps, under the {MIN_MBPS} required")
        fetch.join()
        if not os.path.exists(target):
            sys.exit(f"could not download {repo_path}")
        seconds = time.time() - started
        megabits = os.path.getsize(target) * 8 / 1e6
        print(f"[salad] downloaded {repo_path} in {seconds:.0f} s, {megabits / seconds:.0f} Mbps", flush=True)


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
