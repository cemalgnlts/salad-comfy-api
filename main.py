import os
import subprocess
import sys
import time
import uuid

import requests
from fastapi import FastAPI
from fastapi.responses import JSONResponse

# The base image puts the RunPod worker's handler.py in /.
sys.path.append("/")
import handler as runpod_worker  # noqa: E402

COMFY_DIR = "/comfyui"
COMFY_URL = f"http://{runpod_worker.COMFY_HOST}"
BUCKET_VARIABLES = ("BUCKET_ENDPOINT_URL", "BUCKET_ACCESS_KEY_ID", "BUCKET_SECRET_ACCESS_KEY")
initialized_at = 0.0


def log(message):
    print(f"[wrapper] {message}", flush=True)


def start_comfy():
    host, port = runpod_worker.COMFY_HOST.split(":")
    process = subprocess.Popen(
        [sys.executable, "-u", os.path.join(COMFY_DIR, "main.py"),
         "--disable-auto-launch", "--disable-metadata", "--listen", host, "--port", port,
         # Pinned memory more than doubles the first sampling step.
         "--disable-pinned-memory"],
        cwd=COMFY_DIR,
    )
    while True:
        if process.poll() is not None:
            raise RuntimeError(f"ComfyUI exited with code {process.returncode}")
        try:
            requests.get(f"{COMFY_URL}/system_stats", timeout=5).raise_for_status()
            return
        except requests.RequestException:
            time.sleep(0.5)


def run_job(job_input):
    """Runs one RunPod-style job; failures come back as a dict with an "error" key, not as exceptions."""
    return runpod_worker.handler({"id": uuid.uuid4().hex, "input": job_input})


def preload(unet, text_encoder, vae):
    """Builds the three models and encodes one prompt, with no sampling or decoding.

    The weights themselves are not kept: ComfyUI reads them from the model files into VRAM on every request.
    SaveLatent and PreviewAny are output nodes, without which ComfyUI runs nothing. Loader inputs must match
    request workflows, or ComfyUI loads the models again.
    """
    workflow = {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": unet, "weight_dtype": "default"}},
        "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": text_encoder, "type": "minimax", "device": "default"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": vae}},
        "4": {"class_type": "MiniMaxH3ImageConditioning",
              "inputs": {"clip": ["2", 0], "vae": ["3", 0], "prompt": "A red fox in a snowy forest",
                         "width": 1024, "height": 1024}},
        "5": {"class_type": "SaveLatent", "inputs": {"samples": ["4", 1], "filename_prefix": "preload"}},
        "6": {"class_type": "PreviewAny", "inputs": {"source": ["1", 0]}},
    }
    result = run_job({"workflow": workflow})
    if "error" in result:
        raise RuntimeError(f"preload failed: {result}")


def free_vram():
    """Releases every model's VRAM through ComfyUI's /free, then waits for the VRAM to empty."""
    def vram():
        device = requests.get(f"{COMFY_URL}/system_stats", timeout=5).json()["devices"][0]
        return device["vram_free"], device["vram_total"]

    before, total = vram()
    requests.post(f"{COMFY_URL}/free", json={"unload_models": True}, timeout=5).raise_for_status()
    # /free only sets a flag; the unload happens shortly after. Under 2 GiB used means only the CUDA context is left.
    free, deadline = before, time.time() + 30
    while total - free > 2 * 2**30 and time.time() < deadline:
        time.sleep(0.5)
        free, _ = vram()
    log(f"free VRAM: {before / 2**30:.1f} -> {free / 2**30:.1f} of {total / 2**30:.1f} GiB")


def initialize(unet, text_encoder, vae):
    """Leaves ComfyUI running with the models built and the VRAM empty; Modal cannot save a snapshot of a full card."""
    global initialized_at
    # With only some of them set, the RunPod handler writes images to local disk and still reports them as S3 URLs.
    missing = [name for name in BUCKET_VARIABLES if not os.environ.get(name)]
    if 0 < len(missing) < len(BUCKET_VARIABLES):
        raise RuntimeError(f"S3 upload is half configured, missing: {missing}")
    timings = {}
    steps = (("comfy_start", start_comfy), ("preload", lambda: preload(unet, text_encoder, vae)),
             ("free_vram", free_vram))
    for name, step in steps:
        started = time.time()
        step()
        timings[name] = round(time.time() - started, 1)
    initialized_at = time.time()
    log(f"initialized: {timings}")


app = FastAPI()


@app.post("/generate")
def generate(job_input: dict):
    """Takes the same body as the "input" of a RunPod job and returns the same output."""
    try:
        response = requests.get(f"{COMFY_URL}/system_stats", timeout=5)
        response.raise_for_status()
        stats = response.json()
    except requests.RequestException as error:
        # A snapshot restore can leave CUDA unusable; the handler would then wait on ComfyUI until the timeout.
        log(f"ComfyUI failed its GPU check: {error!r}")
        return JSONResponse({"error": "ComfyUI is unusable in this container; retry the request"}, status_code=503)
    # A restored container prints nothing about its host, and the GPU type and host decide how long a request takes.
    log(f"gpu={stats['devices'][0]['name']!r} host_ram={stats['system']['ram_total'] / 2**30:.0f}GiB "
        f"region={os.environ.get('MODAL_REGION')} cloud={os.environ.get('MODAL_CLOUD_PROVIDER')} "
        f"snapshot_age={time.time() - initialized_at:.0f}s")
    result = run_job(job_input)
    return JSONResponse(result, status_code=500 if "error" in result else 200)
