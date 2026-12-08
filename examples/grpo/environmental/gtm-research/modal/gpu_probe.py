"""Asks Modal for Blackwell GPUs and reports what one container gets: GPU model, count and memory, /dev/shm, disk.

    modal run gpu_probe.py                       # tries B200:2, B300:2, B200:4 in turn
    modal run gpu_probe.py --specs B200:2,B300:8

Each spec waits at most `--wait` seconds (default 300) to be scheduled; queue time is not billed, and a container that
starts runs for under a minute.
"""

import subprocess
import sys
import time

import modal

app = modal.App("gtm-gpu-probe")
image = modal.Image.debian_slim()


def _report() -> dict[str, str]:
    def sh(cmd: str) -> str:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True).stdout.strip()

    return {
        "gpus": sh("nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader"),
        "shm": sh("df -h /dev/shm | tail -1"),
        "disk": sh("df -h / /tmp | tail -2"),
        "cpu_mem": sh("nproc; free -g | sed -n 2p"),
    }


@app.function(image=image, gpu="B200:2", timeout=120)
def b200x2() -> dict[str, str]:
    return _report()


@app.function(image=image, gpu="B300:2", timeout=120)
def b300x2() -> dict[str, str]:
    return _report()


@app.function(image=image, gpu="B200:4", timeout=120)
def b200x4() -> dict[str, str]:
    return _report()


@app.function(image=image, gpu="B300:8", timeout=120)
def b300x8() -> dict[str, str]:
    return _report()


PROBES = {"B200:2": b200x2, "B300:2": b300x2, "B200:4": b200x4, "B300:8": b300x8}


@app.local_entrypoint()
def main(specs: str = "B200:2,B300:2,B200:4", wait: int = 300):
    for spec in specs.split(","):
        fn = PROBES[spec.strip()]
        start = time.time()
        call = fn.spawn()
        try:
            result = call.get(timeout=wait)
        except TimeoutError:
            call.cancel()
            sys.stdout.write(f"{spec}: not scheduled within {wait}s, cancelled\n")
            continue
        sys.stdout.write(f"{spec}: got a container after {time.time() - start:.0f}s (queue + start + run)\n")
        for key, value in result.items():
            sys.stdout.write(f"  {key}: {value}\n")
