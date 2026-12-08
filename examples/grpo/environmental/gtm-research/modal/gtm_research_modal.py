"""gtm_research on Modal: four jobs for the first GPU stage, each a vLLM rollout server beside an eval client or a GRPO
trainer.

    modal run gtm_research_modal.py::net_probe                      # 2 CPU containers, i6pn check, cents
    modal run gtm_research_modal.py::tunnel_probe                   # 2 CPU containers, tunnel check, cents
    modal run gtm_research_modal.py::eval_smoke --transport tunnel  # 1 H100, 5 test tasks, 45 min cap, about $3
    modal run gtm_research_modal.py::eval_smoke                     # the same over i6pn in I6PN_REGION, about $5
    modal run gtm_research_modal.py::eval_full --seed 0             # 1 H100, the whole test split, 2 h 15 min cap
    modal run gtm_research_modal.py::train_smoke                    # 2 H100 (server + trainer), 5 steps, 60 min cap
    modal run gtm_research_modal.py::overfit32                      # 4 H100 (2 servers + 2 trainers), 3 h 30 min cap

Prices assume $3.95 per H100-hour, times 1.75 for a function pinned to a narrow region, which every i6pn function is
(https://modal.com/docs/guide/region-selection); the CPU containers cost cents. README.md has the prerequisites.

Layout. Halo serves rollouts from its vLLM image and trains or evaluates from its training image, and a Modal
container has one image, so every job is two functions: a server on the vLLM image and a client (the eval script on
CPU, or the trainer on GPUs) on the training image. They reach each other over Modal's private IPv6 network (i6pn),
as the HuggingFace Jobs recipe runs them in one network group (human-docs/huggingface-jobs.md). i6pn connects only
containers in the same region (https://modal.com/docs/guide/private-networking), so every i6pn function is pinned to
I6PN_REGION and I6PN_CLOUD. The server publishes its addresses in a Modal Dict and runs until the client is done.
Before any GPU starts, `net_probe` checks with two CPU containers that one reaches the other on the HTTP and
weight-sync ports. The eval jobs can instead take `--transport tunnel`: the server exposes its HTTP port through a
Modal tunnel (a public HTTPS URL, https://modal.com/docs/guide/tunnels) guarded by a per-run API key, and nothing is
pinned. Training cannot: NCCL weight sync needs the trainer and the server to dial each other directly.

Both images run this checkout's code, added at /opt/halo-gtm, since the images' own Halo 1.3.0 has no gtm_research.
`prefetch` downloads the model and the three datasets to the Volume on CPU first, so no GPU waits on a download.
Secrets come from the Modal secrets `huggingface` (HF_TOKEN) and `gtm-search` (the search provider keys); nothing
here holds a key.
"""

import contextlib
import json
import logging
import os
import re
import secrets
import select
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.request
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import modal

HALO_TAG = "1.3.0"
# Modal secret names; README.md has the `modal secret create` lines.
HF_SECRET = "huggingface"  # HF_TOKEN
SEARCH_SECRET = "gtm-search"  # TAVILY_API_KEY, LINKUP_PAUSE_API_KEY, LINKUP_REWIND_API_KEY
REMOTE_CHECKOUT = "/opt/halo-gtm"
# Inside a container this file is not in the checkout, which is mounted at REMOTE_CHECKOUT instead.
CHECKOUT = Path(__file__).resolve().parents[5] if modal.is_local() else Path(REMOTE_CHECKOUT)
TASK_SET_FILE = CHECKOUT / "examples/grpo/environmental/gtm-research/task_set.env"


def read_task_set() -> dict[str, str]:
    """The KEY=value lines of task_set.env, the one place the task set is named."""
    values = {}
    for line in TASK_SET_FILE.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            values[key.strip()] = value.strip()
    return values


TASK_SET = read_task_set()
MODEL = "unsloth/gpt-oss-20b-BF16"
DATASET_REPO = "subham8247/gtm-research-rl"
SNAPSHOT_REPO = "subham8247/gtm-research-web-snapshot"
FROZEN_BOARDS_REPO = "subham8247/gtm-research-frozen-boards"
DATA_ROOT = "/mnt/halo"
SNAPSHOT_DIR = f"{DATA_ROOT}/eval/gtm-research/web-snapshot"
FROZEN_BOARDS_DIR = f"{DATA_ROOT}/data/gtm-research-frozen-boards"
RECIPE = "examples/grpo/environmental/gptoss/vllm/gptoss-20b-gtm-research-lora-ep1.yaml"
OVERFIT_RECIPE = "examples/grpo/environmental/gptoss/vllm/gptoss-20b-gtm-research-lora-ep1-overfit32.yaml"
HTTP_PORT = 8000
# The recipes' weight-sync group ports, one per server.
GROUP_PORT = 51216
# Minutes a client waits for its server to load the model before it gives up.
SERVER_WAIT_MIN = 30
# i6pn reaches only i6pn containers in the same region, and Modal's clustered functions also pin the cloud for
# connectivity (https://modal.com/docs/guide/private-networking), so both sides of a job get the same placement. A
# narrow region bills 1.75x base price, a broad one ("us") 1.15x, but a broad one can split the two sides.
I6PN_REGION = "us-east"
I6PN_CLOUD = "oci"
I6PN = {"i6pn": True, "region": I6PN_REGION, "cloud": I6PN_CLOUD}
TRANSPORTS = ("i6pn", "tunnel")
# Seconds a probe keeps retrying one port before it calls the port unreachable.
PROBE_RETRY_S = 60
IGNORE = [
    "**/.git/**",
    "**/__pycache__/**",
    "**/.env",
    "**/.env.*",
    "**/.secrets*",
    "**/*.log",
    "checkpoints/**",
    "**/.venv/**",
]
HALO_ENV = {
    "PYTHONPATH": REMOTE_CHECKOUT,
    "CUDA_DEVICE_MAX_CONNECTIONS": "1",
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    "HF_HOME": f"{DATA_ROOT}/hf",
    "HF_DATASETS_CACHE": f"{DATA_ROOT}/hf/datasets",
    "TMPDIR": "/tmp/halo",
    "HALO_DATA_ROOT": DATA_ROOT,
    "HALO_IN_CONTAINER": "1",
}
# The socket transport over the private IPv6 network, as the compose file's no-fabric recipe on one host.
NCCL_ENV = {"NCCL_IB_DISABLE": "1", "NCCL_NET": "Socket", "NCCL_SOCKET_FAMILY": "AF_INET6", "NCCL_DEBUG": "WARN"}

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger("gtm_research_modal")

app = modal.App("halo-gtm-research")
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
rendezvous = modal.Dict.from_name("halo-gtm-research-rendezvous", create_if_missing=True)
hf_secret = modal.Secret.from_name(HF_SECRET)
search_secret = modal.Secret.from_name(SEARCH_SECRET)

# Modal reads the image's Python version by running `python`; make sure that name exists without changing which
# interpreter the image uses.
ENSURE_PYTHON = 'command -v python >/dev/null 2>&1 || ln -s "$(command -v python3)" /usr/local/bin/python'

train_image = (
    modal.Image.from_registry(f"public.ecr.aws/whitecircle/halo:hopper-{HALO_TAG}")
    .entrypoint([])
    .run_commands(ENSURE_PYTHON)
    .env(HALO_ENV)
    .add_local_dir(CHECKOUT, REMOTE_CHECKOUT, ignore=IGNORE)
)
# The cookbook's serving image: Modal's client installed into it so Modal's startup imports from the image's packages,
# the image's PYTHONPATH kept so Halo's vLLM patches load. Development routes stay off unless a trainer syncs weights.
vllm_image = (
    modal.Image.from_registry(f"public.ecr.aws/whitecircle/halo:vllm-0.32.0-{HALO_TAG}")
    .entrypoint([])
    .run_commands(ENSURE_PYTHON)
    .run_commands(f"python3 -m pip install --no-cache-dir 'modal=={modal.__version__}'")
    .env({"VLLM_SERVER_DEV_MODE": "0", "HF_HOME": f"{DATA_ROOT}/hf"})
    .add_local_dir(CHECKOUT / "jinja-templates", "/jinja-templates")
)


# Imported inside the containers only: the machine running `modal run` needs nothing but Modal.
with train_image.imports():
    import yaml
    from huggingface_hub import snapshot_download


def private_address() -> str:
    """This container's i6pn address.

    Modal resolves `i6pn.modal.local` to it inside a function with `i6pn=True`. /proc/net/if_inet6 is the fallback,
    since the images carry no `ip` command.
    """
    try:
        for info in socket.getaddrinfo("i6pn.modal.local", None, socket.AF_INET6):
            return str(info[4][0])
    except OSError:
        pass
    try:
        with open("/proc/net/if_inet6", encoding="ascii") as table:
            for line in table:
                digits, _, _, scope, _, interface = line.split()
                if interface != "lo" and scope == "00":
                    return ":".join(digits[i : i + 4] for i in range(0, 32, 4))
    except OSError:
        pass
    raise RuntimeError("no private IPv6 address: is i6pn on for this function?")


def local_ipv4_addresses() -> list[str]:
    """This container's non-loopback IPv4 addresses, from /proc/net/fib_trie (the images carry no `ip` command).

    The probe reports them because Halo's weight-sync client resolves the server to IPv4 only; which of them, if any,
    i6pn routes is what the probe finds out.
    """
    try:
        lines = Path("/proc/net/fib_trie").read_text(encoding="ascii").splitlines()
    except OSError:
        return []
    found: list[str] = []
    for previous, line in zip(lines, lines[1:], strict=False):
        if "/32 host LOCAL" in line:
            address = previous.split()[-1]
            if not address.startswith("127.") and address not in found:
                found.append(address)
    return found


def container_info(i6pn: bool) -> dict:
    """Where Modal placed this container (env vars from https://modal.com/docs/guide/environment_variables) and, with
    i6pn on, its addresses."""
    info = {
        "region": os.environ.get("MODAL_REGION"),
        "cloud": os.environ.get("MODAL_CLOUD_PROVIDER"),
        "task": os.environ.get("MODAL_TASK_ID"),
    }
    if i6pn:
        try:
            info["ipv6"] = private_address()
        except RuntimeError as exc:
            info["ipv6"] = None
            info["ipv6_error"] = str(exc)
        info["ipv4"] = local_ipv4_addresses()
    return info


def wait_for(key: str, minutes: float) -> object:
    """The rendezvous value under ``key``, polled every 5 s; raises after ``minutes`` or when the server failed."""
    deadline = time.monotonic() + minutes * 60
    run_id = key.split(":")[0]
    while time.monotonic() < deadline:
        failed = rendezvous.get(f"{run_id}:failed")
        if failed:
            raise RuntimeError(f"rollout server failed: {failed}")
        value = rendezvous.get(key)
        if value is not None:
            return value
        time.sleep(5)
    raise TimeoutError(f"no {key} after {minutes} min")


def vllm_command(port: int, sync: bool) -> list[str]:
    """`vllm serve` with the flags of the gtm-research docs page (Evaluation) and the compose file; a training server
    adds R3 (--enable-return-routed-experts), which the recipe needs for routing_replay: rollout."""
    cmd = [
        "vllm",
        "serve",
        MODEL,
        "--host",
        "::",
        "--port",
        str(port),
        "--tensor-parallel-size",
        "1",
        "--gpu-memory-utilization",
        "0.85",
        "--dtype",
        "auto",
        "--weight-transfer-config",
        '{"backend": "nccl"}',
        "--moe-backend",
        "triton",
        "--return-tokens-as-token-ids",
        "--logprobs-mode",
        "processed_logprobs",
        "--enable-prefix-caching",
        "--tool-parser-plugin",
        "/opt/gpt_oss_text_tool_parser.py",
        "--enable-auto-tool-choice",
        "--tool-call-parser",
        "gpt_oss_text",
        "--chat-template",
        "/jinja-templates/gpt-oss/gpt-oss-harmony.jinja",
        "--reasoning-parser-plugin",
        "/opt/gpt_oss_reasoning_parser.py",
        "--reasoning-parser",
        "openai_gptoss",
        "--max-model-len",
        "16384",
    ]
    return [*cmd, "--enable-return-routed-experts"] if sync else cmd


def serve(run_id: str, servers: int, sync: bool, api_key: str = "") -> None:
    """Start ``servers`` vLLM processes (one GPU each), publish their URLs and group ports, and serve until the client
    sets ``<run_id>:done``. Training servers turn the development routes on, which weight sync drives.

    With ``api_key`` the servers require it and each is published as a Modal tunnel's public HTTPS URL instead of its
    i6pn address; the tunnels close when this returns.
    """
    volume.reload()
    host = "" if api_key else private_address()
    procs = []
    with contextlib.ExitStack() as tunnels:
        try:
            for i in range(servers):
                env = {
                    **os.environ,
                    "CUDA_VISIBLE_DEVICES": str(i),
                    "VLLM_ENFORCE_STRICT_TOOL_CALLING": "0",
                    **NCCL_ENV,
                }
                if sync:
                    env["VLLM_SERVER_DEV_MODE"] = "1"
                cmd = vllm_command(HTTP_PORT + i, sync)
                if api_key:
                    cmd += ["--api-key", api_key]
                procs.append(subprocess.Popen(cmd, env=env))
            for i, proc in enumerate(procs):
                url = f"http://localhost:{HTTP_PORT + i}/health"
                while True:
                    if proc.poll() is not None:
                        raise RuntimeError(f"vllm server {i} exited with {proc.returncode} before it was healthy")
                    try:
                        if urllib.request.urlopen(url, timeout=5).status == 200:
                            break
                    except OSError:
                        pass
                    time.sleep(5)
            servers_info = []
            for i in range(servers):
                if api_key:
                    url = tunnels.enter_context(modal.forward(HTTP_PORT + i)).url
                else:
                    url = f"http://[{host}]:{HTTP_PORT + i}"
                servers_info.append({"url": url, "group_port": GROUP_PORT + i})
            rendezvous[f"{run_id}:servers"] = servers_info
            logger.info(
                f"rollout servers ready: {json.dumps(servers_info)}; placement {json.dumps(container_info(False))}"
            )
            while rendezvous.get(f"{run_id}:done") is None:
                if any(p.poll() is not None for p in procs):
                    raise RuntimeError("a vllm server exited while the client was running")
                time.sleep(10)
        except Exception as exc:
            rendezvous[f"{run_id}:failed"] = f"{type(exc).__name__}: {exc}"[:500]
            raise
        finally:
            for proc in procs:
                proc.terminate()


def metric(base_url: str, name: str, api_key: str = "") -> float:
    """A counter's total from the server's Prometheus /metrics, summed over its label sets."""
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    request = urllib.request.Request(f"{base_url}/metrics", headers=headers)
    text = urllib.request.urlopen(request, timeout=10).read().decode()
    return sum(float(m.group(1)) for m in re.finditer(rf"^{re.escape(name)}(?:{{[^}}]*}})? ([0-9.e+-]+)$", text, re.M))


def run_eval(run_id: str, seed: int, num_examples: int, search_provider: str, config: str, api_key: str = "") -> None:
    """eval.sh on the test split of ``config`` (the dataset's default config is task_set.env's GTM_TASK_SET),
    replay-or-live with the frozen job boards, against the published server; ``api_key`` reaches eval_env.py as
    VLLM_API_KEY, the default of its --api_key. Prints wall time and generated tokens per second; trajectories land on
    the Volume."""
    volume.reload()
    server = wait_for(f"{run_id}:servers", SERVER_WAIT_MIN)[0]["url"]
    logger.info(f"client placement {json.dumps(container_info(False))}")
    tokens_before = metric(server, "vllm:generation_tokens_total", api_key)
    started = time.monotonic()
    cmd = [
        "bash",
        f"{REMOTE_CHECKOUT}/examples/grpo/environmental/gtm-research/eval.sh",
        "--model",
        MODEL,
        "--seed",
        str(seed),
        "--tool_mode",
        "replay-or-live",
        "--frozen_boards_dir",
        FROZEN_BOARDS_DIR,
        "--search_provider",
        search_provider,
        "--num_examples",
        str(num_examples),
        "--config",
        config,
    ]
    env = {**os.environ, "VLLM_SERVER_URL": server}
    if api_key:
        env["VLLM_API_KEY"] = api_key
    try:
        subprocess.run(cmd, env=env, check=True)
    finally:
        wall = time.monotonic() - started
        generated = metric(server, "vllm:generation_tokens_total", api_key) - tokens_before
        volume.commit()
        logger.info(
            f"wall time {wall / 60:.1f} min; {generated:.0f} generated tokens, {generated / wall:.0f} tokens/s"
        )
        logger.info("results: modal volume ls halo-runs /eval/gtm-research")


def run_training(run_id: str, recipe: str, nproc: int, overrides: list[str], name: str) -> None:
    """The recipe with its rollout_server_configs pointed at the published servers, on ``nproc`` trainer GPUs."""
    volume.reload()
    servers = wait_for(f"{run_id}:servers", SERVER_WAIT_MIN)
    config = yaml.safe_load((Path(REMOTE_CHECKOUT) / recipe).read_text())
    if len(config["rollout_server_configs"]) != len(servers):
        raise ValueError(f"{recipe} names {len(config['rollout_server_configs'])} servers, {len(servers)} started")
    config["rollout_server_configs"] = servers
    Path("/tmp/halo").mkdir(parents=True, exist_ok=True)
    generated = Path(f"/tmp/halo/{name}.yaml")
    generated.write_text(yaml.safe_dump(config, sort_keys=False))
    output_dir = f"{DATA_ROOT}/checkpoints/{name}-{run_id[:8]}"
    cmd = [
        "torchrun",
        f"--nproc_per_node={nproc}",
        "scripts/training/grpo/environmental.py",
        str(generated),
        f"--output_dir={output_dir}",
        "--report_to=none",
        *overrides,
    ]
    started = time.monotonic()
    try:
        subprocess.run(cmd, cwd=REMOTE_CHECKOUT, env={**os.environ, **NCCL_ENV}, check=True)
    finally:
        volume.commit()
        logger.info(f"wall time {(time.monotonic() - started) / 60:.1f} min; outputs in {output_dir}")


@app.function(image=train_image, volumes={DATA_ROOT: volume}, secrets=[hf_secret], cpu=8, memory=32768, timeout=3600)
def prefetch() -> None:
    """Model and datasets onto the Volume, on CPU, so no GPU waits on a download. Skips what is already there."""
    snapshot_download(MODEL)
    snapshot_download(DATASET_REPO, repo_type="dataset")
    snapshot_download(SNAPSHOT_REPO, repo_type="dataset", local_dir=SNAPSHOT_DIR)
    snapshot_download(FROZEN_BOARDS_REPO, repo_type="dataset", local_dir=FROZEN_BOARDS_DIR)
    volume.commit()


# The probe functions run past the connector's retries on every port, which PROBE_LISTEN_S bounds.
PROBE_LISTEN_S = 420
PROBE_TIMEOUT_S = 600


@app.function(image=train_image, cpu=1, timeout=PROBE_TIMEOUT_S, **I6PN)
def probe_listen(run_id: str) -> None:
    """One side of `net_probe`: listens on the HTTP and group ports (IPv6 and IPv4), publishes its placement and
    addresses, and answers every connection until the connector is done."""
    listeners = []
    for port in (HTTP_PORT, GROUP_PORT):
        sock = socket.socket(socket.AF_INET6, socket.SOCK_STREAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        # Dual-stack, so the connector can also try this container's IPv4 addresses.
        sock.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 0)
        sock.bind(("::", port))
        sock.listen()
        listeners.append(sock)
    info = container_info(True)
    logger.info(f"listener {json.dumps(info)}")
    rendezvous[f"{run_id}:probe"] = info
    deadline = time.monotonic() + PROBE_LISTEN_S
    while time.monotonic() < deadline and rendezvous.get(f"{run_id}:probe_done") is None:
        ready, _, _ = select.select(listeners, [], [], 5)
        for sock in ready:
            conn, peer = sock.accept()
            with conn:
                conn.sendall(b"ok")
            logger.info(f"listener accepted {peer[0]} on port {sock.getsockname()[1]}")
    for sock in listeners:
        sock.close()


def try_connect(host: str, port: int, seconds: float) -> str:
    """Connect to ``host``:``port`` and read the listener's ``ok``, retrying for ``seconds``; the outcome as text."""
    deadline = time.monotonic() + seconds
    attempts = 0
    last = "no attempt"
    while time.monotonic() < deadline:
        attempts += 1
        try:
            with socket.create_connection((host, port), timeout=10) as conn:
                conn.settimeout(10)
                reply = conn.recv(2)
            if reply == b"ok":
                return f"ok after {attempts} attempt(s)"
            last = f"answered {reply!r}"
        except OSError as exc:
            last = f"{type(exc).__name__}: {exc}"
        time.sleep(2)
    return f"FAILED after {attempts} attempt(s) in {seconds:.0f} s: {last}"


@app.function(image=train_image, cpu=1, timeout=PROBE_TIMEOUT_S, **I6PN)
def probe_connect(run_id: str) -> None:
    """The other side of `net_probe`: dials the listener's i6pn IPv6 address on both ports for PROBE_RETRY_S each,
    then its IPv4 addresses on the HTTP port, and logs both containers' placement. Fails when IPv6 fails."""
    mine = container_info(True)
    try:
        peer = wait_for(f"{run_id}:probe", 4)
        logger.info(f"listener  {json.dumps(peer)}")
        logger.info(f"connector {json.dumps(mine)}")
        if (peer["region"], peer["cloud"]) != (mine["region"], mine["cloud"]):
            logger.info("the two containers differ in region or cloud; i6pn connects only within one region")
        results = {}
        if peer.get("ipv6"):
            for port in (HTTP_PORT, GROUP_PORT):
                results[f"[{peer['ipv6']}]:{port}"] = try_connect(peer["ipv6"], port, PROBE_RETRY_S)
        for address in peer.get("ipv4", [])[:3]:
            results[f"{address}:{HTTP_PORT}"] = try_connect(address, HTTP_PORT, 15)
    finally:
        rendezvous[f"{run_id}:probe_done"] = True
    for target, outcome in results.items():
        logger.info(f"{target:<48} {outcome}")
    failed = [target for target, outcome in results.items() if not outcome.startswith("ok") and target.startswith("[")]
    if not peer.get("ipv6") or failed:
        raise RuntimeError(f"i6pn does not reach the listener: {failed or 'it has no IPv6 address'}")
    logger.info(f"i6pn reaches {peer['ipv6']} on ports {HTTP_PORT} and {GROUP_PORT}")


@app.function(image=train_image, cpu=1, timeout=PROBE_TIMEOUT_S)
def tunnel_listen(run_id: str, api_key: str) -> None:
    """One side of `tunnel_probe`: a trivial HTTP server that answers ``ok`` to a request carrying ``api_key``,
    exposed through a Modal tunnel whose URL it publishes, until the fetcher is done."""

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            allowed = self.headers.get("Authorization") == f"Bearer {api_key}"
            body = b"ok" if allowed else b"unauthorized"
            self.send_response(200 if allowed else 401)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("0.0.0.0", HTTP_PORT), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        with modal.forward(HTTP_PORT) as tunnel:
            info = {**container_info(False), "url": tunnel.url}
            logger.info(f"tunnel listener {json.dumps(info)}")
            rendezvous[f"{run_id}:tunnel"] = info
            deadline = time.monotonic() + PROBE_LISTEN_S
            while time.monotonic() < deadline and rendezvous.get(f"{run_id}:probe_done") is None:
                time.sleep(5)
    finally:
        server.shutdown()


@app.function(image=train_image, cpu=1, timeout=PROBE_TIMEOUT_S)
def tunnel_connect(run_id: str, api_key: str) -> None:
    """The other side of `tunnel_probe`: fetches the tunnel URL with the key for up to PROBE_RETRY_S, and checks that
    a request without it is refused."""
    try:
        peer = wait_for(f"{run_id}:tunnel", 4)
        logger.info(f"tunnel listener {json.dumps(peer)}")
        logger.info(f"fetcher         {json.dumps(container_info(False))}")
        deadline = time.monotonic() + PROBE_RETRY_S
        attempts = 0
        last = "no attempt"
        while time.monotonic() < deadline:
            attempts += 1
            request = urllib.request.Request(peer["url"], headers={"Authorization": f"Bearer {api_key}"})
            try:
                if urllib.request.urlopen(request, timeout=10).read() == b"ok":
                    break
            except OSError as exc:
                last = f"{type(exc).__name__}: {exc}"
            time.sleep(2)
        else:
            raise RuntimeError(f"the tunnel did not answer after {attempts} attempt(s): {last}")
        try:
            urllib.request.urlopen(peer["url"], timeout=10)
            raise RuntimeError("the tunnel answered a request without the API key")
        except urllib.error.HTTPError as exc:
            if exc.code != 401:
                raise
    finally:
        rendezvous[f"{run_id}:probe_done"] = True
    logger.info(f"the tunnel answers with the key after {attempts} attempt(s) and refuses a request without it")


# Each job pins its own GPUs and hard timeout, so each has its own pair of functions. The *_tunnel eval functions
# run unpinned, at base price, and reach each other through a tunnel (`--transport tunnel`).
SERVER = {"image": vllm_image, "volumes": {DATA_ROOT: volume}, "secrets": [hf_secret], **I6PN}
CLIENT = {"image": train_image, "volumes": {DATA_ROOT: volume}, "secrets": [hf_secret, search_secret], **I6PN}
TUNNEL_SERVER = {"image": vllm_image, "volumes": {DATA_ROOT: volume}, "secrets": [hf_secret]}
TUNNEL_CLIENT = {"image": train_image, "volumes": {DATA_ROOT: volume}, "secrets": [hf_secret, search_secret]}


@app.function(gpu="H100", timeout=45 * 60, **SERVER)
def eval_smoke_server(run_id: str) -> None:
    serve(run_id, 1, sync=False)


@app.function(cpu=8, memory=16384, timeout=45 * 60, **CLIENT)
def eval_smoke_client(run_id: str, search_provider: str, config: str) -> None:
    run_eval(run_id, seed=0, num_examples=5, search_provider=search_provider, config=config)


@app.function(gpu="H100", timeout=45 * 60, **TUNNEL_SERVER)
def eval_smoke_server_tunnel(run_id: str, api_key: str) -> None:
    serve(run_id, 1, sync=False, api_key=api_key)


@app.function(cpu=8, memory=16384, timeout=45 * 60, **TUNNEL_CLIENT)
def eval_smoke_client_tunnel(run_id: str, search_provider: str, config: str, api_key: str) -> None:
    run_eval(run_id, seed=0, num_examples=5, search_provider=search_provider, config=config, api_key=api_key)


@app.function(gpu="H100", timeout=135 * 60, **SERVER)
def eval_full_server(run_id: str) -> None:
    serve(run_id, 1, sync=False)


@app.function(cpu=16, memory=32768, timeout=135 * 60, **CLIENT)
def eval_full_client(run_id: str, seed: int, search_provider: str, config: str) -> None:
    run_eval(run_id, seed=seed, num_examples=0, search_provider=search_provider, config=config)


@app.function(gpu="H100", timeout=135 * 60, **TUNNEL_SERVER)
def eval_full_server_tunnel(run_id: str, api_key: str) -> None:
    serve(run_id, 1, sync=False, api_key=api_key)


@app.function(cpu=16, memory=32768, timeout=135 * 60, **TUNNEL_CLIENT)
def eval_full_client_tunnel(run_id: str, seed: int, search_provider: str, config: str, api_key: str) -> None:
    run_eval(run_id, seed=seed, num_examples=0, search_provider=search_provider, config=config, api_key=api_key)


@app.function(gpu="H100", timeout=60 * 60, **SERVER)
def train_smoke_server(run_id: str) -> None:
    serve(run_id, 1, sync=True)


@app.function(gpu="H100", timeout=60 * 60, **CLIENT)
def train_smoke_trainer(run_id: str) -> None:
    run_training(run_id, RECIPE, 1, ["--max_steps=5", "--save_steps=5", "--eval_strategy=no"], "gtm-train-smoke")


@app.function(gpu="H100:2", timeout=210 * 60, **SERVER)
def overfit32_server(run_id: str) -> None:
    serve(run_id, 2, sync=True)


@app.function(gpu="H100:2", timeout=210 * 60, **CLIENT)
def overfit32_trainer(run_id: str) -> None:
    run_training(run_id, OVERFIT_RECIPE, 2, [], "gtm-overfit32")


def _checked_config(config: str) -> str:
    """``default`` (task set GTM_TASK_SET) or the ext set's config; anything else, an older set's name included, stops
    before any container starts."""
    allowed = ("default", TASK_SET["GTM_EXT_TASK_SET"])
    if config not in allowed:
        raise SystemExit(
            f"--config must be one of {allowed} (task_set.env names {TASK_SET['GTM_TASK_SET']}), got {config}"
        )
    logger.info(f"task set {TASK_SET['GTM_TASK_SET']}, ext {TASK_SET['GTM_EXT_TASK_SET']}; evaluating config {config}")
    return config


def _checked_transport(transport: str) -> str:
    if transport not in TRANSPORTS:
        raise SystemExit(f"--transport must be one of {TRANSPORTS}, got {transport}")
    return transport


def _probe(listen: modal.Function, connect: modal.Function, *args) -> None:
    """Run a probe pair on CPU; raises if the connector could not reach the listener."""
    run_id = uuid.uuid4().hex
    listener = listen.spawn(run_id, *args)
    try:
        connect.remote(run_id, *args)
    finally:
        rendezvous[f"{run_id}:probe_done"] = True
    listener.get(timeout=60)


def _run(server: modal.Function, client: modal.Function, *args, transport: str = "i6pn") -> None:
    """Check the network on CPU, fetch the data on CPU, then start the server and run the client; the server stops
    when the client returns, fails or is stopped. A tunnel run's server requires a fresh random API key, which reaches
    the two functions as an argument and is never logged."""
    run_id = uuid.uuid4().hex
    if transport == "tunnel":
        _probe(tunnel_listen, tunnel_connect, secrets.token_urlsafe(16))
        api_key = secrets.token_urlsafe(32)
        server_args, client_args = (api_key,), (*args, api_key)
    else:
        _probe(probe_listen, probe_connect)
        server_args, client_args = (), args
    prefetch.remote()
    logger.info(f"run {run_id}: starting the rollout server ({transport})")
    server_call = server.spawn(run_id, *server_args)
    try:
        client.remote(run_id, *client_args)
    finally:
        rendezvous[f"{run_id}:done"] = True
        server_call.cancel()


@app.local_entrypoint()
def eval_smoke(search_provider: str = "tavily", config: str = "default", transport: str = "i6pn") -> None:
    """1 H100 for at most 45 min: about $3 over a tunnel, about $5 over i6pn (narrow region, 1.75x)."""
    config = _checked_config(config)
    if _checked_transport(transport) == "tunnel":
        _run(eval_smoke_server_tunnel, eval_smoke_client_tunnel, search_provider, config, transport=transport)
    else:
        _run(eval_smoke_server, eval_smoke_client, search_provider, config)


@app.local_entrypoint()
def eval_full(
    seed: int = 0, search_provider: str = "tavily", config: str = "default", transport: str = "i6pn"
) -> None:
    """1 H100 for at most 2 h 15 min. Over a tunnel $8.89 cap, about $6 if the split takes the 90 min we expect; over
    i6pn (narrow region, 1.75x) $15.55 cap, about $10."""
    config = _checked_config(config)
    if _checked_transport(transport) == "tunnel":
        _run(eval_full_server_tunnel, eval_full_client_tunnel, seed, search_provider, config, transport=transport)
    else:
        _run(eval_full_server, eval_full_client, seed, search_provider, config)


@app.local_entrypoint()
def train_smoke() -> None:
    """2 H100 in I6PN_REGION (1.75x) for at most 60 min ($13.83 cap); about $9 for model load plus 5 steps."""
    _run(train_smoke_server, train_smoke_trainer)


@app.local_entrypoint()
def overfit32() -> None:
    """4 H100 in I6PN_REGION (1.75x) for at most 3 h 30 min ($97 cap); about 12 GPU-hours, $83, for the recipe's 60
    steps."""
    _run(overfit32_server, overfit32_trainer)


@app.local_entrypoint()
def net_probe() -> None:
    """Two CPU containers in I6PN_REGION check that i6pn carries the HTTP and weight-sync ports, retrying each for
    PROBE_RETRY_S, and log both placements and addresses; costs cents."""
    _probe(probe_listen, probe_connect)


@app.local_entrypoint()
def tunnel_probe() -> None:
    """Two unpinned CPU containers check that a Modal tunnel carries HTTP with an API key from one to the other;
    costs cents."""
    _probe(tunnel_listen, tunnel_connect, secrets.token_urlsafe(16))
