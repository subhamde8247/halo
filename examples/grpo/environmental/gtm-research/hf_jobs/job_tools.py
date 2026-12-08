"""Helpers the HuggingFace Jobs wrappers in this folder run inside a job.

    python3 job_tools.py alive                        # answer the partner job's heartbeat on HEARTBEAT_PORT
    python3 job_tools.py watch --alias client         # return once the partner's heartbeat has stopped
    python3 job_tools.py wait-http <url>              # wait for a server's /health
    python3 job_tools.py metric <base url> <name>     # a Prometheus counter's total
    python3 job_tools.py make-config <recipe> <out>   # the recipe pointed at the network group's servers
    python3 job_tools.py probe-server                 # one side of the CPU network probe
    python3 job_tools.py probe-trainer                # the other side

Standard library only, except make-config, which needs PyYAML (the training image has it). Partners are named
`${HF_NETWORK_GROUP_PREFIX}<alias>` (https://huggingface.co/docs/hub/jobs-configuration#network-groups). Every
connection goes over IPv4, since Halo's weight-sync client resolves a server with gethostbyname and its rendezvous
store listens on IPv4 only (halo/weight_sync/clients/base.py, halo/weight_sync/transport/rendezvous.py).
"""

import argparse
import json
import os
import re
import socket
import sys
import threading
import time
import urllib.request
from pathlib import Path

# The probe runs on a slim image without PyYAML; only make-config needs it.
try:
    import yaml
except ImportError:
    yaml = None

HEARTBEAT_PORT = 8099
HTTP_PORT = 8000
# The recipes' weight-sync group port of the first server; server i uses GROUP_PORT + i.
GROUP_PORT = 51216
# The port Halo's route lookup "connects" a UDP socket to; no packet is sent.
ROUTE_PROBE_PORT = 80


def log(message: str) -> None:
    sys.stdout.write(message + "\n")
    sys.stdout.flush()


def peer_host(alias: str) -> str:
    """The network-group hostname of the jobs that claimed ``alias``."""
    prefix = os.environ.get("HF_NETWORK_GROUP_PREFIX")
    if prefix is None:
        raise SystemExit("HF_NETWORK_GROUP_PREFIX is unset: this job was started without --network-group")
    return f"{prefix}{alias}"


def resolve(host: str, family: int) -> list[str]:
    try:
        return sorted({str(info[4][0]) for info in socket.getaddrinfo(host, None, family, socket.SOCK_STREAM)})
    except OSError:
        return []


def ipv4_of(host: str, seconds: float) -> str:
    """``host``'s IPv4 address as Halo's weight-sync client gets it, retrying while the group's DNS catches up."""
    deadline = time.monotonic() + seconds
    while True:
        try:
            return socket.gethostbyname(host)
        except OSError as exc:
            if time.monotonic() > deadline:
                raise SystemExit(f"{host} has no IPv4 address after {seconds:.0f} s: {exc}") from exc
            time.sleep(5)


def route_source_ip(host: str) -> str:
    """This job's IPv4 address on the route to ``host``: the address Halo advertises to a rollout server's workers."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        try:
            s.connect((host, ROUTE_PROBE_PORT))
            return s.getsockname()[0]
        except OSError:
            return "127.0.0.1"


def local_ipv4_addresses() -> list[str]:
    """Non-loopback IPv4 addresses from /proc/net/fib_trie (slim images carry no `ip` command)."""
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


def interfaces() -> list[str]:
    try:
        lines = Path("/proc/net/dev").read_text(encoding="ascii").splitlines()[2:]
    except OSError:
        return []
    return [line.split(":")[0].strip() for line in lines]


def job_info() -> dict:
    group_host = os.environ.get("HF_NETWORK_GROUP_HOSTNAME", "")
    return {
        "job": os.environ.get("HF_JOB_ID"),
        "flavor": os.environ.get("HF_JOB_FLAVOR"),
        "hostname": socket.gethostname(),
        "prefix": os.environ.get("HF_NETWORK_GROUP_PREFIX"),
        "group_members_ipv4": resolve(group_host, socket.AF_INET) if group_host else [],
        "group_members_ipv6": resolve(group_host, socket.AF_INET6) if group_host else [],
        "ipv4": local_ipv4_addresses(),
        "interfaces": interfaces(),
    }


def reachable(host: str, port: int) -> bool:
    try:
        address = socket.gethostbyname(host)
        with socket.create_connection((address, port), timeout=5):
            return True
    except OSError:
        return False


def listen_ipv4(address: str, port: int) -> socket.socket:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind((address, port))
    sock.listen()
    return sock


def answer_forever(sock: socket.socket) -> None:
    while True:
        conn, _ = sock.accept()
        with conn:
            conn.sendall(b"ok")


def cmd_alive(args: argparse.Namespace) -> int:
    answer_forever(listen_ipv4("0.0.0.0", args.port))
    return 0


def cmd_watch(args: argparse.Namespace) -> int:
    """0 once the partner answered and then stopped answering for ``gone_s``; 1 if it never answered in ``grace_s``."""
    host = peer_host(args.alias)
    started = time.monotonic()
    last_ok: float | None = None
    while True:
        now = time.monotonic()
        if reachable(host, args.port):
            if last_ok is None:
                log(f"watch: {host} is up after {(now - started) / 60:.1f} min")
            last_ok = now
        elif last_ok is not None and now - last_ok > args.gone_s:
            log(f"watch: {host} stopped answering {args.gone_s:.0f} s ago; shutting down")
            return 0
        elif last_ok is None and now - started > args.grace_s:
            log(f"watch: {host} never answered in {args.grace_s / 60:.0f} min; shutting down")
            return 1
        time.sleep(10)


def cmd_wait_http(args: argparse.Namespace) -> int:
    deadline = time.monotonic() + args.timeout_s
    started = time.monotonic()
    while time.monotonic() < deadline:
        try:
            if urllib.request.urlopen(args.url, timeout=5).status == 200:
                log(f"wait-http: {args.url} healthy after {(time.monotonic() - started) / 60:.1f} min")
                return 0
        except OSError:
            pass
        time.sleep(10)
    log(f"wait-http: {args.url} not healthy after {args.timeout_s / 60:.0f} min")
    return 1


def cmd_metric(args: argparse.Namespace) -> int:
    text = urllib.request.urlopen(f"{args.base_url}/metrics", timeout=10).read().decode()
    pattern = rf"^{re.escape(args.name)}(?:{{[^}}]*}})? ([0-9.e+-]+)$"
    log(str(sum(float(m.group(1)) for m in re.finditer(pattern, text, re.M))))
    return 0


def cmd_make_config(args: argparse.Namespace) -> int:
    """Write ``recipe`` with its rollout_server_configs pointed at the `vllm` alias; print one server URL a line."""
    if yaml is None:
        raise SystemExit("make-config needs PyYAML, which the training image has")
    config = yaml.safe_load(Path(args.recipe).read_text(encoding="utf-8"))
    count = len(config["rollout_server_configs"])
    host = peer_host(args.alias)
    config["rollout_server_configs"] = [
        {"url": f"http://{host}:{HTTP_PORT + i}", "group_port": GROUP_PORT + i} for i in range(count)
    ]
    Path(args.out).write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    for server in config["rollout_server_configs"]:
        log(server["url"])
    return 0


def try_connect(address: str, port: int, seconds: float) -> str:
    deadline = time.monotonic() + seconds
    attempts = 0
    last = "no attempt"
    while time.monotonic() < deadline:
        attempts += 1
        try:
            with socket.create_connection((address, port), timeout=10) as conn:
                conn.settimeout(10)
                if conn.recv(2) == b"ok":
                    return f"ok after {attempts} attempt(s)"
                last = "wrong reply"
        except OSError as exc:
            last = f"{type(exc).__name__}: {exc}"
        time.sleep(2)
    return f"FAILED after {attempts} attempt(s): {last}"


def cmd_probe_server(args: argparse.Namespace) -> int:
    """Rollout-server side: listen on HTTP_PORT over IPv4, take the trainer's list of (address, port) to dial back,
    dial each as a vLLM worker dials the trainer's rendezvous store, and send the outcomes back."""
    log(f"probe-server {json.dumps(job_info())}")
    sock = listen_ipv4("0.0.0.0", HTTP_PORT)
    sock.settimeout(args.deadline_s)
    try:
        conn, peer = sock.accept()
    except TimeoutError:
        log(f"probe-server: no trainer connected in {args.deadline_s:.0f} s")
        return 1
    with conn:
        log(f"probe-server: trainer connected from {peer[0]}")
        request = json.loads(conn.makefile("r").readline())
        results = {f"{a}:{p}": try_connect(a, p, 60) for a, p in request["dial"]}
        for target, outcome in results.items():
            log(f"probe-server: dial {target:<24} {outcome}")
        conn.sendall((json.dumps(results) + "\n").encode())
    return 0 if all(v.startswith("ok") for v in results.values()) else 1


def cmd_probe_trainer(args: argparse.Namespace) -> int:
    """Trainer side: resolve the server alias as Halo does, listen where Halo's store would (the route's source IPv4,
    on the group port and on an ephemeral port as NCCL's socket transport does), reach the server's HTTP port, and
    have it dial both back."""
    info = job_info()
    host = peer_host(args.alias)
    info["server_ipv4"] = resolve(host, socket.AF_INET)
    info["server_ipv6"] = resolve(host, socket.AF_INET6)
    log(f"probe-trainer {json.dumps(info)}")
    server_ip = ipv4_of(host, 240)
    master = route_source_ip(server_ip)
    log(f"probe-trainer: {host} -> {server_ip}; Halo would advertise {master} to the server's workers")
    if master.startswith("127.") and not server_ip.startswith("127."):
        log("PROBE FAILED: no IPv4 route to the server, so Halo's weight sync would refuse to start")
        return 1
    group = listen_ipv4(master, GROUP_PORT)
    ephemeral = listen_ipv4(master, 0)
    for sock in (group, ephemeral):
        threading.Thread(target=answer_forever, args=(sock,), daemon=True).start()
    dial = [[master, GROUP_PORT], [master, ephemeral.getsockname()[1]]]
    deadline = time.monotonic() + 300
    while True:
        try:
            conn = socket.create_connection((server_ip, HTTP_PORT), timeout=10)
            break
        except OSError as exc:
            if time.monotonic() > deadline:
                log(f"probe-trainer: FAILED to reach {server_ip}:{HTTP_PORT} in 300 s: {exc}")
                return 1
            time.sleep(3)
    with conn:
        log(f"probe-trainer: reached {server_ip}:{HTTP_PORT} (trainer -> server, IPv4)")
        conn.sendall((json.dumps({"dial": dial}) + "\n").encode())
        conn.settimeout(240)
        results = json.loads(conn.makefile("r").readline())
    for target, outcome in results.items():
        log(f"probe-trainer: server dialled {target:<24} {outcome}")
    ok = all(v.startswith("ok") for v in results.values())
    log("PROBE PASSED: IPv4 both ways on the HTTP, group and an ephemeral port" if ok else "PROBE FAILED")
    return 0 if ok else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("alive")
    p.add_argument("--port", type=int, default=HEARTBEAT_PORT)
    p.set_defaults(run=cmd_alive)
    p = sub.add_parser("watch")
    p.add_argument("--alias", required=True)
    p.add_argument("--port", type=int, default=HEARTBEAT_PORT)
    p.add_argument("--grace-s", type=float, default=2700)
    p.add_argument("--gone-s", type=float, default=120)
    p.set_defaults(run=cmd_watch)
    p = sub.add_parser("wait-http")
    p.add_argument("url")
    p.add_argument("--timeout-s", type=float, default=2400)
    p.set_defaults(run=cmd_wait_http)
    p = sub.add_parser("metric")
    p.add_argument("base_url")
    p.add_argument("name")
    p.set_defaults(run=cmd_metric)
    p = sub.add_parser("make-config")
    p.add_argument("recipe")
    p.add_argument("out")
    p.add_argument("--alias", default="vllm")
    p.set_defaults(run=cmd_make_config)
    p = sub.add_parser("probe-server")
    p.add_argument("--deadline-s", type=float, default=480)
    p.set_defaults(run=cmd_probe_server)
    p = sub.add_parser("probe-trainer")
    p.add_argument("--alias", default="server")
    p.set_defaults(run=cmd_probe_trainer)
    args = parser.parse_args()
    return args.run(args)


if __name__ == "__main__":
    sys.exit(main())
