"""SSRF-guarded HTTP for the live research tools, as gtm_bench guards it: every URL and redirect hop must resolve only
to public addresses on an allowed port, the connection goes to the address that was checked (Host header and TLS SNI
keep the name), downloads stop at a size cap, and DNS lookups and requests end by the tool call's deadline. Also the
curl runner Workday requests go through."""

import ipaddress
import json
import os
import re
import socket
import subprocess
import tempfile
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urljoin, urlsplit, urlunsplit

import httpx

from halo.environments.tasks.gtm_research.request_pacing import DeadlineExceeded, get_call_deadline, request_timeout

BROWSER_UA = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 "
    "Safari/537.36"
)
FETCH_TIMEOUT_S = 15.0
MAX_REDIRECTS = 5
ALLOWED_PORTS = frozenset({80, 443, 8080, 8443})
PDF_CONTENT_TYPE = "application/pdf"
MAX_DOWNLOAD_BYTES = 5_000_000
# Public job-board APIs return the whole board in one response; Ashby boards reach about 9 MB.
MAX_JSON_BYTES = 15_000_000
# Annual reports and filings are often PDFs larger than an HTML page.
MAX_PDF_BYTES = 15_000_000
CURL_CONNECT_TIMEOUT_S = 10.0
# getaddrinfo has no timeout of its own, so each lookup runs on a bounded pool and is abandoned after this long.
DNS_TIMEOUT_S = 10.0
DNS_WORKERS = 16
_PROXY_VARIABLES = ("HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy")


class UnsafeURLError(ValueError):
    """A URL the fetcher refuses: not http(s), credentials, a port outside ``ALLOWED_PORTS``, an address that is not
    public, or a redirect it will not follow."""


class HostResolutionError(UnsafeURLError):
    """The URL's host did not resolve (or the lookup timed out): a DNS failure, not a policy refusal."""

    def __init__(self, host: str, message: str):
        super().__init__(message)
        self.host = host


class CurlError(httpx.TransportError):
    """curl could not complete the request: not installed, a timeout or a connection failure."""


@dataclass(frozen=True)
class CheckedURL:
    url: str
    scheme: str
    host: str
    port: int
    ips: tuple[str, ...]


@dataclass(frozen=True)
class CurlResponse:
    status: int
    headers: dict[str, str]
    body: bytes


Resolver = Callable[[str, int], list[str]]

_dns_pool = ThreadPoolExecutor(max_workers=DNS_WORKERS, thread_name_prefix="gtm-dns")


def resolve_host(host: str, port: int) -> list[str]:
    """Every address ``host`` resolves to for a TCP connection on ``port``, scope ids stripped. Raises ``OSError``."""
    return [info[4][0].split("%", 1)[0] for info in socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)]


def resolve_within(resolve: Resolver, host: str, port: int, timeout_s: float) -> list[str]:
    """``resolve(host, port)`` given at most ``timeout_s``; a lookup still running then is abandoned to the pool.
    Raises ``OSError`` (``socket.gaierror`` on a timeout)."""
    future = _dns_pool.submit(resolve, host, port)
    try:
        return future.result(timeout=timeout_s)
    except TimeoutError:
        future.cancel()
        raise socket.gaierror(f"DNS lookup timed out after {timeout_s:g}s") from None


def is_public_ip(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    """Whether ``ip`` is a globally routable unicast address. ``is_global`` already excludes private, loopback,
    link-local (the 169.254.169.254 metadata address), CGNAT, reserved and unspecified ranges; IPv4-mapped, 6to4 and
    Teredo forms are unwrapped first so they cannot smuggle a private IPv4 address."""
    if isinstance(ip, ipaddress.IPv6Address):
        for inner in (ip.ipv4_mapped, ip.sixtofour, ip.teredo[1] if ip.teredo else None):
            if inner is not None and not is_public_ip(inner):
                return False
    return ip.is_global and not ip.is_multicast


def is_proxy_configured() -> bool:
    """Whether an HTTP(S) proxy is set in the process environment, which then resolves hosts itself."""
    return any(os.environ.get(name) for name in _PROXY_VARIABLES)


def content_type_of(headers: httpx.Headers | dict[str, str]) -> str:
    return headers.get("content-type", "").split(";")[0].strip().lower()


def is_json_type(content_type: str) -> bool:
    return content_type == "application/json" or content_type.endswith("+json")


def _download_limit(content_type: str) -> int:
    if content_type == PDF_CONTENT_TYPE:
        return MAX_PDF_BYTES
    if is_json_type(content_type):
        return MAX_JSON_BYTES
    return MAX_DOWNLOAD_BYTES


def curl_argv(
    checked: CheckedURL,
    header_path: str,
    body_path: str,
    timeout_s: float,
    post_json: bool,
    via_proxy: bool,
    max_bytes: int = MAX_JSON_BYTES,
) -> list[str]:
    """The curl argument list for one request; no shell ever sees it. Redirects are not followed, only http and https
    are allowed, and without a proxy ``--resolve`` pins the connection to the checked address. A POST body is read from
    stdin (``@-``), never from the argument list."""
    argv = [
        "curl",
        "--silent",
        "--show-error",
        "--proto",
        "=http,https",
        "--max-redirs",
        "0",
        "--connect-timeout",
        f"{min(CURL_CONNECT_TIMEOUT_S, timeout_s):g}",
        "--max-time",
        f"{timeout_s:g}",
        "--max-filesize",
        str(max_bytes),
        "--dump-header",
        header_path,
        "--output",
        body_path,
        "--header",
        "Accept: application/json",
    ]
    if post_json:
        argv += ["--request", "POST", "--header", "Content-Type: application/json", "--data-binary", "@-"]
    if not via_proxy and checked.ips:
        ip = checked.ips[0]
        argv += ["--resolve", f"{checked.host}:{checked.port}:{f'[{ip}]' if ':' in ip else ip}"]
    return [*argv, "--", checked.url]


def parse_curl_headers(text: str) -> tuple[int, dict[str, str]]:
    """(status, lower-cased headers) of the last response block in a ``--dump-header`` file: a proxy's "200 Connection
    established" and any 1xx interim answers come before it. Raises ``CurlError``."""
    blocks = [b for b in re.split(r"\r?\n\r?\n", text) if b.strip()]
    if not blocks:
        raise CurlError("curl wrote no response headers")
    lines = blocks[-1].strip().splitlines()
    m = re.match(r"HTTP/\S+\s+(\d{3})", lines[0].strip())
    if not m:
        raise CurlError(f"unreadable status line: {lines[0][:80]!r}")
    headers: dict[str, str] = {}
    for line in lines[1:]:
        name, sep, value = line.partition(":")
        if sep:
            headers[name.strip().lower()] = value.strip()
    return int(m.group(1)), headers


def run_curl(checked: CheckedURL, json_body: Any = None, timeout_s: float = FETCH_TIMEOUT_S) -> CurlResponse:
    """Run curl for a URL that ``check_url`` already approved. Raises ``CurlError``."""
    env = dict(os.environ)
    with tempfile.TemporaryDirectory(prefix="gtm_curl_") as tmp:
        header_path = os.path.join(tmp, "headers")
        body_path = os.path.join(tmp, "body")
        argv = curl_argv(checked, header_path, body_path, timeout_s, json_body is not None, is_proxy_configured())
        data = json.dumps(json_body).encode() if json_body is not None else b""
        try:
            proc = subprocess.run(argv, input=data, capture_output=True, timeout=timeout_s + 5, env=env, check=False)
        except FileNotFoundError as exc:
            raise CurlError(f"curl is not installed: {exc}") from exc
        except subprocess.TimeoutExpired as exc:
            raise CurlError(f"curl timed out after {timeout_s:g}s") from exc
        if proc.returncode != 0:
            detail = proc.stderr.decode(errors="replace").strip()[:200]
            raise CurlError(f"curl exit {proc.returncode}: {detail}")
        try:
            header_text = Path(header_path).read_text(errors="replace")
            body = Path(body_path).read_bytes() if os.path.exists(body_path) else b""
        except OSError as exc:
            raise CurlError(f"curl output unreadable: {exc}") from exc
    status, headers = parse_curl_headers(header_text)
    return CurlResponse(status, headers, body)


def _body_chunks(response: httpx.Response) -> Iterator[bytes]:
    """``response``'s body chunks, ending with ``DeadlineExceeded`` once the call's deadline passes. Each read's timeout
    is cut to the time left: httpcore reads the request's timeout dict on every read, so shrinking it bounds the
    read already waiting."""
    deadline = get_call_deadline()
    timeouts = response.request.extensions.get("timeout")
    chunks = response.iter_bytes()
    while True:
        if deadline is not None:
            left = deadline.remaining()
            if left <= 0:
                raise DeadlineExceeded(
                    "the tool call's time limit passed while reading the body", request=response.request
                )
            if isinstance(timeouts, dict) and timeouts.get("read") is not None:
                timeouts["read"] = min(timeouts["read"], left)
        chunk = next(chunks, None)
        if chunk is None:
            return
        yield chunk


@dataclass(frozen=True)
class SafeFetcher:
    """The SSRF-guarded fetch path: ``resolve`` maps a host and port to its addresses and ``transport`` goes into every
    ``httpx.Client`` (both are injection points for tests)."""

    resolve: Resolver = resolve_host
    transport: httpx.BaseTransport | None = None

    def check_url(self, url: str) -> CheckedURL:
        """Validate scheme, credentials, port and every resolved address of ``url``. Raises ``UnsafeURLError``; every
        address must be public, so a host with one public and one private record is refused."""
        try:
            parts = urlsplit(url.strip())
        except ValueError as exc:
            raise UnsafeURLError(f"malformed url: {exc}") from exc
        scheme = parts.scheme.lower()
        if scheme not in ("http", "https"):
            raise UnsafeURLError(f"scheme not allowed: {scheme or '(none)'}")
        if parts.username or parts.password:
            raise UnsafeURLError("credentials in url not allowed")
        host = parts.hostname
        if not host:
            raise UnsafeURLError("missing host")
        try:
            port = parts.port or (443 if scheme == "https" else 80)
        except ValueError as exc:
            raise UnsafeURLError(f"bad port: {exc}") from exc
        if port not in ALLOWED_PORTS:
            raise UnsafeURLError(f"port not allowed: {port}")
        try:
            addresses = resolve_within(self.resolve, host, port, request_timeout(DNS_TIMEOUT_S))
        except OSError as exc:
            raise HostResolutionError(host, f"cannot resolve host {host}: {exc}") from exc
        ips: list[str] = []
        for addr in addresses:
            ip = ipaddress.ip_address(addr)
            if not is_public_ip(ip):
                raise UnsafeURLError(f"host {host} resolves to non-public address {ip}")
            if str(ip) not in ips:
                ips.append(str(ip))
        if not ips:
            raise UnsafeURLError(f"host {host} has no addresses")
        return CheckedURL(url=url.strip(), scheme=scheme, host=host, port=port, ips=tuple(ips))

    def get(
        self,
        url: str,
        timeout: float = FETCH_TIMEOUT_S,
        extra_headers: dict[str, str] | None = None,
        json_body: Any = None,
    ) -> tuple[str, httpx.Response, bytes]:
        """(final_url, response, body) after following up to ``MAX_REDIRECTS`` redirects, checking every hop. The body
        stops just past the cap for its content type, so a longer body means it was cut off. ``extra_headers`` go only
        to the first URL's host; with ``json_body`` the request is a POST and a redirect is refused. Each hop's
        timeout is cut to what is left of the call's deadline, which also stops the body read. Raises
        ``UnsafeURLError`` or ``httpx.HTTPError`` (``DeadlineExceeded`` past the deadline)."""
        current = url
        first_host = urlsplit(url.strip()).hostname
        with httpx.Client(
            timeout=timeout, follow_redirects=False, trust_env=is_proxy_configured(), transport=self.transport
        ) as client:
            for _ in range(MAX_REDIRECTS + 1):
                checked = self.check_url(current)
                headers = extra_headers if checked.host == first_host else None
                response = self._pinned_request(client, checked, headers, json_body, request_timeout(timeout))
                try:
                    if response.is_redirect and json_body is not None:
                        raise UnsafeURLError("redirect in reply to a POST")
                    if response.is_redirect:
                        location = response.headers.get("location")
                        if not location:
                            raise UnsafeURLError("redirect without location")
                        current = urljoin(current, location)
                        continue
                    limit = _download_limit(content_type_of(response.headers))
                    buf = bytearray()
                    try:
                        for chunk in _body_chunks(response):
                            buf += chunk
                            if len(buf) > limit:
                                break
                    except httpx.RemoteProtocolError:
                        # Some bot walls close the connection partway through their error page; the status is what
                        # matters then.
                        if response.status_code < 400:
                            raise
                    return current, response, bytes(buf)
                finally:
                    response.close()
        raise UnsafeURLError(f"too many redirects (>{MAX_REDIRECTS})")

    def curl_request(self, url: str, json_body: Any = None, timeout_s: float = FETCH_TIMEOUT_S) -> CurlResponse:
        """Check ``url`` against the SSRF rules, then request it with curl. Raises ``UnsafeURLError`` or
        ``CurlError``."""
        return run_curl(self.check_url(url), json_body=json_body, timeout_s=timeout_s)

    def _pinned_request(
        self,
        client: httpx.Client,
        checked: CheckedURL,
        extra_headers: dict[str, str] | None,
        json_body: Any,
        timeout: float,
    ) -> httpx.Response:
        """Send ``checked.url`` (a POST of ``json_body`` when given) to the checked address with the original Host
        header and SNI, so a second DNS answer cannot move the connection. A configured proxy resolves the host itself,
        so pinning is impossible there and only the pre-flight check applies."""
        method = "GET" if json_body is None else "POST"
        headers = {
            "User-Agent": BROWSER_UA,
            "Accept": "text/html,application/xhtml+xml,text/plain;q=0.9,*/*;q=0.5",
            "Accept-Language": "en-US,en;q=0.8",
            **(extra_headers or {}),
        }
        if is_proxy_configured():
            request = client.build_request(method, checked.url, headers=headers, json=json_body, timeout=timeout)
            return client.send(request, stream=True)
        parts = urlsplit(checked.url)
        ip = checked.ips[0]
        ip_host = f"[{ip}]" if ":" in ip else ip
        default_port = 443 if checked.scheme == "https" else 80
        netloc = ip_host if checked.port == default_port else f"{ip_host}:{checked.port}"
        pinned_url = urlunsplit((parts.scheme, netloc, parts.path or "/", parts.query, ""))
        host_header = checked.host if checked.port == default_port else f"{checked.host}:{checked.port}"
        request = client.build_request(
            method,
            pinned_url,
            headers={**headers, "Host": host_header},
            json=json_body,
            timeout=timeout,
            extensions={"sni_hostname": checked.host},
        )
        try:
            return client.send(request, stream=True)
        except httpx.InvalidURL as exc:
            # A Location header httpx cannot parse raises InvalidURL, which is not an HTTPError, so a caller that
            # handles a failed fetch would otherwise crash on it.
            raise httpx.RemoteProtocolError(f"malformed redirect: {exc}", request=request) from exc
