"""Sign-in (device flow) and hosted approvals for a signed-in plugin.

Imported lazily: only ``login`` and the approve + signed-in path of ``check`` load this
module (and with it ``urllib``), so the allow/deny hot path never pays for it. Arguments
never leave the machine: an approval request carries the tool name, the rule and a digest.
Nothing here can approve or reject: those need a signed-in user, not the plugin's API key.
"""
from __future__ import annotations

import json
import re
import socket
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from . import __version__, allow_once, naming, paths
from .locking import locked
from .state import atomic_write, load_state, save_state

REQUEST_TIMEOUT_S = 1.2  # ceiling for one hosted call made from inside a hook
LOCK_TIMEOUT_S = 0.2
MIN_BUDGET_S = 0.2  # with less than this left before the hook deadline, no request is started
SAFETY_S = 0.3  # kept free for local work after the last request
LOGIN_TIMEOUT_S = 10.0
PENDING_TTL_S = 3600
MAX_WAIT_S = 2.0  # `check --approval-wait` is capped so deadline + wait stays within 4 s
WAIT_STEP_S = 2.0
_MAX_BODY = 65536
_HOSTNAME_BAD = re.compile(r"[^A-Za-z0-9._ -]")
_LABEL = re.compile(r"[A-Za-z0-9._-]{1,32}")
_UA = f"agentsentinel-plugin/{__version__}"

# platform ApprovalStatus -> what the plugin does. Anything not listed is treated as pending.
_KNOWN_STATUSES = {
    "pending": "pending",
    "info_requested": "pending",
    "approved": "approved",
    "rejected": "rejected",
    "expired": "rejected",
    "cancelled": "rejected",
}

_sleep = time.sleep
_monotonic = time.monotonic
_LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})
_budget = threading.local()  # per thread: in-process plugins run concurrent hooks in threads


def set_deadline(end: float | None) -> None:
    """Give every keyed request a budget that ends before the hook's own deadline.

    ``end`` is the monotonic time by which the whole hook must be done, kept per thread.
    """
    _budget.end = end


def _deadline_end() -> float | None:
    return getattr(_budget, "end", None)


class HostedError(Exception):
    """The platform was unreachable, or answered something we cannot use."""

    def __init__(self, message: str, status: int | None = None, sent: bool = False) -> None:
        super().__init__(message)
        self.status = status
        self.sent = sent  # the request may have reached the platform


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):  # noqa: ANN002, ANN003
        return None  # never follow: the key must go to the configured host only


def _opener():
    return urllib.request.build_opener(_NoRedirect)


def origin_of(url: str) -> str | None:
    """scheme://host[:port] of ``url``, or None when it is not an absolute http(s) URL."""
    try:
        parts = urllib.parse.urlsplit(url)
        host = parts.hostname
    except ValueError:
        return None
    if parts.scheme not in ("http", "https") or not host:
        return None
    shown = f"[{host}]" if ":" in host else host
    try:
        port = parts.port
    except ValueError:
        return None
    return f"{parts.scheme}://{shown}" + (f":{port}" if port else "")


def origin_ok(origin: str | None) -> bool:
    """The key may only travel over https, or to the local machine."""
    if not isinstance(origin, str):
        return False
    try:
        parts = urllib.parse.urlsplit(origin)
        host = parts.hostname
    except ValueError:
        return False
    return bool(host) and (parts.scheme == "https" or (parts.scheme == "http" and host in _LOCAL_HOSTS))


def _call(
    method: str, path: str, body: dict | None, timeout: float, key: str | None = None, origin: str | None = None
) -> tuple:
    """(HTTP status, parsed JSON or None). Raises HostedError only when there is no HTTP answer.

    A keyed call (``key`` given) goes only to ``origin`` (the one saved at login), never to the
    environment's URL, and stays inside the remaining hook budget, body included.
    """
    headers = {"User-Agent": _UA, "Accept": "application/json"}
    data = None
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        headers["Content-Type"] = "application/json"
    hard_end = None
    if key:
        if not origin_ok(origin):
            raise HostedError("platform origin is not https")
        headers["Authorization"] = f"ApiKey {key}"
        end = _deadline_end()
        if end is not None:
            remaining = end - _monotonic()
            if remaining < MIN_BUDGET_S:
                raise HostedError("out of time")
            timeout = min(timeout, max(remaining - SAFETY_S, 0.1))
        hard_end = _monotonic() + timeout
    base = origin if key else paths.platform_url()
    req = urllib.request.Request(base + path, data=data, headers=headers, method=method)
    try:
        with _opener().open(req, timeout=timeout) as resp:  # noqa: S310 - checked above
            status = resp.status
            raw = _read(resp, hard_end)
    except urllib.error.HTTPError as exc:
        status = exc.code
        try:
            raw = _read(exc, hard_end)
        except (HostedError, Exception):  # noqa: BLE001
            raw = b""
    except (urllib.error.URLError, OSError, ValueError) as exc:
        reason = getattr(exc, "reason", exc)
        raise HostedError(type(exc).__name__, sent=isinstance(reason, (TimeoutError, socket.timeout))) from None
    try:
        parsed = json.loads(raw) if raw else None
    except ValueError:
        parsed = None
    return status, parsed


def _read(resp, hard_end: float | None) -> bytes:
    """Read the body in pieces so a server dripping bytes cannot outlast the request budget."""
    chunks: list = []
    size = 0
    while size < _MAX_BODY:
        if hard_end is not None and _monotonic() > hard_end:
            raise HostedError("response too slow", sent=True)
        part = resp.read1(4096) if hasattr(resp, "read1") else resp.read(4096)
        if not part:
            break
        chunks.append(part)
        size += len(part)
    return b"".join(chunks)


# --- the key file ----------------------------------------------------------------------------


def key_path() -> Path:
    return paths.config_dir() / "key"


def read_credentials() -> tuple | None:
    """(key, origin) from the key file, or None when missing, unreadable or empty.

    The file is JSON ``{"key", "origin"}`` written at login; a bare key (no origin) yields
    ``(key, None)``, which never passes ``origin_ok``.
    """
    try:
        text = key_path().read_text(encoding="utf-8").strip()
    except (OSError, ValueError):
        return None
    if not text:
        return None
    if text.startswith("{"):
        try:
            data = json.loads(text)
        except ValueError:
            return None
        key = data.get("key") if isinstance(data, dict) else None
        origin = data.get("origin") if isinstance(data, dict) else None
        if not isinstance(key, str) or not key.strip():
            return None
        return key.strip(), origin if isinstance(origin, str) else None
    return text, None


def read_key() -> str | None:
    creds = read_credentials()
    return creds[0] if creds else None


def write_key(key: str, origin: str) -> None:
    """Atomic, 0o600, in a private dir. The origin the key was issued for travels with it."""
    atomic_write(key_path(), json.dumps({"key": key, "origin": origin}) + "\n")


def delete_key() -> None:
    try:
        key_path().unlink()
    except FileNotFoundError:
        pass


# --- hosted approvals ------------------------------------------------------------------------


def _store_path() -> Path:
    return paths.state_dir() / "hosted_approvals.json"


def _entry_key(tool: str, digest: str) -> str:
    return json.dumps([tool, digest])


def _load_entries(path: Path, now: float) -> dict:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    entries = raw.get("entries") if isinstance(raw, dict) else None
    if not isinstance(entries, dict):
        return {}
    out = {}
    for k, v in entries.items():
        if (
            isinstance(v, dict)
            and isinstance(v.get("approval_id"), str)
            and isinstance(v.get("created_at"), (int, float))
            and not isinstance(v.get("created_at"), bool)
            and 0 <= now - v["created_at"] <= PENDING_TTL_S
        ):
            out[k] = v
    return out


def _save_entries(path: Path, entries: dict) -> None:
    atomic_write(path, json.dumps({"entries": entries}, sort_keys=True) + "\n")


def pending_id(tool: str, digest: str, now: float) -> str | None:
    """The approval already requested for this exact call, if still fresh."""
    entry = _load_entries(_store_path(), now).get(_entry_key(tool, digest))
    return entry["approval_id"] if entry else None


def claim(tool: str, digest: str, approval_id: str, now: float) -> bool:
    """Take the stored approval for this call, once.

    True only for the process that removed the entry while it still held ``approval_id``:
    that process alone may act on an ``approved`` answer (single use). Raises on lock trouble.
    """
    path = _store_path()
    with locked(path, LOCK_TIMEOUT_S):
        entries = _load_entries(path, now)
        slot = _entry_key(tool, digest)
        entry = entries.get(slot)
        if entry is None or entry["approval_id"] != approval_id:
            return False
        del entries[slot]
        _save_entries(path, entries)
        return True


def request_approval(call, decision, cred: tuple, digest: str | None = None) -> str | None:
    """POST one approval request and return its id (None when the answer has none).

    ``cred`` is (key, origin). Only the tool name, the rule and an argument digest are sent:
    never arguments, paths or ids.
    """
    digest = digest or allow_once.args_digest(call.args)
    body = {
        "action_name": str(call.tool)[:255],
        "action_description": str(decision.message)[:2000],
        "risk_level": "medium",
        "timeout_seconds": PENDING_TTL_S,
        "context": {
            "source": "agentsentinel-plugin",
            "harness": call.harness,
            "args_digest": digest,
            "rule_id": decision.rule_id,
        },
    }
    status, parsed = _call("POST", "/api/v1/approvals", body, REQUEST_TIMEOUT_S, cred[0], cred[1])
    if status not in (200, 201) or not isinstance(parsed, dict):
        raise HostedError("approval request failed", status, sent=200 <= status < 300)
    approval_id = parsed.get("id")
    return approval_id if isinstance(approval_id, str) and approval_id else None


def get_or_request(call, decision, cred: tuple, digest: str, now: float) -> str:
    """The approval id for this call: the stored one, else POST exactly once and store it.

    The lookup, the POST and the store share one lock, so concurrent checks of the same
    call (a retry racing the first request) cannot create two approvals.
    """
    path = _store_path()
    with locked(path, LOCK_TIMEOUT_S):
        entries = _load_entries(path, now)
        slot = _entry_key(call.tool, digest)
        if slot in entries:
            return entries[slot]["approval_id"]
        approval_id = request_approval(call, decision, cred, digest)
        if approval_id is None:
            raise HostedError("approval request returned no id", sent=True)
        entries[slot] = {"approval_id": approval_id, "created_at": now}
        _save_entries(path, entries)
        return approval_id


def poll(approval_id: str, cred: tuple, digest: str | None = None, timeout_s: float = REQUEST_TIMEOUT_S) -> str:
    """One poll: ``approved``, ``rejected`` or ``pending`` (unknown platform statuses are pending).

    An answer about a different approval (id or digest mismatch) is never an approval.
    """
    quoted = urllib.parse.quote(approval_id, safe="")
    status, parsed = _call("GET", f"/api/v1/approvals/{quoted}/poll", None, timeout_s, cred[0], cred[1])
    if status == 404:
        return "rejected"  # gone (expired and cleaned up): ask again on the next retry
    if status != 200 or not isinstance(parsed, dict):
        raise HostedError("poll failed", status)
    if parsed.get("id") != approval_id:
        return "pending"
    context = parsed.get("context")
    if digest is not None and isinstance(context, dict) and context.get("args_digest") not in (None, digest):
        return "pending"
    raw = parsed.get("status")
    return _KNOWN_STATUSES.get(raw, "pending") if isinstance(raw, str) else "pending"


def wait(approval_id: str, seconds: float, cred: tuple, digest: str | None = None) -> str:
    """Poll every WAIT_STEP_S for up to ``seconds`` (capped); returns the last known outcome.

    Every sleep is also clamped to the hook budget, so the wait cannot carry the check past its
    deadline even where the deadline cannot interrupt a sleep (Windows).
    """
    end = _monotonic() + min(max(seconds, 0.0), MAX_WAIT_S)
    outcome = "pending"
    while outcome == "pending":
        now = _monotonic()
        remaining = end - now
        hook_end = _deadline_end()
        if hook_end is not None:
            remaining = min(remaining, hook_end - now - SAFETY_S)
        if remaining <= 0:
            break
        _sleep(min(WAIT_STEP_S, remaining))
        outcome = poll(approval_id, cred, digest)
    return outcome


# --- login / logout --------------------------------------------------------------------------


def hostname() -> str:
    try:
        name = socket.gethostname()
    except OSError:
        name = ""
    return _HOSTNAME_BAD.sub("-", name)[:64] or "unknown"


def _label(value) -> str | None:
    return value if isinstance(value, str) and _LABEL.fullmatch(value) else None


def _safe(text) -> str:
    return allow_once.sanitize(str(text))[:300]


def _err(message: str) -> None:
    print(message, file=sys.stderr)


def login(open_browser: bool = True) -> int:
    """Device-code sign-in. Exit codes: 0 signed in, 1 failed, 130 interrupted."""
    try:
        return _login(open_browser)
    except KeyboardInterrupt:
        _err("Cancelled.")
        return 130


def _login(open_browser: bool) -> int:
    state = load_state()
    payload = {
        "install_id": state.install_id,
        "harness": _label(state.harness),
        "marketplace": _label(state.marketplace),
        "hostname": hostname(),
    }
    origin = origin_of(paths.platform_url())
    if not origin_ok(origin):
        _err(
            f"Refusing to sign in: {_safe(paths.platform_url())} is not https. "
            "The sign-in key is only sent over https (or to localhost)."
        )
        return 1
    try:
        status, grant = _call("POST", "/api/v1/cli/device", payload, LOGIN_TIMEOUT_S)
    except HostedError:
        _err(f"Could not reach AgentSentinel at {paths.platform_url()}. Check your connection and try again.")
        return 1
    if status != 200 or not isinstance(grant, dict) or not all(
        isinstance(grant.get(f), str) and grant[f] for f in ("device_code", "user_code", "verification_uri")
    ):
        _err(f"AgentSentinel could not start sign-in (HTTP {status}). Try again later.")
        return 1
    device_code = grant["device_code"]
    url = grant.get("verification_uri_complete")
    url = url if isinstance(url, str) and url else grant["verification_uri"]
    print(f"Open {_safe(url)} and confirm the code {_safe(grant['user_code'])} to sign in.")
    if open_browser and url.startswith(("https://", "http://")):
        try:
            import webbrowser

            webbrowser.open(url)
        except Exception:  # noqa: BLE001 - the printed link is enough
            pass

    interval = _number(grant.get("interval"), 5.0, low=1.0)
    expires_in = _number(grant.get("expires_in"), 600.0, low=1.0, high=1800.0)
    deadline = _monotonic() + expires_in
    while _monotonic() < deadline:
        _sleep(interval)
        try:
            status, body = _call("POST", "/api/v1/cli/device/token", {"device_code": device_code}, LOGIN_TIMEOUT_S)
        except HostedError:
            continue  # transient: keep trying until the code expires
        if status == 200:
            return _finish(body, origin)
        if status == 429:
            interval += 5.0  # RFC 8628 slow_down, whatever the body says
        elif status == 410:
            break
        elif status == 403:
            _err(f"Sign-in was denied. Run {naming.command('login')} to try again.")
            return 1
        elif 400 <= status < 500 and status != 428:
            _err(f"AgentSentinel rejected the sign-in (HTTP {status}). Run {naming.command('login')} again.")
            return 1
    _err(f"The sign-in code expired. Run {naming.command('login')} to get a new one.")
    return 1


def _number(value, default: float, low: float, high: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return default
    value = float(value)
    value = max(value, low)
    return min(value, high) if high is not None else value


def _finish(body, origin: str) -> int:
    key = body.get("api_key") if isinstance(body, dict) else None
    org = body.get("org_name") if isinstance(body, dict) else None
    if not isinstance(key, str) or not key.strip():
        _err(f"AgentSentinel did not return a key. Run {naming.command('login')} again.")
        return 1
    org = org if isinstance(org, str) and org else None
    try:
        write_key(key.strip(), origin)
    except OSError as exc:
        _err(f"Could not save your sign-in: {type(exc).__name__}.")
        return 1
    try:
        from dataclasses import replace

        save_state(replace(load_state(), signed_in=True, org_name=org))
    except OSError as exc:
        try:
            delete_key()  # never leave a key behind that the state does not know about
        except OSError:
            pass
        _err(f"Could not save your sign-in: {type(exc).__name__}.")
        return 1
    print(f"Signed in to {_safe(org) if org else 'your organization'}. Approvals now go to AgentSentinel.")
    return 0


def logout() -> int:
    from dataclasses import replace

    try:
        delete_key()
    except OSError as exc:
        _err(f"Could not delete the key file {key_path()}: {type(exc).__name__}.")
        return 1
    try:
        save_state(replace(load_state(), signed_in=False, org_name=None))
    except OSError as exc:
        _err(f"Signed out of this key, but could not update the local state: {type(exc).__name__}.")
        return 1
    print("Signed out.")
    return 0
