"""Verify the READY record of the process we launched. Never act on a reported PID.

Windows venv redirectors launch a real interpreter below Popen.pid. Unix uses
exact equality. Check the loopback endpoint and a bounded live instance proof
before reporting success. The proof does not run inference or warm the cache.
"""
from __future__ import annotations

import hmac
import re

from strata_control.runtime import _ready_pid_is_child


def owned_port(rec, child_pid: int, expected_port: int = 0) -> int:
    if not isinstance(rec, dict) or not _ready_pid_is_child(rec.get("pid"), child_pid):
        raise RuntimeError("READY did not originate from the launched process tree")
    port = rec.get("bound_port")
    if (rec.get("bound_host") != "127.0.0.1" or type(port) is not int or not 1 <= port <= 65535
            or (expected_port and port != expected_port)):
        raise RuntimeError("READY reported an unexpected loopback endpoint")
    if not isinstance(rec.get("instance_id"), str) or not re.fullmatch(r"[a-f0-9]{32}", rec["instance_id"]):
        raise RuntimeError("READY instance ID is invalid")
    return port


def check_live(rec, live, expected_attestation):
    instance = live.get("instance") if isinstance(live, dict) else None
    if not isinstance(instance, dict) or instance.get("id") != rec["instance_id"]:
        raise RuntimeError("READY and live server instance differ")
    mac = instance.get("launch_attestation")
    if not isinstance(mac, str) or not re.fullmatch(r"[a-f0-9]{64}", mac) or not hmac.compare_digest(mac, expected_attestation):
        raise RuntimeError("server did not attest the launched config and arguments")


def live_port(rec, child_pid, expected_port, cfg, env, expected_attestation, timeout):
    from serve.server_parts.http_api import api_key_of, explicit_no_key, key_list
    from strata_control.readiness import _request, ReadinessError
    port = owned_port(rec, child_pid, expected_port)
    if (rec.get("api_state") != "ready" or rec.get("model_state") not in ("ready", "unloaded")
            or rec.get("model_id") != cfg.get("model_name")):
        raise RuntimeError("READY did not name the intended model in an allowed state")
    # Mirror server policy, including read-only telemetry credentials. Never write the key.
    raw = env.get("STRATA_API_KEY") or cfg.get("api_key", "")
    keys = [] if explicit_no_key(raw) else key_list(api_key_of(raw))
    if not keys:
        keys = key_list(api_key_of(env.get("STRATA_TELEMETRY_KEY") or cfg.get("telemetry_read_key", "")))
    try:
        live = _request("127.0.0.1", port, "GET", "/v1/telemetry", keys[0] if keys else None, timeout)
    except ReadinessError as e:
        raise RuntimeError("could not verify live server: " + str(e)) from None
    check_live(rec, live, expected_attestation)
    model = live.get("model")
    if not isinstance(model, dict) or model.get("id") != cfg.get("model_name"):
        raise RuntimeError("live server does not report the configured model")
    return port
