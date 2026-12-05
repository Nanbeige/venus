"""Network policy validation and compilation to TCloud Sandbox ``filter.Policy`` wire format.

Supports three input forms in Venus YAML / TCloudSandboxConfig:
1. High-level semantic mode (recommended):
   ``{"mode": "offline", "allow_cidrs": ["10.0.0.0/8"], "allow_hosts": [...], "block_code": 503, "block_body": "Network disabled"}``
2. Native TCloud OpenAPI ``additional.networkPolicy`` (``filter.Policy``):
   ``{"defaultAction": "block" | "pass", "rules": [{"id": ..., "match": {...}, "action": "pass" | "block" | "inject", ...}]}``
3. Legacy Venus egress/default_action format (auto-translated to TCloud ``filter.Policy``):
   ``{"default_action": "deny" | "allow", "egress": [{"host": ..., "cidr": ..., "ports": [...], "action": "allow" | "deny"}]}``
"""

from __future__ import annotations

import copy
import ipaddress
import os
import re
from collections.abc import Callable, Mapping
from typing import Any

DEFAULT_OFFLINE_BLOCK_CODE = 503
DEFAULT_OFFLINE_BLOCK_BODY = "Network disabled"

_CONTROL_CHAR_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_WHITESPACE_RE = re.compile(r"\s")

_MODE_KEYS = frozenset({"mode", "allow_cidrs", "allow_hosts", "block_code", "block_body"})
_VALID_MODES = frozenset({"offline", "allowlist", "unrestricted"})

_NATIVE_TOP_KEYS = frozenset({"defaultAction", "rules"})
_NATIVE_RULE_KEYS = frozenset({"id", "match", "action", "upstream", "block", "inject"})
_NATIVE_MATCH_KEYS = frozenset({"host", "path", "cidrs", "port", "method"})
_NATIVE_ACTIONS = frozenset({"pass", "block", "inject"})
_NATIVE_DEFAULT_ACTIONS = frozenset({"pass", "block"})
_NATIVE_UPSTREAM_PROTOCOLS = frozenset({"http", "https"})

_LEGACY_TOP_KEYS = frozenset({"cluster", "egress", "ingress", "default_action"})
_LEGACY_RULE_KEYS = frozenset({"cidr", "host", "ports", "action"})
_DEFAULT_CLUSTER_LABEL_KEY = "cluster"

ErrorFactory = Callable[[str, str], Exception] | None


def _make_error(error_factory: ErrorFactory, path: str, message: str) -> Exception:
    return error_factory(path, message) if error_factory is not None else ValueError(f"{path}: {message}")


def _reject_unknown_keys(mapping: Mapping[str, Any], allowed: frozenset[str], path: str, ef: ErrorFactory) -> None:
    unknown = sorted(set(mapping.keys()) - allowed)
    if unknown:
        raise _make_error(ef, path, f"unknown key(s): {', '.join(unknown)}")


def _validate_cidr_or_ip(value: Any, path: str, ef: ErrorFactory) -> str:
    if not isinstance(value, str) or not value.strip():
        raise _make_error(ef, path, "must be a non-empty IP or CIDR string")
    raw = value.strip()
    try:
        ipaddress.ip_network(raw, strict=False)
    except ValueError as exc:
        raise _make_error(ef, path, f"invalid IP/CIDR {raw!r}: {exc}") from exc
    return raw


def _validate_host(value: Any, path: str, ef: ErrorFactory) -> str:
    if not isinstance(value, str) or not value.strip():
        raise _make_error(ef, path, "must be a non-empty host string")
    raw = value.strip()
    if _CONTROL_CHAR_RE.search(raw) or _WHITESPACE_RE.search(raw):
        raise _make_error(ef, path, f"invalid host {raw!r}: must not contain whitespace or control chars")
    return raw


def _validate_int_range(value: Any, lo: int, hi: int, label: str, path: str, ef: ErrorFactory) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not (lo <= value <= hi):
        raise _make_error(ef, path, f"{label} must be an integer in [{lo}, {hi}], got {value!r}")
    return value


def _validate_port(value: Any, path: str, ef: ErrorFactory) -> int:
    return _validate_int_range(value, 1, 65535, "port", path, ef)


def _validate_http_code(value: Any, path: str, ef: ErrorFactory) -> int:
    return _validate_int_range(value, 100, 599, "HTTP status code", path, ef)


def _detect_format(policy: Mapping[str, Any], path: str, ef: ErrorFactory) -> str:
    keys = set(policy.keys())
    if not keys:
        return "empty"
    candidates = [
        ("mode", _MODE_KEYS),
        ("native", _NATIVE_TOP_KEYS),
        ("legacy", _LEGACY_TOP_KEYS),
    ]
    matched = [(name, allowed) for name, allowed in candidates if keys & allowed]
    if len(matched) > 1:
        raise _make_error(
            ef,
            path,
            "cannot mix high-level mode keys, native TCloud keys (defaultAction/rules), and legacy keys (default_action/egress)",
        )
    if not matched:
        raise _make_error(ef, path, f"unknown key(s): {', '.join(sorted(keys))}")
    fmt, allowed = matched[0]
    _reject_unknown_keys(policy, allowed, path, ef)
    return fmt


def _validate_mode_policy(policy: Mapping[str, Any], path: str, ef: ErrorFactory) -> None:
    mode_raw = policy.get("mode")
    if not isinstance(mode_raw, str) or mode_raw.strip().lower() not in _VALID_MODES:
        raise _make_error(ef, f"{path}.mode", f"must be one of {sorted(_VALID_MODES)}, got {mode_raw!r}")
    mode = mode_raw.strip().lower()

    allow_cidrs = policy.get("allow_cidrs")
    if allow_cidrs is not None:
        if not isinstance(allow_cidrs, (list, tuple)):
            raise _make_error(ef, f"{path}.allow_cidrs", "must be a list of IP/CIDR strings")
        for idx, item in enumerate(allow_cidrs):
            _validate_cidr_or_ip(item, f"{path}.allow_cidrs[{idx}]", ef)

    allow_hosts = policy.get("allow_hosts")
    if allow_hosts is not None:
        if not isinstance(allow_hosts, (list, tuple)):
            raise _make_error(ef, f"{path}.allow_hosts", "must be a list of host strings")
        for idx, item in enumerate(allow_hosts):
            _validate_host(item, f"{path}.allow_hosts[{idx}]", ef)

    if policy.get("block_code") is not None:
        _validate_http_code(policy["block_code"], f"{path}.block_code", ef)
    if policy.get("block_body") is not None:
        body = policy["block_body"]
        if not isinstance(body, str) or _CONTROL_CHAR_RE.search(body):
            raise _make_error(ef, f"{path}.block_body", "must be a plain string without control chars")
    if mode == "unrestricted" and (
        allow_cidrs or allow_hosts or policy.get("block_code") is not None or policy.get("block_body") is not None
    ):
        raise _make_error(
            ef,
            path,
            "mode='unrestricted' cannot be combined with allow_cidrs, allow_hosts, block_code, or block_body",
        )


def _validate_native_match(match: Any, mpath: str, ef: ErrorFactory) -> None:
    if not isinstance(match, Mapping):
        raise _make_error(ef, mpath, "is required and must be a mapping")
    _reject_unknown_keys(match, _NATIVE_MATCH_KEYS, mpath, ef)
    if "host" in match:
        _validate_host(match["host"], f"{mpath}.host", ef)
    if "path" in match and (not isinstance(match["path"], str) or not match["path"].strip()):
        raise _make_error(ef, f"{mpath}.path", "must be a non-empty string")
    if "cidrs" in match:
        cidrs = match["cidrs"]
        if not isinstance(cidrs, (list, tuple)) or not cidrs:
            raise _make_error(ef, f"{mpath}.cidrs", "must be a non-empty list of IP/CIDR strings")
        for cidx, cidr in enumerate(cidrs):
            _validate_cidr_or_ip(cidr, f"{mpath}.cidrs[{cidx}]", ef)
    if "port" in match:
        _validate_port(match["port"], f"{mpath}.port", ef)
    if "method" in match:
        methods = match["method"]
        if (
            not isinstance(methods, (list, tuple))
            or not methods
            or not all(isinstance(m, str) and m.strip() for m in methods)
        ):
            raise _make_error(ef, f"{mpath}.method", "must be a non-empty list of HTTP methods")


def _validate_native_rule(rule: Any, rpath: str, ef: ErrorFactory) -> None:
    if not isinstance(rule, Mapping):
        raise _make_error(ef, rpath, f"expected mapping, got {type(rule).__name__}")
    _reject_unknown_keys(rule, _NATIVE_RULE_KEYS, rpath, ef)
    if "id" in rule and (not isinstance(rule["id"], str) or not rule["id"].strip()):
        raise _make_error(ef, f"{rpath}.id", "must be a non-empty string")
    _validate_native_match(rule.get("match"), f"{rpath}.match", ef)

    action = rule.get("action")
    if not isinstance(action, str) or action not in _NATIVE_ACTIONS:
        raise _make_error(ef, f"{rpath}.action", f"must be one of {sorted(_NATIVE_ACTIONS)}, got {action!r}")

    if rule.get("upstream") is not None:
        up = rule["upstream"]
        if not isinstance(up, Mapping):
            raise _make_error(ef, f"{rpath}.upstream", "must be a mapping")
        _reject_unknown_keys(up, frozenset({"protocol", "port"}), f"{rpath}.upstream", ef)
        if "protocol" in up and up["protocol"] not in _NATIVE_UPSTREAM_PROTOCOLS:
            raise _make_error(ef, f"{rpath}.upstream.protocol", f"must be one of {sorted(_NATIVE_UPSTREAM_PROTOCOLS)}")
        if "port" in up:
            _validate_port(up["port"], f"{rpath}.upstream.port", ef)

    if rule.get("block") is not None:
        blk = rule["block"]
        if not isinstance(blk, Mapping):
            raise _make_error(ef, f"{rpath}.block", "must be a mapping")
        _reject_unknown_keys(blk, frozenset({"code", "body"}), f"{rpath}.block", ef)
        if "code" in blk:
            _validate_http_code(blk["code"], f"{rpath}.block.code", ef)
        if "body" in blk and not isinstance(blk["body"], str):
            raise _make_error(ef, f"{rpath}.block.body", "must be a string")

    if action == "inject" and not isinstance(rule.get("inject"), Mapping):
        raise _make_error(ef, f"{rpath}.inject", "is required when action='inject'")


def _validate_native_policy(policy: Mapping[str, Any], path: str, ef: ErrorFactory) -> None:
    if "defaultAction" in policy:
        da = policy["defaultAction"]
        if not isinstance(da, str) or da not in _NATIVE_DEFAULT_ACTIONS:
            raise _make_error(
                ef, f"{path}.defaultAction", f"must be one of {sorted(_NATIVE_DEFAULT_ACTIONS)}, got {da!r}"
            )
    rules = policy.get("rules")
    if not isinstance(rules, (list, tuple)):
        raise _make_error(ef, f"{path}.rules", "is required and must be a list of rule mappings")
    for idx, rule in enumerate(rules):
        _validate_native_rule(rule, f"{path}.rules[{idx}]", ef)


def _validate_legacy_rule(rule: Any, rpath: str, ef: ErrorFactory) -> None:
    if not isinstance(rule, Mapping):
        raise _make_error(ef, rpath, f"expected mapping, got {type(rule).__name__}")
    _reject_unknown_keys(rule, _LEGACY_RULE_KEYS, rpath, ef)
    if not rule.get("cidr") and not rule.get("host"):
        raise _make_error(ef, rpath, "rule requires either 'cidr' or 'host'")
    if rule.get("cidr"):
        _validate_cidr_or_ip(rule["cidr"], f"{rpath}.cidr", ef)
    if rule.get("host"):
        _validate_host(rule["host"], f"{rpath}.host", ef)
    if "action" in rule and rule["action"] not in {"allow", "deny"}:
        raise _make_error(ef, f"{rpath}.action", "must be 'allow' or 'deny'")
    if "ports" in rule:
        ports = rule["ports"]
        if not isinstance(ports, (list, tuple)) or not all(
            isinstance(p, int) and not isinstance(p, bool) and 1 <= p <= 65535 for p in ports
        ):
            raise _make_error(ef, f"{rpath}.ports", "must be a list of integers in [1, 65535]")


def _validate_legacy_policy(policy: Mapping[str, Any], path: str, ef: ErrorFactory) -> None:
    if "default_action" in policy and policy["default_action"] not in {"allow", "deny"}:
        raise _make_error(ef, f"{path}.default_action", "must be 'allow' or 'deny'")
    if policy.get("ingress"):
        raise _make_error(
            ef, f"{path}.ingress", "legacy 'ingress' rules are not supported by the egress policy compiler"
        )
    if "cluster" in policy:
        raise _make_error(
            ef, f"{path}.cluster", "cluster routing must be configured under sandbox.labels, not network_policy"
        )
    rules = policy.get("egress")
    if rules is not None:
        if not isinstance(rules, (list, tuple)):
            raise _make_error(ef, f"{path}.egress", "must be a list of rules")
        for idx, rule in enumerate(rules):
            _validate_legacy_rule(rule, f"{path}.egress[{idx}]", ef)


def validate_network_policy(
    policy: Mapping[str, Any],
    path: str = "network_policy",
    *,
    error_factory: ErrorFactory = None,
) -> str:
    """Validate a network_policy mapping and return its detected format name."""
    if not isinstance(policy, Mapping):
        raise _make_error(error_factory, path, f"expected mapping, got {type(policy).__name__}")
    fmt = _detect_format(policy, path, error_factory)
    validators = {
        "mode": _validate_mode_policy,
        "native": _validate_native_policy,
        "legacy": _validate_legacy_policy,
    }
    validator = validators.get(fmt)
    if validator is not None:
        validator(policy, path, error_factory)
    return fmt


def cluster_label_keys() -> tuple[str, ...]:
    """Return accepted cluster label keys (configurable via ``VENUS_NETWORK_POLICY_CLUSTER_LABEL``)."""
    configured = os.environ.get("VENUS_NETWORK_POLICY_CLUSTER_LABEL", "").strip()
    if configured and configured != _DEFAULT_CLUSTER_LABEL_KEY:
        return (configured, _DEFAULT_CLUSTER_LABEL_KEY)
    return (_DEFAULT_CLUSTER_LABEL_KEY,)


def ensure_network_policy_cluster_label(
    labels: Mapping[str, Any] | None,
    path: str = "sandbox",
    *,
    error_factory: ErrorFactory = None,
) -> str:
    """Verify sandbox labels carry a non-empty cluster routing label when network_policy is set."""
    accepted = cluster_label_keys()
    if isinstance(labels, Mapping):
        for key in accepted:
            value = labels.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
    expected = " or ".join(repr(k) for k in accepted)
    raise _make_error(error_factory, f"{path}.labels", f"network_policy requires a non-empty {expected} label")


def _catch_all_block_rules(code: int, body: str) -> list[dict[str, Any]]:
    block_cfg = {"code": int(code), "body": str(body)}
    return [
        {"id": "block-all-hosts", "match": {"host": "*"}, "action": "block", "block": dict(block_cfg)},
        {
            "id": "block-all-cidrs",
            "match": {"cidrs": ["0.0.0.0/0", "::/0"]},
            "action": "block",
            "block": dict(block_cfg),
        },
    ]


def _compile_mode_policy(policy: Mapping[str, Any]) -> dict[str, Any] | None:
    if str(policy["mode"]).strip().lower() == "unrestricted":
        return None
    rules: list[dict[str, Any]] = []
    allow_cidrs = [str(c).strip() for c in (policy.get("allow_cidrs") or [])]
    if allow_cidrs:
        rules.append({"id": "allow-cidrs", "match": {"cidrs": allow_cidrs}, "action": "pass"})
    for idx, host in enumerate(str(h).strip() for h in (policy.get("allow_hosts") or [])):
        rules.append({"id": f"allow-host-{idx}", "match": {"host": host}, "action": "pass"})
    code = DEFAULT_OFFLINE_BLOCK_CODE if policy.get("block_code") is None else int(policy["block_code"])
    body = DEFAULT_OFFLINE_BLOCK_BODY if policy.get("block_body") is None else str(policy["block_body"])
    rules.extend(_catch_all_block_rules(code, body))
    return {"defaultAction": "block", "rules": rules}


def _compile_legacy_policy(policy: Mapping[str, Any]) -> dict[str, Any]:
    raw_default = policy.get("default_action")
    if raw_default is None:
        egress_rules = policy.get("egress") or []
        has_allow = any(rule.get("action", "allow") != "deny" for rule in egress_rules)
        default_action = "block" if (has_allow or not egress_rules) else "pass"
    else:
        default_action = "block" if raw_default == "deny" else "pass"
    rules: list[dict[str, Any]] = []
    for idx, rule in enumerate(policy.get("egress") or []):
        action = "block" if rule.get("action") == "deny" else "pass"
        base_match: dict[str, Any] = {}
        if rule.get("host"):
            base_match["host"] = str(rule["host"]).strip()
        if rule.get("cidr"):
            base_match["cidrs"] = [str(rule["cidr"]).strip()]
        ports = list(rule.get("ports") or [])
        if ports:
            for port in ports:
                rules.append(
                    {"id": f"egress-{idx}-p{port}", "match": {**base_match, "port": int(port)}, "action": action}
                )
        else:
            rules.append({"id": f"egress-{idx}", "match": base_match, "action": action})
    if default_action == "block":
        rules.extend(_catch_all_block_rules(DEFAULT_OFFLINE_BLOCK_CODE, DEFAULT_OFFLINE_BLOCK_BODY))
    return {"defaultAction": default_action, "rules": rules}


def compile_tcloud_network_policy(policy: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """Compile any supported network_policy spec into TCloud ``additional.networkPolicy`` JSON.

    Returns ``None`` when no policy should be attached (empty or ``mode: "unrestricted"``).
    """
    if not policy:
        return None
    fmt = validate_network_policy(policy)
    if fmt == "empty":
        return None
    if fmt == "native":
        return {
            "defaultAction": str(policy.get("defaultAction", "pass")),
            "rules": [copy.deepcopy(dict(r)) for r in policy["rules"]],
        }
    if fmt == "mode":
        return _compile_mode_policy(policy)
    return _compile_legacy_policy(policy)
