"""Frozen D07 experimental protocol loader and validator."""

import hashlib
import json
from pathlib import Path
from typing import Any

from urbanaccess.config import load_yaml_config

EXPECTED_PROTOCOL_VERSION = "1.0.0-D07-frozen"


def load_frozen_protocol(protocol_path: Path) -> tuple[dict[str, Any], str]:
    """Load and validate the frozen D07 protocol YAML and return (protocol_dict, sha256)."""
    if not protocol_path.is_file():
        raise FileNotFoundError(f"Frozen protocol not found: {protocol_path}")
    raw = load_yaml_config(protocol_path)
    if "protocol" not in raw or not isinstance(raw["protocol"], dict):
        raise ValueError("Protocol YAML must contain top-level 'protocol' mapping.")
    proto = raw["protocol"]
    if proto.get("version") != EXPECTED_PROTOCOL_VERSION:
        raise ValueError(
            f"Expected protocol version {EXPECTED_PROTOCOL_VERSION}, got {proto.get('version')}"
        )

    required_groups = {f"E0{i}" for i in range(1, 10)}
    actual_groups = set(proto.get("experimental_groups", {}).keys())
    if not required_groups.issubset(actual_groups):
        raise ValueError(f"Missing experimental groups: {sorted(required_groups - actual_groups)}")

    canonical = json.dumps(proto, sort_keys=True).encode("utf-8")
    proto_hash = hashlib.sha256(canonical).hexdigest().upper()
    return proto, proto_hash
