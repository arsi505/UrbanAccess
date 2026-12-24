"""Atomic checkpoint and resume manager for Phase D07."""

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

VALID_STATES = ("pending", "running", "completed", "infeasible", "failed")


class CheckpointManager:
    """Manage atomic checkpoint state with protocol and input hash validation."""

    def __init__(
        self,
        checkpoint_path: Path,
        protocol_hash: str,
        input_hashes: dict[str, str],
    ) -> None:
        self.checkpoint_path = checkpoint_path
        self.protocol_hash = protocol_hash
        self.input_hashes = input_hashes
        self.state: dict[str, Any] = {
            "protocol_hash": protocol_hash,
            "input_hashes": input_hashes,
            "groups": {},
        }

    def load_for_resume(self) -> None:
        """Load existing checkpoint and verify protocol/input hashes match."""
        if not self.checkpoint_path.is_file():
            return
        loaded = json.loads(self.checkpoint_path.read_text(encoding="utf-8"))
        if loaded.get("protocol_hash") != self.protocol_hash:
            raise ValueError("Protocol hash mismatch on resume; cannot mix incompatible runs.")
        if loaded.get("input_hashes") != self.input_hashes:
            raise ValueError("Input hash mismatch on resume; cannot mix incompatible runs.")
        self.state = loaded

    def get_group_status(self, group_id: str) -> str:
        """Return current execution state for an experiment group."""
        return str(self.state["groups"].get(group_id, {}).get("status", "pending"))

    def mark_group(self, group_id: str, status: str, details: dict[str, Any] | None = None) -> None:
        """Atomically update group state and persist checkpoint via temp rename."""
        if status not in VALID_STATES:
            raise ValueError(f"Invalid checkpoint state: {status}")
        self.state["groups"][group_id] = {
            "status": status,
            "updated_utc": datetime.now(timezone.utc).isoformat(),
            "details": details or {},
        }
        self.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self.checkpoint_path.with_suffix(".json.tmp")
        tmp_path.write_text(json.dumps(self.state, indent=2), encoding="utf-8")
        tmp_path.replace(self.checkpoint_path)
