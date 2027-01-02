"""Atomic, hash-verified LoRA + optimizer checkpoints for resumable CPU sessions."""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tempfile
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file, save_file

SCHEMA_VERSION = 1
_LATEST_RE = re.compile(r"^checkpoint-[0-9]{8}-[0-9a-f]{12}$")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(payload, stream, ensure_ascii=False, sort_keys=True, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    except Exception:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def save_lora_training_checkpoint(
    root: str | Path,
    *,
    adapter_state: dict[str, torch.Tensor],
    optimizer_state: dict[str, Any],
    metadata: dict[str, Any],
) -> Path:
    """Write a complete generation then atomically switch latest.json to it.

    The optimizer payload contains tensors and primitive Python values only and is
    later loaded with weights_only=True. Adapter weights use safetensors.
    """
    destination = Path(root)
    destination.mkdir(parents=True, exist_ok=True)
    if not adapter_state:
        raise ValueError("adapter_state cannot be empty")
    if not isinstance(metadata, dict) or not metadata:
        raise ValueError("metadata must be a non-empty dictionary")
    step = metadata.get("global_step")
    if isinstance(step, bool) or not isinstance(step, int) or step < 0:
        raise ValueError("metadata.global_step must be a non-negative integer")
    json.dumps(metadata, ensure_ascii=False, allow_nan=False)

    for name, tensor in adapter_state.items():
        if not isinstance(name, str) or not name or not isinstance(tensor, torch.Tensor):
            raise TypeError("adapter_state must map non-empty names to tensors")
        if not torch.isfinite(tensor).all():
            raise ValueError(f"adapter tensor contains non-finite values: {name}")

    token = os.urandom(6).hex()
    generation_name = f"checkpoint-{step:08d}-{token}"
    temporary_dir = destination / (".tmp-" + generation_name)
    generation_dir = destination / generation_name
    temporary_dir.mkdir(mode=0o700)
    try:
        adapter_path = temporary_dir / "adapter.safetensors"
        optimizer_path = temporary_dir / "optimizer.pt"
        save_file(
            {name: value.detach().cpu().contiguous() for name, value in adapter_state.items()},
            str(adapter_path),
        )
        torch.save(optimizer_state, optimizer_path)
        with optimizer_path.open("rb") as stream:
            os.fsync(stream.fileno())

        manifest = {
            "schema_version": SCHEMA_VERSION,
            "metadata": metadata,
            "files": {
                "adapter.safetensors": sha256_file(adapter_path),
                "optimizer.pt": sha256_file(optimizer_path),
            },
        }
        _atomic_json(temporary_dir / "manifest.json", manifest)
        os.replace(temporary_dir, generation_dir)
        _atomic_json(destination / "latest.json", {
            "schema_version": SCHEMA_VERSION,
            "checkpoint_dir": generation_name,
            "global_step": step,
        })
        return generation_dir
    except Exception:
        shutil.rmtree(temporary_dir, ignore_errors=True)
        raise


def load_lora_training_checkpoint(
    root: str | Path,
    *,
    expected_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Load only the exact latest generation after pointer, metadata and hash checks."""
    destination = Path(root)
    latest_path = destination / "latest.json"
    if not latest_path.is_file():
        raise FileNotFoundError(latest_path)
    latest = json.loads(latest_path.read_text(encoding="utf-8"))
    if latest.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("unsupported latest checkpoint pointer schema")
    generation_name = latest.get("checkpoint_dir")
    if not isinstance(generation_name, str) or not _LATEST_RE.fullmatch(generation_name):
        raise ValueError("invalid checkpoint directory pointer")
    generation = destination / generation_name
    if not generation.is_dir():
        raise FileNotFoundError(generation)

    manifest = json.loads((generation / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("unsupported checkpoint manifest schema")
    metadata = manifest.get("metadata")
    if not isinstance(metadata, dict):
        raise ValueError("checkpoint metadata is invalid")
    if metadata.get("global_step") != latest.get("global_step"):
        raise ValueError("latest pointer and checkpoint step disagree")
    if expected_metadata:
        mismatches = {
            key: {"expected": expected, "actual": metadata.get(key)}
            for key, expected in expected_metadata.items()
            if metadata.get(key) != expected
        }
        if mismatches:
            raise ValueError("checkpoint provenance mismatch: " + json.dumps(mismatches, sort_keys=True))

    expected_files = manifest.get("files")
    if not isinstance(expected_files, dict) or set(expected_files) != {
        "adapter.safetensors", "optimizer.pt"
    }:
        raise ValueError("checkpoint file manifest is incomplete")
    for filename, expected_hash in expected_files.items():
        path = generation / filename
        if not path.is_file() or sha256_file(path) != expected_hash:
            raise ValueError(f"checkpoint file SHA-256 mismatch: {filename}")

    adapter_state = load_file(str(generation / "adapter.safetensors"), device="cpu")
    optimizer_state = torch.load(
        generation / "optimizer.pt", map_location="cpu", weights_only=True
    )
    if not isinstance(optimizer_state, dict):
        raise ValueError("optimizer state must be a dictionary")
    return {
        "checkpoint_dir": generation,
        "metadata": metadata,
        "adapter_state": adapter_state,
        "optimizer_state": optimizer_state,
    }
