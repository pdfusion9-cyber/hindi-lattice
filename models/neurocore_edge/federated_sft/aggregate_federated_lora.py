"""Safely aggregate compatible LoRA checkpoints from one bounded federated round."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file, save_file


def sha_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--federated-manifest", type=Path, required=True)
    parser.add_argument("--worker-artifacts", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--expected-runners", type=int, default=20)
    args = parser.parse_args()

    manifest = read_json(args.federated_manifest)
    if manifest.get("round_id") != "neurocore-federated-round-001":
        raise ValueError("unexpected federated round ID")
    if manifest.get("runners") != args.expected_runners:
        raise ValueError("federated runner count mismatch")
    if manifest.get("optimizer_steps_per_runner") != 1:
        raise ValueError("round 001 must be exactly one step per runner")
    if manifest.get("total_optimizer_steps_authorized_for_round") != 20:
        raise ValueError("round 001 optimizer-step authorization mismatch")
    if manifest.get("production_merge_approved") is not False:
        raise PermissionError("production checkpoint merge must remain disabled")

    shards = manifest.get("shards", [])
    if len(shards) != args.expected_runners:
        raise ValueError("federated manifest does not contain all runner shards")
    expected_ids = set(range(args.expected_runners))
    actual_ids = {int(shard["runner_id"]) for shard in shards}
    if actual_ids != expected_ids:
        raise ValueError("runner shard IDs are incomplete or duplicated")

    seen_train_ids: set[str] = set()
    validation_ids: set[str] | None = None
    for shard in shards:
        row_ids = [str(value) for value in shard.get("row_ids", [])]
        if len(row_ids) != shard.get("train_rows") or not row_ids:
            raise ValueError("shard row ID count mismatch")
        if len(set(row_ids)) != len(row_ids):
            raise ValueError("duplicate IDs inside a shard")
        overlap = seen_train_ids.intersection(row_ids)
        if overlap:
            raise ValueError("training data overlap across workers")
        seen_train_ids.update(row_ids)

    base_manifest = read_json(args.federated_manifest.parent / "source_manifest.json")
    if base_manifest.get("train_sha256") != manifest.get("global_train_sha256"):
        raise ValueError("global train manifest SHA mismatch")
    if base_manifest.get("validation_sha256") != manifest.get("validation_sha256"):
        raise ValueError("validation manifest SHA mismatch")
    from shard_multisource_sft import read_jsonl
    global_path = args.federated_manifest.parent / "train.jsonl"
    validation_path = args.federated_manifest.parent / "validation.jsonl"
    if not global_path.exists() or not validation_path.exists():
        raise FileNotFoundError("global train and validation JSONL files are required")
    expected_global_ids = {str(row["id"]) for row in read_jsonl(global_path)}
    validation_ids = {str(row["id"]) for row in read_jsonl(validation_path)}
    if seen_train_ids.intersection(validation_ids):
        raise ValueError("federated train shards overlap with shared validation set")
    if len(seen_train_ids) != int(manifest.get("global_train_rows", -1)):
        raise ValueError("shard rows do not match global train row count")
    if expected_global_ids is None:
        raise FileNotFoundError("global train.jsonl is required for exact coverage verification")
    if seen_train_ids != expected_global_ids:
        raise ValueError("shards do not cover exactly the global train rows")
    if len(validation_ids or []) == 0 and not (args.federated_manifest.parent / "validation.jsonl").exists():
        raise FileNotFoundError("shared validation.jsonl is required")

    worker_records = []
    for runner_id in range(args.expected_runners):
        artifact_dir = args.worker_artifacts / f"neurocore-federated-worker-{runner_id}"
        report_path = artifact_dir / "cpu_lora_pilot_report.json"
        if not report_path.exists():
            raise FileNotFoundError(f"missing worker report: runner {runner_id}")
        report = read_json(report_path)
        adapter_path = artifact_dir / str(report.get("adapter_file", "reasoning_lora_adapter.safetensors"))
        if not adapter_path.exists():
            raise FileNotFoundError(f"missing worker adapter: runner {runner_id}")
        if report.get("status") != "COMPLETED_ISOLATED_CPU_LORA_FEASIBILITY_PILOT":
            raise ValueError(f"runner {runner_id} did not report a completed pilot")
        if report.get("federated_round_id") != manifest["round_id"]:
            raise ValueError(f"runner {runner_id} has wrong round ID")
        if report.get("federated_runner_id") != runner_id:
            raise ValueError(f"runner {runner_id} report identity mismatch")
        if report.get("federated_num_runners") != args.expected_runners:
            raise ValueError(f"runner {runner_id} reports wrong federation size")
        if report.get("federated_shared_a") is not True:
            raise ValueError(f"runner {runner_id} was not trained from shared LoRA-A")
        if report.get("adapter_init_seed") != 20261219:
            raise ValueError(f"runner {runner_id} adapter initialization seed mismatch")
        if report.get("training_steps") != 1:
            raise ValueError(f"runner {runner_id} must perform exactly one optimizer step")
        if report.get("training_examples_used") != 1:
            raise ValueError(f"runner {runner_id} must use exactly one unique local example")
        if report.get("base_weights_trainable") is not False:
            raise ValueError(f"runner {runner_id} changed base trainability")
        if report.get("base_weights_merged_or_overwritten") is not False:
            raise ValueError(f"runner {runner_id} overwrote base weights")
        if report.get("canonical_checkpoint_modified") is not False:
            raise ValueError(f"runner {runner_id} modified canonical checkpoint")
        if report.get("scale_training_approved") is not False:
            raise PermissionError(f"runner {runner_id} reports an unauthorized scale scope")
        expected_shard = shards[runner_id]
        if report.get("data_shard_sha256") != expected_shard.get("train_sha256"):
            raise ValueError(f"runner {runner_id} trained on an unexpected shard")
        if report.get("global_train_sha256") != manifest.get("global_train_sha256"):
            raise ValueError(f"runner {runner_id} reports a different global train dataset")
        if report.get("validation_sha256") != manifest.get("validation_sha256"):
            raise ValueError(f"runner {runner_id} reports a different shared validation dataset")
        used_ids = set(report.get("training_rows_used", []))
        if len(used_ids) != 1 or not used_ids.issubset(set(expected_shard["row_ids"])):
            raise ValueError(f"runner {runner_id} trained on rows outside its unique shard")
        digest = sha_file(adapter_path)
        if digest != report.get("adapter_sha256"):
            raise ValueError(f"runner {runner_id} adapter SHA-256 mismatch")
        state = load_file(str(adapter_path), device="cpu")
        if not state or any(not isinstance(tensor, torch.Tensor) for tensor in state.values()):
            raise ValueError(f"runner {runner_id} adapter is invalid")
        if any(not torch.isfinite(tensor).all().item() for tensor in state.values()):
            raise ValueError(f"runner {runner_id} adapter contains non-finite values")
        keys = set(state)
        if any(not (key.endswith(".lora_A") or key.endswith(".lora_B")) for key in keys):
            raise ValueError(f"runner {runner_id} contains non-LoRA tensors")
        if not any(key.endswith(".lora_A") for key in keys) or not any(key.endswith(".lora_B") for key in keys):
            raise ValueError(f"runner {runner_id} missing A or B factors")
        worker_records.append({
            "runner_id": runner_id,
            "report": report,
            "adapter_path": adapter_path,
            "adapter_sha256": digest,
            "state": state,
            "used_ids": used_ids,
        })

    if len({record["report"].get("base_model_id") for record in worker_records}) != 1:
        raise ValueError("workers used different base model IDs")
    if len({record["report"].get("base_model_revision") for record in worker_records}) != 1:
        raise ValueError("workers used different base model revisions")
    if len({record["report"].get("architecture_version") for record in worker_records}) != 1:
        raise ValueError("workers used different architecture versions")
    if len({record["report"].get("training_seed") for record in worker_records}) != 1:
        raise ValueError("workers used different training seeds")

    reference_keys = set(worker_records[0]["state"])
    for record in worker_records[1:]:
        if set(record["state"]) != reference_keys:
            raise ValueError("adapter tensor keys differ across workers")
        for key in sorted(reference_keys):
            if record["state"][key].shape != worker_records[0]["state"][key].shape:
                raise ValueError(f"adapter shape mismatch for {key}")
            if record["state"][key].dtype != worker_records[0]["state"][key].dtype:
                raise ValueError(f"adapter dtype mismatch for {key}")

    a_keys = sorted(key for key in reference_keys if key.endswith(".lora_A"))
    b_keys = sorted(key for key in reference_keys if key.endswith(".lora_B"))
    if len(a_keys) != 4 or len(b_keys) != 4:
        raise ValueError("expected four q/v LoRA A/B pairs across final two decoder layers")
    merged: dict[str, torch.Tensor] = {}
    for key in a_keys:
        canonical = worker_records[0]["state"][key]
        if any(not torch.equal(record["state"][key], canonical) for record in worker_records[1:]):
            raise ValueError("shared LoRA-A initialization mismatch; refusing invalid averaging")
        merged[key] = canonical.contiguous().clone()
    weights = [float(record["report"]["training_examples_used"]) for record in worker_records]
    total_weight = sum(weights)
    if not math.isfinite(total_weight) or total_weight <= 0:
        raise ValueError("invalid aggregation weights")
    for key in b_keys:
        accumulator = torch.zeros_like(worker_records[0]["state"][key], dtype=torch.float64)
        for weight, record in zip(weights, worker_records):
            accumulator.add_(record["state"][key].to(torch.float64), alpha=weight / total_weight)
        result = accumulator.to(dtype=worker_records[0]["state"][key].dtype)
        if not torch.isfinite(result).all().item():
            raise ValueError(f"non-finite merged tensor: {key}")
        merged[key] = result.contiguous()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    adapter_out = args.output_dir / "neurocore_federated_round001_candidate.safetensors"
    save_file(merged, str(adapter_out), metadata={
        "round_id": manifest["round_id"],
        "base_model_id": worker_records[0]["report"]["base_model_id"],
        "base_model_revision": worker_records[0]["report"]["base_model_revision"],
        "aggregation": "weighted mean of LoRA-B; identical shared LoRA-A retained",
    })
    adapter_digest = sha_file(adapter_out)
    report = {
        "status": "FEDERATED_LORA_CANDIDATE_AGGREGATED",
        "round_id": manifest["round_id"],
        "runners_expected": args.expected_runners,
        "runners_verified": len(worker_records),
        "unique_train_rows": len(seen_train_ids),
        "total_optimizer_steps": sum(int(record["report"]["training_steps"]) for record in worker_records),
        "unique_rows_trained": len(set().union(*(record["used_ids"] for record in worker_records))),
        "base_model_id": worker_records[0]["report"]["base_model_id"],
        "base_model_revision": worker_records[0]["report"]["base_model_revision"],
        "architecture_version": worker_records[0]["report"]["architecture_version"],
        "lora_tensor_keys": sorted(merged),
        "aggregation": "example-weighted average of LoRA-B; bit-identical shared LoRA-A retained",
        "shared_lora_a_verified_identical": True,
        "all_worker_data_shards_disjoint": True,
        "all_worker_adapter_hashes_verified": True,
        "canonical_base_weights_modified": False,
        "production_merge_approved": False,
        "commercial_release_approved": False,
        "adapter_file": adapter_out.name,
        "adapter_sha256": adapter_digest,
        "workers": [{
            "runner_id": record["runner_id"],
            "adapter_sha256": record["adapter_sha256"],
            "data_shard_sha256": record["report"]["data_shard_sha256"],
            "training_rows_used": record["report"]["training_rows_used"],
            "initial_validation_loss": record["report"]["initial_validation_loss"],
            "final_validation_loss": record["report"]["final_validation_loss"],
        } for record in worker_records],
    }
    (args.output_dir / "federated_aggregation_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({
        "status": report["status"],
        "runners_verified": report["runners_verified"],
        "total_optimizer_steps": report["total_optimizer_steps"],
        "unique_train_rows": report["unique_train_rows"],
        "shared_lora_a_verified_identical": True,
        "adapter_sha256": adapter_digest,
        "canonical_base_weights_modified": False,
        "production_merge_approved": False,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
