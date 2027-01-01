#!/usr/bin/env python3
"""Fail-closed validator for Dhīr-2B's 15-source high-level coding catalogue."""
from __future__ import annotations
import argparse, json
from pathlib import Path

ALLOWED_ROLES={"training","evaluation","quarantine"}
ALLOWED_RECORD_LICENSES={
 "MIT","MIT License","Apache-2.0","Apache 2.0","BSD-2-Clause",
 "BSD-3-Clause","CC0-1.0","Unlicense"
}

def validate_catalog(document: dict) -> dict:
    if document.get("schema_version") != 1:
        raise ValueError("unsupported dataset catalog schema")
    if document.get("dataset_count") != 15:
        raise ValueError("catalog must contain exactly 15 datasets")
    rows=document.get("datasets")
    if not isinstance(rows,list) or len(rows)!=15:
        raise ValueError("catalog must list exactly 15 datasets")
    ids=[row.get("id") for row in rows]
    if any(not isinstance(value,str) or not value.strip() for value in ids):
        raise ValueError("every dataset needs a non-empty ID")
    if len(set(ids)) != len(ids):
        raise ValueError("dataset IDs must be unique")
    approval=document.get("approval",{})
    if approval.get("scope")!="internal_research_only":
        raise PermissionError("dataset approval must remain internal research only")
    for field in ("commercial_training_allowed","public_redistribution_allowed","production_merge_allowed"):
        if approval.get(field) is not False:
            raise PermissionError(f"{field} must explicitly remain false")
    policy=document.get("license_policy",{})
    if policy.get("unknown_license_action")!="exclude":
        raise PermissionError("unknown dataset/record licenses must be excluded")
    if policy.get("test_or_benchmark_split_training_action")!="exclude":
        raise PermissionError("benchmark/test data must be excluded from optimizer updates")
    for row in rows:
        if row.get("role") not in ALLOWED_ROLES:
            raise ValueError(f"{row['id']}: invalid role")
        if row.get("training_status") in {"held_out_evaluation_only","blocked_pending_per_repository_license_manifest"} and row.get("role")=="training":
            raise ValueError(f"{row['id']}: blocked/eval-only dataset cannot have training role")
        if row.get("role")=="training":
            if row.get("training_status")!="owner_authorized_internal_candidate":
                raise PermissionError(f"{row['id']}: training role requires explicit owner-authorized candidate status")
            if row.get("split") in {"test","validation","complete"}:
                raise PermissionError(f"{row['id']}: held-out split cannot be used for training")
            if row.get("max_rows",0)<=0:
                raise ValueError(f"{row['id']}: training source needs a positive deterministic cap")
            if row.get("declared_license") is None:
                raise ValueError(f"{row['id']}: declared dataset license is missing")
        elif row.get("role")=="evaluation":
            if row.get("training_status")!="held_out_evaluation_only" or row.get("max_rows")!=0:
                raise PermissionError(f"{row['id']}: evaluation sources must remain held out")
        elif row.get("role")=="quarantine":
            status=str(row.get("training_status",""))
            if not status.startswith("blocked_") or row.get("max_rows")!=0:
                raise PermissionError(f"{row['id']}: quarantined sources must remain blocked with zero training rows")
        if row.get("record_license_field") and not row.get("record_license_allowlist"):
            raise ValueError(f"{row['id']}: row-level license field needs a non-empty allowlist")
    return {
        "status":"PASS_15_DATASET_CATALOG_POLICY",
        "dataset_count":len(rows),
        "training_sources":sum(r["role"]=="training" for r in rows),
        "evaluation_only_sources":sum(r["role"]=="evaluation" for r in rows),
        "quarantined_sources":sum(r["role"]=="quarantine" for r in rows),
        "commercial_training_allowed":False,
        "public_redistribution_allowed":False,
        "production_merge_allowed":False,
    }

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--catalog",type=Path,default=Path(__file__).with_name("dataset_catalog_15.json"))
    args=parser.parse_args()
    result=validate_catalog(json.loads(args.catalog.read_text(encoding="utf-8")))
    print(json.dumps(result,indent=2,sort_keys=True))
if __name__=="__main__": main()
