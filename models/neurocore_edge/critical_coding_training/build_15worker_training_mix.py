"""Build a provenance-preserving, duplicate-checked mix from 15 verified workers."""
from __future__ import annotations
import argparse, hashlib, json
from pathlib import Path
from cpu_lora_15runner_worker import validate_shard

MODEL_ID="zenteiq-ai/Dhir-2B"
MODEL_REVISION="7cbe444cd1e45e25197cfa0f683b2cb575858169"

def sha(path: Path) -> str:
    h=hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""): h.update(b)
    return h.hexdigest()

def build(root: Path, out: Path) -> dict:
    root=Path(root); out=Path(out); out.mkdir(parents=True,exist_ok=True)
    trains=[]; vals=[]; sources=[]
    seen_ids=set(); seen_content=set(); duplicate_rows_dropped=0
    for wid in range(15):
        manifests=[]
        for m in root.rglob("manifest.json"):
            try: item=json.loads(m.read_text(encoding="utf-8"))
            except (OSError,json.JSONDecodeError): continue
            if item.get("worker_id")==wid and item.get("worker_count")==15 and "source_dataset" in item:
                manifests.append(m)
        if len(manifests)!=1:
            raise ValueError(f"worker {wid}: expected one source manifest, found {len(manifests)}")
        data_dir=manifests[0].parent
        manifest, tr, va=validate_shard(data_dir,wid)
        report_paths=list(root.rglob("runner_report.json"))
        reports=[]
        for rp in report_paths:
            try: rr=json.loads(rp.read_text(encoding="utf-8"))
            except (OSError,json.JSONDecodeError): continue
            if rr.get("worker_id")==wid: reports.append((rp,rr))
        if len(reports)!=1: raise ValueError(f"worker {wid}: expected one runner report, found {len(reports)}")
        report_path,report=reports[0]
        adapter_path=report_path.parent/"adapter.safetensors"
        if not adapter_path.is_file() or sha(adapter_path)!=report.get("adapter_sha256"):
            raise ValueError(f"worker {wid}: adapter hash mismatch")
        for k,v in {
          "base_model_id":MODEL_ID,"base_model_revision":MODEL_REVISION,
          "worker_count":15,"worker_id":wid,"base_weights_trainable":False,
          "base_weights_merged":False,"commercial_training_allowed":False,
          "production_merge_approved":False
        }.items():
            if report.get(k)!=v: raise ValueError(f"worker {wid}: report mismatch for {k}")
        if report.get("source_dataset")!=manifest.get("source_dataset"):
            raise ValueError(f"worker {wid}: source dataset mismatch")
        if report.get("train_sha256")!=manifest.get("train_sha256") or report.get("validation_sha256")!=manifest.get("validation_sha256"):
            raise ValueError(f"worker {wid}: report/shard hash mismatch")
        def add_rows(rows,target):
            nonlocal duplicate_rows_dropped
            for row in rows:
                if row["id"] in seen_ids:
                    raise ValueError("duplicate row id across worker shards")
                seen_ids.add(row["id"])
                fingerprint=hashlib.sha256((row["prompt"]+"\0"+row["response"]).encode("utf-8")).hexdigest()
                if fingerprint in seen_content:
                    duplicate_rows_dropped+=1
                    continue
                seen_content.add(fingerprint); target.append(row)
        add_rows(tr,trains); add_rows(va,vals)
        sources.append({
          "worker_id":wid,"source_dataset":manifest["source_dataset"],
          "source_partition":manifest["source_partition"],
          "source_license":manifest["source_dataset_license"],
          "license_evidence":manifest["license_evidence"],
          "attribution":manifest["attribution"],
          "train_rows":manifest["train_rows"],"validation_rows":manifest["validation_rows"],
          "train_sha256":manifest["train_sha256"],"validation_sha256":manifest["validation_sha256"],
          "adapter_sha256":report["adapter_sha256"],
          "permissions":manifest["permissions"]
        })
    if len(trains)<100 or len(vals)<30:
        raise ValueError(f"combined mix too small after deduplication: train={len(trains)} validation={len(vals)}")
    def write(name,rows):
        path=out/name
        with path.open("w",encoding="utf-8",newline="\n") as f:
            for row in rows: f.write(json.dumps(row,ensure_ascii=False,separators=(",",":"))+"\n")
        return sha(path)
    train_hash=write("train.jsonl",trains); val_hash=write("validation.jsonl",vals)
    manifest={
      "schema_version":1,"worker_id":0,"worker_count":15,
      "source_dataset":"combined-15-worker-mix",
      "source_dataset_license":"mixed; per-source license evidence retained",
      "license_evidence":"See sources[]; row-level repository filters recorded per worker",
      "attribution":"See sources[]","source_partition":"all-15-workers",
      "train_rows":len(trains),"validation_rows":len(vals),
      "train_sha256":train_hash,"validation_sha256":val_hash,
      "training_ready":True,"duplicate_content_rows_dropped":duplicate_rows_dropped,
      "base_model_id":MODEL_ID,"base_model_revision":MODEL_REVISION,
      "sources":sources,
      "permissions":{"internal_research_training_only":True,
       "commercial_training_allowed":False,"public_redistribution_allowed":False,
       "production_merge_allowed":False,"base_model_weights_mutable":False,
       "adapter_only":True}
    }
    (out/"manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    return {"train_rows":len(trains),"validation_rows":len(vals),
      "duplicate_content_rows_dropped":duplicate_rows_dropped,
      "train_sha256":train_hash,"validation_sha256":val_hash,"sources":len(sources)}
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--input-dir",type=Path,required=True)
    p.add_argument("--output-dir",type=Path,required=True)
    args=p.parse_args()
    print(json.dumps(build(args.input_dir,args.output_dir),ensure_ascii=False,indent=2))
if __name__=="__main__": main()
