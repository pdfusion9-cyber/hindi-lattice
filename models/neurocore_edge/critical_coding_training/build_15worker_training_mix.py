"""Build a provenance-preserving combined training mix from 15 validated worker artifacts."""
from __future__ import annotations
import argparse, hashlib, json
from pathlib import Path
from cpu_lora_15runner_worker import validate_shard

def sha(path: Path) -> str:
    h=hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""): h.update(b)
    return h.hexdigest()

def build(root: Path, out: Path) -> dict:
    out.mkdir(parents=True,exist_ok=True)
    trains=[]; vals=[]; sources=[]; seen_train=set(); seen_val=set()
    for wid in range(15):
        dirs=[]
        for m in root.rglob("manifest.json"):
            try: obj=json.loads(m.read_text(encoding="utf-8"))
            except Exception: continue
            if obj.get("worker_id")==wid and obj.get("worker_count")==15 and "source_dataset" in obj:
                dirs.append(m.parent)
        if len(dirs)!=1: raise ValueError(f"worker {wid}: expected one shard, found {len(dirs)}")
        manifest, tr, va=validate_shard(dirs[0],wid)
        for row in tr:
            if row["id"] in seen_train: raise ValueError("duplicate train row id across workers")
            seen_train.add(row["id"]); trains.append(row)
        for row in va:
            if row["id"] in seen_val: raise ValueError("duplicate validation row id across workers")
            seen_val.add(row["id"]); vals.append(row)
        sources.append({"worker_id":wid,"source_dataset":manifest["source_dataset"],
          "source_partition":manifest["source_partition"],"train_sha256":manifest["train_sha256"],
          "validation_sha256":manifest["validation_sha256"],"license":manifest["source_dataset_license"],
          "license_evidence":manifest["license_evidence"],"attribution":manifest["attribution"],
          "permissions":manifest["permissions"]})
    def write(name,rows):
        p=out/name
        with p.open("w",encoding="utf-8",newline="\n") as f:
            for row in rows: f.write(json.dumps(row,ensure_ascii=False,separators=(",",":"))+"\n")
        return sha(p)
    train_hash=write("train.jsonl",trains); val_hash=write("validation.jsonl",vals)
    manifest={"schema_version":1,"worker_id":0,"worker_count":15,"source_dataset":"combined-15-worker-mix",
      "source_dataset_license":"mixed; per-source evidence preserved in sources",
      "license_evidence":"See sources[]; source cards and row-level repository filters retained",
      "attribution":"See sources[]","source_partition":"all-15",
      "train_rows":len(trains),"validation_rows":len(vals),"train_sha256":train_hash,
      "validation_sha256":val_hash,"training_ready":True,
      "permissions":{"internal_research_training_only":True,"commercial_training_allowed":False,
       "public_redistribution_allowed":False,"production_merge_allowed":False,
       "base_model_weights_mutable":False,"adapter_only":True},
      "sources":sources}
    (out/"manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+"\n")
    return {"train_rows":len(trains),"validation_rows":len(vals),"train_sha256":train_hash,
      "validation_sha256":val_hash,"sources":len(sources)}
def main():
    p=argparse.ArgumentParser(); p.add_argument("--input-dir",type=Path,required=True)
    p.add_argument("--output-dir",type=Path,required=True); a=p.parse_args()
    print(json.dumps(build(a.input_dir,a.output_dir),indent=2))
if __name__=="__main__": main()
