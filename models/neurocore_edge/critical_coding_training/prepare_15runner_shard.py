"""License-filtered, deterministic data preparation for Dhīr-2B's 15 workers."""
from __future__ import annotations
import argparse, ast, hashlib, json, re, os, sys
from collections import Counter
from pathlib import Path
from typing import Any

WORKER_COUNT = 15
PARTITIONS_PER_SOURCE = 3
ALLOWED_REPOSITORY_LICENSES = {"mit", "apache-2.0", "bsd-2-clause", "bsd-3-clause"}
SECRET_PATTERNS = [
    re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----", re.I),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{30,}\b"),
    re.compile(r"\bsk-[A-Za-z0-9_-]{24,}\b"),
]
SOURCES = [
    {"id":"nvidia/OpenCodeInstruct","license":"CC-BY-4.0","license_url":"https://huggingface.co/datasets/nvidia/OpenCodeInstruct","attribution":"NVIDIA; OpenCodeInstruct technical report; CC BY 4.0","rows_per_worker":1000},
    {"id":"fxmeng/CodeFeedback-Python105K","license":"Apache-2.0","license_url":"https://huggingface.co/datasets/fxmeng/CodeFeedback-Python105K","attribution":"CodeFeedback-Python105K authors; OpenCodeInterpreter paper","rows_per_worker":1000},
    {"id":"flwrlabs/code-alpaca-20k","license":"Apache-2.0","license_url":"https://huggingface.co/datasets/flwrlabs/code-alpaca-20k","attribution":"CodeAlpaca source repository and dataset card","rows_per_worker":1000},
    {"id":"nvidia/SWE-Hero-openhands-trajectories","license":"CC-BY-4.0 plus per-repository license filter","license_url":"https://huggingface.co/datasets/nvidia/SWE-Hero-openhands-trajectories","attribution":"NVIDIA SWE-Hero technical report; repository notices; CC BY 4.0","rows_per_worker":300},
    {"id":"nebius/SWE-rebench-V2","license":"CC-BY-4.0 plus per-repository license filter","license_url":"https://huggingface.co/datasets/nebius/SWE-rebench-V2","attribution":"Nebius SWE-rebench V2 authors; repository notices; CC BY 4.0","rows_per_worker":300},
]

def stable_bucket(value: str, buckets: int) -> int:
    if not value or buckets < 1:
        raise ValueError("stable_bucket requires value and positive bucket count")
    return int.from_bytes(hashlib.sha256(value.encode("utf-8")).digest()[:8],"big") % buckets

def clean_text(value: Any) -> str:
    if isinstance(value,str): return value.strip()
    if isinstance(value,list):
        parts=[]
        for item in value:
            if isinstance(item,str): parts.append(item)
            elif isinstance(item,dict) and isinstance(item.get("text"),str): parts.append(item["text"])
        return "\n".join(parts).strip()
    return ""

def normalize_license(value: Any) -> str:
    return value.strip().lower().replace(" ","") if isinstance(value,str) else ""

def parse_statuses(value: Any) -> list[str]:
    if isinstance(value,list): return [str(x).strip().lower() for x in value]
    if isinstance(value,str) and value.strip():
        for parser in (json.loads,ast.literal_eval):
            try:
                parsed=parser(value)
                if isinstance(parsed,list): return [str(x).strip().lower() for x in parsed]
            except Exception: pass
    return []

def contains_secret(value: str) -> bool:
    return any(pattern.search(value) for pattern in SECRET_PATTERNS)

def first_user_message(trajectory: Any) -> str:
    if not isinstance(trajectory,list): return ""
    for message in trajectory:
        if isinstance(message,dict) and str(message.get("role","")).lower()=="user":
            content=clean_text(message.get("content"))
            if content: return content
    return ""

def normalize_record(source_id: str, row: dict[str,Any]) -> dict[str,str] | None:
    prompt=response=row_id=""
    task="coding"
    language="en"
    if source_id=="nvidia/OpenCodeInstruct":
        try: score=float(row.get("average_test_score"))
        except (TypeError,ValueError): return None
        if score < 0.80: return None
        statuses=parse_statuses(row.get("tests_execution_status"))
        if statuses and any(x not in {"pass","passed","true","1"} for x in statuses): return None
        prompt=clean_text(row.get("input")); response=clean_text(row.get("output"))
        row_id=clean_text(row.get("id")); task="tested_code_instruction"
    elif source_id=="fxmeng/CodeFeedback-Python105K":
        prompt=clean_text(row.get("query")); response=clean_text(row.get("response"))
        row_id=clean_text(row.get("id")); task="python_code_feedback"
    elif source_id=="flwrlabs/code-alpaca-20k":
        prompt=clean_text(row.get("instruction"))
        context=clean_text(row.get("input"))
        if context: prompt += "\n\nContext:\n"+context
        response=clean_text(row.get("output")); row_id=clean_text(row.get("id"))
        task="code_generation_instruction"
    elif source_id=="nvidia/SWE-Hero-openhands-trajectories":
        if normalize_license(row.get("license")) not in ALLOWED_REPOSITORY_LICENSES: return None
        prompt=first_user_message(row.get("trajectory")); response=clean_text(row.get("model_patch"))
        row_id=clean_text(row.get("trajectory_id") or row.get("instance_id"))
        task="repository_issue_to_patch"
    elif source_id=="nebius/SWE-rebench-V2":
        if normalize_license(row.get("license")) not in ALLOWED_REPOSITORY_LICENSES: return None
        prompt=clean_text(row.get("problem_statement"))
        details=clean_text(row.get("pr_description"))
        if details: prompt += "\n\nAdditional PR context:\n"+details[:6000]
        response=clean_text(row.get("patch")); row_id=clean_text(row.get("instance_id"))
        language=clean_text(row.get("language")) or "en"
        task="software_bug_fix"
    else:
        raise ValueError("source is not approved as a training candidate: "+source_id)
    prompt=prompt[:16000].strip(); response=response[:24000].strip()
    if len(prompt)<20 or len(response)<20: return None
    if contains_secret(prompt) or contains_secret(response): return None
    if not row_id: row_id=hashlib.sha256((prompt+"\0"+response).encode()).hexdigest()[:24]
    return {"id":source_id+":"+row_id,"language":language.lower(),"prompt":prompt,"response":response,"task":task,"source":source_id}

def prepare_worker_shard(worker_id: int, output_dir: Path, max_scan_factor: int=40) -> dict[str,Any]:
    if not 0<=worker_id<WORKER_COUNT: raise ValueError("worker_id must be 0..14")
    source_index=worker_id % len(SOURCES)
    shard_index=worker_id // len(SOURCES)
    source=SOURCES[source_index]
    target=source["rows_per_worker"]
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError("Install datasets before preparing shards") from exc
    stream=load_dataset(source["id"],split="train",streaming=True).shuffle(seed=20270102,buffer_size=10000)
    train=[]; validation=[]; seen=set(); scanned=0; accepted=0
    scan_limit=target*PARTITIONS_PER_SOURCE*max_scan_factor
    for raw in stream:
        scanned+=1
        if scanned>scan_limit: break
        row=normalize_record(source["id"],dict(raw))
        if row is None or stable_bucket(row["id"],PARTITIONS_PER_SOURCE)!=shard_index: continue
        fingerprint=hashlib.sha256((row["prompt"]+"\0"+row["response"]).encode()).hexdigest()
        if fingerprint in seen: continue
        seen.add(fingerprint); accepted+=1
        if stable_bucket(row["id"]+":validation",20)==0: validation.append(row)
        else: train.append(row)
        if len(train)>=target: break
    minimum=max(100,int(target*0.90))
    if len(train)<minimum or len(validation)<5:
        raise RuntimeError(f"worker {worker_id} shard too small: train={len(train)} validation={len(validation)} scanned={scanned}; required train>={minimum}, validation>=5")
    output_dir.mkdir(parents=True,exist_ok=True)
    def write_rows(path:Path,rows:list[dict[str,str]])->str:
        with path.open("w",encoding="utf-8",newline="\n") as handle:
            for row in rows: handle.write(json.dumps(row,ensure_ascii=False,separators=(",",":"))+"\n")
        return hashlib.sha256(path.read_bytes()).hexdigest()
    train_sha=write_rows(output_dir/"train.jsonl",train)
    validation_sha=write_rows(output_dir/"validation.jsonl",validation)
    manifest={
        "schema_version":1,"worker_id":worker_id,"worker_count":WORKER_COUNT,
        "source_dataset":source["id"],"source_dataset_license":source["license"],
        "license_evidence":source["license_url"],"attribution":source["attribution"],
        "source_partition":shard_index,"source_partitions":PARTITIONS_PER_SOURCE,
        "source_rows_scanned":scanned,"source_rows_accepted_for_worker":accepted,
        "train_rows":len(train),"validation_rows":len(validation),
        "train_sha256":train_sha,"validation_sha256":validation_sha,
        "languages":dict(Counter(x["language"] for x in train+validation)),
        "permissions":{"internal_research_training_only":True,"commercial_training_allowed":False,"public_redistribution_allowed":False,"production_merge_allowed":False,"base_model_weights_mutable":False,"adapter_only":True},
        "filters":{"row_level_license_filter":source_index in {3,4},"allowed_repository_licenses":sorted(ALLOWED_REPOSITORY_LICENSES) if source_index in {3,4} else None,"minimum_test_score":0.80 if source_index==0 else None,"secret_exclusion":True,"content_deduplication":True,"validation_holdout_percent":5},
        "training_ready":True,
    }
    (output_dir/"manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    return manifest

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--worker-id",type=int,required=True)
    parser.add_argument("--output-dir",type=Path,required=True)
    args=parser.parse_args()
    # Keep all failures on the normal exception/exit path. Only after the
    # complete shard files and manifest have been closed and validated do we
    # bypass CPython finalization: the hosted Python 3.12 + PyArrow combination
    # can abort at interpreter shutdown with PyGILState_Release after a
    # successful streaming read. This CLI is a one-shot worker process; all
    # durable outputs are already closed before this controlled exit.
    result=prepare_worker_shard(args.worker_id,args.output_dir)
    print(json.dumps(result,ensure_ascii=False,indent=2))
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)

if __name__=="__main__": main()
