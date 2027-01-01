#!/usr/bin/env python3
"""Prepare a deterministic, license-filtered multi-source coding SFT corpus.

The first implementation ingests seven sources with stable schema adapters.
Other catalog entries are kept for later evaluation/schema-review but are not
silently promoted into training. No raw source files or repository clones are
uploaded; only normalized, deduplicated prompt/response rows and provenance
hashes are emitted. Training remains internal-only.
"""
from __future__ import annotations
import argparse
import difflib
import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

import datasets
from huggingface_hub import HfApi

ROOT=Path(__file__).resolve().parent
CATALOG_PATH=ROOT/"dataset_catalog_15.json"
ALLOWED_LICENSES={"mit","apache-2.0","bsd-2-clause","bsd-3-clause","isc","cc0-1.0","unlicense"}
CODE_LANGS={"python","javascript","typescript","java","go","rust","c","c++","c#","ruby","php","swift","kotlin","sql","scala"}
SECRET_RE=re.compile(r"(?i)(?:\bAKIA[0-9A-Z]{16}\b|\bsk-[A-Za-z0-9_-]{20,}\b|-----BEGIN (?:RSA |OPENSSH )?PRIVATE KEY-----|\b(?:api[_-]?key|access[_-]?token|password)\s*[:=]\s*['\"][^'\"]{8,})")
EMAIL_RE=re.compile(r"(?i)\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b")
PHONE_RE=re.compile(r"(?<!\d)(?:\+?91[\s-]?)?[6-9]\d{9}(?!\d)")
MAX_CHARS=24000

class DatasetPreparationError(ValueError): pass

def sha(data: bytes)->str:
    return hashlib.sha256(data).hexdigest()

def jsonl_bytes(rows:list[dict[str,Any]])->bytes:
    return b"".join((json.dumps(r,ensure_ascii=False,sort_keys=True)+"\n").encode("utf-8") for r in rows)

def record_id(row:dict[str,Any],fallback:str)->str:
    for key in ("id","instance_id","trajectory_id","commit","problem_id","task_id","record_id"):
        value=row.get(key)
        if value is not None and str(value).strip(): return str(value)
    return fallback

def license_ok(row:dict[str,Any],source:dict[str,Any])->bool:
    field=source.get("record_license_field")
    if not field: return True
    value=str(row.get(field,"")).strip().lower()
    return value in {str(x).lower() for x in source.get("record_license_allowlist",[])}

def row_clean(prompt:str,response:str)->bool:
    if not prompt.strip() or not response.strip(): return False
    if max(len(prompt),len(response))>MAX_CHARS: return False
    combined=prompt+"\n"+response
    if SECRET_RE.search(combined) or EMAIL_RE.search(combined) or PHONE_RE.search(combined): return False
    return True

def _trajectory_to_text(value:Any, wanted_roles:set[str])->str:
    if not isinstance(value,list): return ""
    out=[]
    for item in value:
        if not isinstance(item,dict): continue
        role=str(item.get("role",item.get("type",""))).lower()
        content=item.get("content",item.get("message",""))
        if role in wanted_roles and isinstance(content,str) and content.strip():
            out.append(f"[{role}] {content.strip()}")
    return "\n\n".join(out)

def normalize(source:dict[str,Any],row:dict[str,Any],index:int)->dict[str,Any]|None:
    adapter=source["adapter"]
    prompt=response=""
    language="python"
    license_value=str(row.get(source.get("record_license_field",""),source.get("declared_license",""))).strip()
    source_id=record_id(row,f"row-{index}")
    group_id=str(row.get("repo",row.get("repos",source_id))).strip()
    if adapter=="input_output":
        prompt=str(row.get("input",row.get("instruction","")))
        response=str(row.get("output",""))
        if isinstance(row.get("average_test_score"),(int,float)) and row["average_test_score"]<0.5: return None
        language="python" if str(row.get("domain","")).lower()=="algorithmic" else "multi"
    elif adapter=="query_response":
        prompt=str(row.get("query",""))
        response=str(row.get("response",""))
        language="python"
    elif adapter=="alpaca":
        instruction=str(row.get("instruction",""))
        extra=str(row.get("input",""))
        prompt=instruction+(("\n\nInput:\n"+extra) if extra.strip() else "")
        response=str(row.get("output",""))
        language="multi"
    elif adapter=="commit_diff":
        if not license_ok(row,source): return None
        language=str(row.get("lang","")).lower()
        if language not in CODE_LANGS: return None
        old=str(row.get("old_contents",""))
        new=str(row.get("new_contents",""))
        subject=str(row.get("subject",row.get("message","")))
        if not old.strip() or not new.strip() or not subject.strip(): return None
        diff="\n".join(difflib.unified_diff(old.splitlines(),new.splitlines(),fromfile=str(row.get("old_file","before")),tofile=str(row.get("new_file","after")),lineterm=""))
        prompt=f"Apply this repository change.\nCommit intent: {subject}\nFile: {row.get('new_file',row.get('old_file',''))}\n\nCurrent code:\n{old}"
        response=diff
        group_id=str(row.get("repos",source_id))
    elif adapter=="agent_trajectory":
        if not license_ok(row,source): return None
        # Dataset card documents trajectory + final model_patch, not a "resolved" column.
        # Only keep rows with a usable user issue and a non-empty final patch.
        user_text=_trajectory_to_text(row.get("trajectory"),{"user"})
        prompt=user_text[-16000:]
        response=str(row.get("model_patch",""))
        if not prompt.strip() or not response.strip(): return None
        language=str(row.get("language","multi")).lower()
        if language not in CODE_LANGS: language="multi"
        group_id=str(row.get("repo",source_id))
    elif adapter=="swe_patch":
        if not license_ok(row,source): return None
        problem=str(row.get("problem_statement",""))
        desc=str(row.get("pr_description",""))
        interface=str(row.get("interface",""))
        prompt="Resolve this repository issue.\n"+problem+"\n"+desc+"\n"+interface
        response=str(row.get("patch",""))
        language=str(row.get("language","multi")).lower()
        if language not in CODE_LANGS: language="multi"
        group_id=str(row.get("repo",source_id))
    elif adapter=="docstring_code":
        if not license_ok(row,source): return None
        doc=str(row.get("docstring",""))
        code=str(row.get("code",""))
        if not doc.strip() or not code.strip(): return None
        prompt="Write or explain the implementation required by this function documentation:\n"+doc
        response=code
        language=str(row.get("language","multi")).lower()
        if language not in CODE_LANGS: language="multi"
        group_id=str(row.get("repo",source_id))
    else:
        raise DatasetPreparationError(f"no ingestion adapter implemented: {adapter}")
    if not row_clean(prompt,response): return None
    rid=hashlib.sha256((source["id"]+"\0"+source_id).encode()).hexdigest()
    normalized={
        "id":rid,
        "language":language,
        "task":source["category"],
        "prompt":prompt.strip(),
        "response":response.strip(),
        "source_dataset":source["id"],
        "source_row_id":source_id,
        "source_revision":None,
        "source_license":license_value,
        "source_reference":str(row.get("url",row.get("repo",""))),
        "group_id":group_id
    }
    return normalized

ADAPTER_REQUIRED_FIELDS={
    "input_output":{"input","output","domain","average_test_score"},
    "query_response":{"query","response"},
    "alpaca":{"instruction","input","output"},
    "commit_diff":{"commit","old_file","new_file","old_contents","new_contents","subject","lang","license","repos"},
    "agent_trajectory":{"instance_id","repo","license","trajectory_id","trajectory","model_patch"},
    "swe_patch":{"instance_id","repo","license","problem_statement","patch","language","pr_description","interface"},
    "docstring_code":{"docstring","code","language","license","repo"},
}
ADAPTERS=set(ADAPTER_REQUIRED_FIELDS)

def active_sources(catalog:dict[str,Any])->list[dict[str,Any]]:
    return [
        s for s in catalog["datasets"]
        if s.get("role")=="training"
        and s.get("training_status")=="owner_authorized_internal_candidate"
        and s.get("adapter") in ADAPTERS
        and int(s.get("max_rows",0))>0
    ]

def validate_source_schema(source:dict[str,Any],stream:Any)->None:
    expected=ADAPTER_REQUIRED_FIELDS[source["adapter"]]
    features=getattr(stream,"features",None)
    if features is None:
        raise DatasetPreparationError(f"{source['id']}: streaming dataset did not expose a feature schema")
    available=set(features.keys())
    missing=sorted(expected-available)
    if missing:
        raise DatasetPreparationError(f"{source['id']} schema mismatch; missing required fields: {missing}")
    license_field=source.get("record_license_field")
    if license_field and license_field not in available:
        raise DatasetPreparationError(f"{source['id']} missing row-level license field {license_field}")

def _resolve_revision(api:HfApi,dataset_id:str,locked:dict[str,Any]|None)->str:
    if locked is not None:
        record=locked.get("source_revisions",{}).get(dataset_id)
        if not isinstance(record,dict) or not re.fullmatch(r"[0-9a-f]{40}",str(record.get("revision",""))):
            raise DatasetPreparationError(f"locked manifest has no immutable revision for {dataset_id}")
        return record["revision"]
    info=api.dataset_info(dataset_id,revision="main")
    revision=str(info.sha or "")
    if not re.fullmatch(r"[0-9a-f]{40}",revision):
        raise DatasetPreparationError(f"could not resolve immutable revision for {dataset_id}")
    return revision

def prepare(output:Path,*,rows_per_source:int=5000,seed:int=20270101,locked_manifest:Path|None=None)->dict[str,Any]:
    if rows_per_source<1 or rows_per_source>25000: raise ValueError("rows_per_source must be 1..25000")
    catalog=json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
    from validate_dataset_catalog import validate_catalog
    validate_catalog(catalog)
    locked=json.loads(locked_manifest.read_text(encoding="utf-8")) if locked_manifest else None
    api=HfApi()
    sources=active_sources(catalog)
    if len(sources)<5: raise DatasetPreparationError("fewer than five training sources are enabled")
    merged:dict[str,dict[str,Any]]={}
    source_reports=[]
    for source in sources:
        limit=min(rows_per_source,int(source["max_rows"]))
        revision=_resolve_revision(api,source["id"],locked)
        config="python" if source["adapter"]=="commit_diff" else None
        try:
            stream=datasets.load_dataset(
                source["id"],name=config,split=source["split"],revision=revision,streaming=True
            )
        except Exception as exc:
            raise DatasetPreparationError(f"failed to open pinned source {source['id']}@{revision}: {exc}") from exc
        validate_source_schema(source,stream)
        stream=stream.shuffle(seed=seed,buffer_size=5000)
        kept=filtered=dupes=seen=0
        for index,row in enumerate(stream):
            seen+=1
            if not isinstance(row,dict): filtered+=1; continue
            normalized=normalize(source,row,index)
            if normalized is None: filtered+=1; continue
            normalized["source_revision"]=revision
            key=sha((normalized["prompt"].casefold()+"\0"+normalized["response"].strip()).encode("utf-8"))
            if key in merged:
                existing=merged[key]
                existing["source_dataset"] += ";" + source["id"]
                dupes+=1
            else:
                merged[key]=normalized
                kept+=1
            if kept+dupes>=limit: break
        source_reports.append({
            "dataset_id":source["id"],"revision":revision,"split":source["split"],
            "adapter":source["adapter"],"rows_seen":seen,"unique_rows_kept":kept,
            "duplicates_dropped":dupes,"rows_filtered":filtered,
            "declared_license":source["declared_license"],
            "license_filter":source.get("record_license_allowlist")
        })
        if kept==0:
            raise DatasetPreparationError(f"no accepted rows from source {source['id']}; fail closed")
    rows=list(merged.values())
    # Group-level deterministic split for repository tasks; independent row hash for instruction corpora.
    groups:dict[str,list[dict[str,Any]]]={}
    for row in rows:
        group=row["group_id"] or row["id"]
        groups.setdefault(group,[]).append(row)
    train=[];validation=[]
    for group,items in groups.items():
        digest=int(hashlib.sha256((str(seed)+"\0"+group).encode()).hexdigest()[:8],16)
        target=validation if digest%10==0 else train
        target.extend(items)
    if not train or not validation:
        raise DatasetPreparationError("deterministic split produced an empty train or validation partition")
    output.mkdir(parents=True,exist_ok=True)
    train_payload=jsonl_bytes(train); val_payload=jsonl_bytes(validation)
    (output/"train.jsonl").write_bytes(train_payload)
    (output/"validation.jsonl").write_bytes(val_payload)
    revisions={s["dataset_id"]:{"revision":s["revision"],"split":s["split"]} for s in source_reports}
    manifest={
        "schema_version":1,"dataset_id":"dhir2b_high_level_coding_15source_sft_v1",
        "approval_id":catalog["approval"]["id"],"approval_scope":"internal_research_only",
        "base_model_id":catalog["model"]["id"],"base_model_revision":catalog["model"]["revision"],
        "created_seed":seed,"source_count":len(source_reports),"sources":source_reports,
        "source_revisions":revisions,
        "train_rows":len(train),"validation_rows":len(validation),
        "train_sha256":sha(train_payload),"validation_sha256":sha(val_payload),
        "task_counts":{"train":dict(Counter(r["task"] for r in train)),"validation":dict(Counter(r["task"] for r in validation))},
        "language_counts":{"train":dict(Counter(r["language"] for r in train)),"validation":dict(Counter(r["language"] for r in validation))},
        "train_validation_group_disjoint":True,"benchmark_splits_used_for_optimizer_updates":False,
        "raw_source_rows_redistributed":False,"raw_source_repositories_cloned":False,
        "base_weights_trainable":False,"base_weights_merge_or_overwrite":False,
        "commercial_training_allowed":False,"public_redistribution_allowed":False,"production_merge_allowed":False,
        "safety_filter":"regex PII/secret screening, mandatory adapter feature-schema preflight, row-level SPDX allowlists for repository-code sources, and non-empty trajectory/patched-output gate; not a full semantic audit",
        "status":"PREPARED_INTERNAL_CODING_SFT_CORPUS_LICENSE_FILTERED"
    }
    if locked is not None:
        previous=locked.get("train_sha256")
        if previous and previous!=manifest["train_sha256"]:
            raise DatasetPreparationError("locked corpus train SHA changed")
        previous=locked.get("validation_sha256")
        if previous and previous!=manifest["validation_sha256"]:
            raise DatasetPreparationError("locked corpus validation SHA changed")
    (output/"manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({
        "status":manifest["status"],"sources":len(source_reports),"train_rows":len(train),
        "validation_rows":len(validation),"train_sha256":manifest["train_sha256"],
        "validation_sha256":manifest["validation_sha256"],
        "source_revisions":revisions,"commercial_training_allowed":False
    },ensure_ascii=False,indent=2))
    return manifest

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--output-dir",type=Path,required=True)
    parser.add_argument("--rows-per-source",type=int,default=5000)
    parser.add_argument("--seed",type=int,default=20270101)
    parser.add_argument("--locked-manifest",type=Path)
    args=parser.parse_args()
    prepare(args.output_dir,rows_per_source=args.rows_per_source,seed=args.seed,locked_manifest=args.locked_manifest)
if __name__=="__main__": main()
