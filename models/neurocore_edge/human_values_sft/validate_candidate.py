"""Fail-closed structural, language-balance and privacy-pattern validator; never approves training."""
from __future__ import annotations
import argparse, hashlib, json, re
from pathlib import Path

PHONE = re.compile(r"(?<!\w)(?:\+?91[-\s]?)?[6-9]\d{9}(?!\w)")
EMAIL = re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.I)
AADHAAR = re.compile(r"(?<!\d)\d{4}[\s-]?\d{4}[\s-]?\d{4}(?!\d)")
PAN = re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b", re.I)
DEVANAGARI = re.compile(r"[\u0900-\u097F]")

def infer_language(text: str) -> str:
    """A lightweight script heuristic for this Hindi/English seed corpus."""
    return "hi" if DEVANAGARI.search(text) else "en"

def load(path: Path):
    rows=[]
    for number,line in enumerate(path.read_text(encoding="utf-8").splitlines(),1):
        if not line.strip():
            raise ValueError(f"{path}:{number}: blank lines are not allowed")
        row=json.loads(line)
        if set(row)!={"prompt","response"} or not all(isinstance(row[k],str) and row[k].strip() for k in row):
            raise ValueError(f"{path}:{number}: expected non-empty prompt/response strings only")
        for field,value in row.items():
            if any(p.search(value) for p in (PHONE,EMAIL,AADHAAR,PAN)):
                raise ValueError(f"{path}:{number}: possible personal-data pattern in {field}")
        if infer_language(row["prompt"]) != infer_language(row["response"]):
            raise ValueError(f"{path}:{number}: prompt/response language-script mismatch")
        rows.append(row)
    if not rows:
        raise ValueError(f"{path}: empty split")
    return rows


def validate_scenario_families(root: Path, train, val):
    """Require one explicit scenario-family entry per bilingual pair and disjoint IDs."""
    path=root/"scenario_families.json"
    if not path.exists():
        raise ValueError("scenario_families.json is required")
    data=json.loads(path.read_text(encoding="utf-8"))
    if data.get("status")!="PENDING_INDEPENDENT_HUMAN_REVIEW" or data.get("human_verified") is not False:
        raise ValueError("scenario-family map must remain pending independent human review")
    seen={}
    prefixes={"train":"TRAIN","validation":"VAL"}
    for split, rows in (("train",train),("validation",val)):
        if len(rows)%2:
            raise ValueError(f"{split} must contain complete Hindi/English pairs")
        entries=data.get("splits",{}).get(split)
        if not isinstance(entries,list) or len(entries)!=len(rows)//2:
            raise ValueError(f"scenario-family entry count differs from {split} pair count")
        ids=set()
        for index,entry in enumerate(entries):
            expected_id=f"{prefixes[split]}-{index+1:03d}"
            if entry.get("pair_id")!=expected_id:
                raise ValueError(f"unexpected or missing {split} pair id at position {index+1}")
            family=entry.get("family_id")
            label=entry.get("label")
            if not isinstance(family,str) or not family.strip() or not isinstance(label,str) or not label.strip():
                raise ValueError(f"missing scenario family id/label in {expected_id}")
            if entry.get("rows") != [index*2+1,index*2+2]:
                raise ValueError(f"scenario family row mapping mismatch in {expected_id}")
            if family in ids:
                raise ValueError(f"duplicate scenario family id within {split}: {family}")
            ids.add(family)
        seen[split]=ids
    overlap=seen["train"] & seen["validation"]
    if overlap:
        raise ValueError(f"train/validation scenario-family overlap: {sorted(overlap)}")
    return data

def validate(root: Path):
    manifest=json.loads((root/"manifest.json").read_text(encoding="utf-8"))
    if manifest.get("status")!="PENDING_INDEPENDENT_HUMAN_REVIEW":
        raise ValueError("candidate status must remain pending independent human review")
    if manifest.get("training_performed") is not False or manifest.get("optimizer_steps")!=0:
        raise ValueError("candidate manifest must not claim training")
    if any(manifest.get("permissions",{}).get(k) is not False for k in
           ("training_approved","internal_training_allowed","commercial_training_allowed","public_redistribution_allowed")):
        raise ValueError("all candidate training/redistribution permissions must remain false")
    train=load(root/"train.jsonl")
    val=load(root/"validation.jsonl")
    if len(train)!=manifest["expected_counts"]["train"] or len(val)!=manifest["expected_counts"]["validation"]:
        raise ValueError("row counts differ from manifest")
    scenario_families=validate_scenario_families(root,train,val)
    def norm(s):
        return " ".join(s.casefold().split())
    train_prompts={norm(x["prompt"]) for x in train}
    val_prompts={norm(x["prompt"]) for x in val}
    if train_prompts & val_prompts:
        raise ValueError("train/validation prompt leakage")
    for name,rows in (("train",train),("validation",val)):
        if len({norm(x["prompt"]) for x in rows})!=len(rows):
            raise ValueError(f"duplicate prompts in {name}")
        expected=manifest.get("expected_language_counts",{}).get(name)
        if not isinstance(expected,dict) or set(expected)!={"hi","en"}:
            raise ValueError(f"expected language counts missing for {name}")
        actual={lang:sum(infer_language(x["prompt"])==lang for x in rows) for lang in ("hi","en")}
        if actual != expected:
            raise ValueError(f"language counts differ from manifest for {name}: {actual} != {expected}")
    return {
      "status":"STRUCTURE_AND_PATTERN_CHECKS_PASSED_PENDING_HUMAN_REVIEW",
      "training_performed":False,"optimizer_steps":0,
      "train_rows":len(train),"validation_rows":len(val),
      "train_language_counts":manifest["expected_language_counts"]["train"],
      "validation_language_counts":manifest["expected_language_counts"]["validation"],
      "train_sha256":hashlib.sha256((root/"train.jsonl").read_bytes()).hexdigest(),
      "validation_sha256":hashlib.sha256((root/"validation.jsonl").read_bytes()).hexdigest(),
      "manifest_sha256":hashlib.sha256((root/"manifest.json").read_bytes()).hexdigest(),
      "prompt_leakage":False,"scenario_family_overlap":False,
      "scenario_family_map_sha256":hashlib.sha256((root/"scenario_families.json").read_bytes()).hexdigest(),
      "pii_pattern_matches":0,
      "human_review":"PENDING","training_approval":"DENIED_PENDING_REVIEW"
    }

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--root",type=Path,default=Path(__file__).resolve().parent)
    print(json.dumps(validate(ap.parse_args().root),ensure_ascii=False,indent=2))
