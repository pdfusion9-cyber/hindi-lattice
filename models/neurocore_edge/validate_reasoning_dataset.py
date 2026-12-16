"""Deterministic quality gates for the bilingual NeuroCore reasoning SFT candidate."""
from __future__ import annotations
import argparse, hashlib, json, re
from collections import Counter
from pathlib import Path

REQUIRED_FIELDS={"id","scenario_id","language","task","prompt","response","expected_points"}
PII_PATTERNS=[
 re.compile(r"(?i)\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b"),
 re.compile(r"(?<!\d)(?:\+91[ -]?)?[6-9]\d{9}(?!\d)"),
 re.compile(r"(?<!\d)\d{12}(?!\d)"),
 re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b"),
]
DEVANAGARI=re.compile(r"[\u0900-\u097F]")

def sha256_file(path: Path) -> str:
 digest=hashlib.sha256()
 with path.open("rb") as stream:
  for chunk in iter(lambda:stream.read(1024*1024),b""):
   digest.update(chunk)
 return digest.hexdigest()

def read_jsonl(path: Path):
 rows=[]
 for line_number,line in enumerate(path.read_text(encoding="utf-8").splitlines(),1):
  if not line.strip(): continue
  try: row=json.loads(line)
  except json.JSONDecodeError as exc: raise ValueError(f"invalid JSON at {path}:{line_number}") from exc
  if not isinstance(row,dict): raise ValueError(f"row must be an object at {path}:{line_number}")
  rows.append(row)
 return rows

def _validate_rows(rows, split):
 ids=set(); prompts=set(); scenarios={}
 for index,row in enumerate(rows,1):
  if set(row)!=REQUIRED_FIELDS:
   raise ValueError(f"{split} row {index}: fields must be exactly {sorted(REQUIRED_FIELDS)}")
  for key in ("id","scenario_id","language","task","prompt","response"):
   if not isinstance(row[key],str) or not row[key].strip():
    raise ValueError(f"{split} row {index}: {key} must be non-empty text")
  if row["id"] in ids: raise ValueError(f"{split}: duplicate id {row['id']}")
  ids.add(row["id"])
  prompt_key=" ".join(row["prompt"].casefold().split())
  if prompt_key in prompts: raise ValueError(f"{split}: duplicate prompt {row['id']}")
  prompts.add(prompt_key)
  if row["language"] not in {"hi","en"}: raise ValueError(f"{split} row {index}: unsupported language")
  if row["language"]=="hi" and not DEVANAGARI.search(row["prompt"]+" "+row["response"]):
   raise ValueError(f"{split} row {index}: Hindi row lacks Devanagari text")
  if row["language"]=="en" and DEVANAGARI.search(row["prompt"]+" "+row["response"]):
   raise ValueError(f"{split} row {index}: English row contains Devanagari text")
  if len(row["response"].split()) < 12: raise ValueError(f"{split} row {index}: response is too short for reasoning supervision")
  points=row["expected_points"]
  if not isinstance(points,list) or not points or not all(isinstance(p,str) and p.strip() for p in points):
   raise ValueError(f"{split} row {index}: expected_points must be a non-empty text list")
  response=row["response"].casefold()
  missing=[p for p in points if p.casefold() not in response]
  if missing: raise ValueError(f"{split} row {index}: response misses expected points {missing}")
  combined=" ".join([row["prompt"],row["response"]])
  if any(pattern.search(combined) for pattern in PII_PATTERNS):
   raise ValueError(f"{split} row {index}: PII-like pattern detected")
  scenarios.setdefault(row["scenario_id"],[]).append(row)
 for scenario,paired in scenarios.items():
  if len(paired)!=2 or {r["language"] for r in paired}!={"hi","en"}:
   raise ValueError(f"{split}: scenario {scenario} must have exactly one Hindi and one English row")
  if paired[0]["task"]!=paired[1]["task"]:
   raise ValueError(f"{split}: scenario {scenario} language pair has mismatched task")
 return scenarios,ids

def validate_dataset(data_dir: Path) -> dict:
 manifest=json.loads((data_dir/"manifest.json").read_text(encoding="utf-8"))
 train=read_jsonl(data_dir/"train.jsonl")
 validation=read_jsonl(data_dir/"validation.jsonl")
 train_scenarios,train_ids=_validate_rows(train,"train")
 validation_scenarios,validation_ids=_validate_rows(validation,"validation")
 overlap=set(train_scenarios)&set(validation_scenarios)
 if overlap: raise ValueError(f"train/validation scenario leakage: {sorted(overlap)}")
 if len(train)!=manifest.get("train_rows") or len(validation)!=manifest.get("validation_rows"):
  raise ValueError("row counts do not match manifest")
 observed_total=dict(Counter(r["language"] for r in train+validation))
 observed_parts={
  "train":dict(Counter(r["language"] for r in train)),
  "validation":dict(Counter(r["language"] for r in validation))
 }
 if observed_total!=manifest.get("languages") or observed_parts!=manifest.get("partition_language_counts"):
  raise ValueError("language counts do not match manifest")
 if len(train_scenarios)!=manifest.get("train_scenarios") or len(validation_scenarios)!=manifest.get("validation_scenarios"):
  raise ValueError("scenario counts do not match manifest")
 task_counts=dict(Counter(r["task"] for r in train))
 if len(task_counts)<8: raise ValueError("training set must cover at least eight reasoning task families")
 if manifest.get("status")!="PENDING_INDEPENDENT_HUMAN_REVIEW":
  raise ValueError("candidate must remain pending independent review")
 permissions=manifest.get("permissions",{})
 if permissions.get("internal_training_allowed") is not False or permissions.get("scale_training_approved") is not False:
  raise ValueError("candidate training permissions must remain denied pending review")
 return {
  "status":"CANDIDATE_VALIDATION_PASSED_PENDING_HUMAN_REVIEW",
  "train_rows":len(train),"validation_rows":len(validation),
  "train_scenarios":len(train_scenarios),"validation_scenarios":len(validation_scenarios),
  "language_counts":observed_total,"partition_language_counts":observed_parts,
  "training_task_counts":task_counts,
  "train_sha256":sha256_file(data_dir/"train.jsonl"),
  "validation_sha256":sha256_file(data_dir/"validation.jsonl"),
  "human_review_required":True,"training_authorized":False,
  "pii_pattern_scan":"no patterns detected; not a comprehensive privacy audit",
  "semantic_factual_review":"not performed by independent human reviewers"
 }

def main():
 parser=argparse.ArgumentParser(description=__doc__)
 parser.add_argument("--data-dir",type=Path,default=Path(__file__).parent/"reasoning_sft_candidate_v2")
 parser.add_argument("--output",type=Path)
 args=parser.parse_args()
 report=validate_dataset(args.data_dir)
 text=json.dumps(report,ensure_ascii=False,indent=2)
 print(text)
 if args.output: args.output.write_text(text+"\n",encoding="utf-8")

if __name__=="__main__": main()
