"""Fetch owner-authorized public datasets, normalize SFT rows, split deterministically,
and emit revision/hash/provenance manifests. Never touches canonical model weights.
"""
from __future__ import annotations
import argparse, hashlib, json, random, re, subprocess
from pathlib import Path
from datasets import load_dataset
from huggingface_hub import HfApi

SEED=20261219
MAX_TRAIN_PER_SOURCE=1000
VAL_PER_SOURCE=100
SOURCES=[
 {"id":"openai/gsm8k","revision":None,"config":"main","split":"train","license":"MIT","language":"en","kind":"gsm8k"},
 {"id":"tau/commonsense_qa","revision":None,"split":"train","license":"MIT","language":"en","kind":"commonsenseqa"},
 {"id":"allenai/ai2_arc","revision":None,"config":"ARC-Challenge","row_source":"allenai/ai2_arc:ARC-Challenge","split":"train","license":"CC-BY-SA-4.0","language":"en","kind":"arc"},
 {"id":"allenai/ai2_arc","revision":None,"config":"ARC-Easy","row_source":"allenai/ai2_arc:ARC-Easy","split":"train","license":"CC-BY-SA-4.0","language":"en","kind":"arc"},
 {"id":"aaditya/databricks-dolly-15k-Hindi","revision":None,"split":"train","license":"CC-BY-SA-3.0","language":"hi","kind":"dolly"}
]
def sha(b): return hashlib.sha256(b).hexdigest()
def normrow(i,lang,task,prompt,response,source,lic):
 if not all(isinstance(x,str) and x.strip() for x in (prompt,response)):
  raise ValueError(f"empty prompt/response in {source} row {i}")
 return {"id":f"{source.replace('/','_')}-{i}","language":lang,"task":task,
 "prompt":prompt.strip(),"response":response.strip(),"source_dataset":source,"source_license":lic}
def convert(src,row,i):
 k=src["kind"]; ds=src.get("row_source",src["id"]); lic=src["license"]; lang=src["language"]
 if k=="gsm8k":
  return normrow(i,lang,"math_reasoning","Solve this math word problem. Show concise calculation steps and the final answer.\n\n"+row["question"],row["answer"],ds,lic)
 if k=="commonsenseqa":
  stem=row["question"]; choices=row["choices"]
  opts="\n".join(f'{x["label"]}. {x["text"]}' for x in choices)
  key=row["answerKey"]; ans=next((x["text"] for x in choices if x["label"]==key),None)
  if ans is None: raise ValueError("CommonsenseQA answerKey does not match choice labels")
  prompt="Choose the best commonsense answer and explain briefly.\n\n"+stem+"\n"+opts
  return normrow(i,lang,"commonsense_reasoning",prompt,f"{key}. {ans}",ds,lic)
 if k=="arc":
  q=row["question"]; c=row["choices"]; labels=c["label"]; texts=c["text"]; key=row["answerKey"]
  if len(labels)!=len(texts) or key not in labels: raise ValueError("ARC malformed choice schema")
  opts="\n".join(f"{a}. {b}" for a,b in zip(labels,texts))
  ans=texts[labels.index(key)]
  return normrow(i,lang,"science_reasoning","Answer this science question, choose an option, and explain the scientific basis.\n\n"+q+"\n"+opts,f"{key}. {ans}",ds,lic)
 if k=="dolly":
  instruction=row.get("instruction",""); context=row.get("context",""); response=row.get("response","")
  prompt=instruction+("\n\nContext:\n"+context if context else "")
  return normrow(i,lang,row.get("category","instruction_following"),prompt,response,ds,lic)
 raise ValueError("unknown source kind")
def main():
 p=argparse.ArgumentParser();p.add_argument("--output",type=Path,required=True);a=p.parse_args()
 a.output.mkdir(parents=True,exist_ok=True); train=[];val=[];prov=[]
 for src in SOURCES:
  rev=src["revision"] or HfApi().dataset_info(src["id"],revision="main").sha
  if not rev: raise RuntimeError("unable to pin dataset revision "+src["id"])
  if src["kind"]=="gsm8k":
   import tempfile
   with tempfile.TemporaryDirectory() as td:
    subprocess.run(["git","clone","--depth","1","--branch",rev,"https://github.com/openai/grade-school-math.git",td],check=True,capture_output=True,text=True)
    import csv
    csv_path=Path(td)/"grade_school_math"/"data"/"train.jsonl"
    ds=[json.loads(line) for line in csv_path.read_text(encoding="utf-8").splitlines() if line.strip()]
  else:
   kw={"path":src["id"],"split":src["split"],"revision":rev,"trust_remote_code":False}
   if src.get("config"):kw["name"]=src["config"]
   ds=load_dataset(**kw)
  rows=[]
  for ix,r in enumerate(ds):
   try: rows.append(convert(src,r,ix))
   except Exception as e: raise RuntimeError(f"schema conversion failed source={src['id']} revision={rev} row={ix} keys={list(r.keys())}: {e}") from e
  if len(rows)<VAL_PER_SOURCE+1: raise RuntimeError("source too small for deterministic holdout "+src["id"])
  rng=random.Random(SEED+len(src["id"])); rng.shuffle(rows)
  nval=min(VAL_PER_SOURCE,max(1,len(rows)//10)); val_rows=rows[:nval]; tr_rows=rows[nval:nval+MAX_TRAIN_PER_SOURCE]
  if not tr_rows or not val_rows: raise RuntimeError("empty train/validation split")
  train.extend(tr_rows);val.extend(val_rows)
  prov.append({"dataset_id":src["id"],"source_key":src.get("row_source",src["id"]),"revision":rev,"config":src.get("config"),"upstream_split":src["split"],"license":src["license"],"language":src["language"],"source_rows":len(ds),"normalized_train_rows":len(tr_rows),"normalized_validation_rows":len(val_rows),"source_url":"https://huggingface.co/datasets/"+src["id"],"train_sha256":sha(json.dumps(tr_rows,ensure_ascii=False,sort_keys=True).encode()),"validation_sha256":sha(json.dumps(val_rows,ensure_ascii=False,sort_keys=True).encode()),"attribution_required":True})
 def write(name,rows):
  data="".join(json.dumps(x,ensure_ascii=False)+"\n" for x in rows).encode()
  (a.output/name).write_bytes(data);return sha(data)
 trhash=write("train.jsonl",train);vhash=write("validation.jsonl",val)
 from collections import Counter
 total_lang=dict(Counter(x["language"] for x in train+val))
 partition_lang={"train":dict(Counter(x["language"] for x in train)),"validation":dict(Counter(x["language"] for x in val))}
 manifest={"schema_version":1,"dataset_id":"neurocore_multisource_sft_v1","created_utc":"2026-12-19","seed":SEED,"source_registry":"approved_source_registry.json","sources":prov,"train_rows":len(train),"validation_rows":len(val),"languages":total_lang,"partition_language_counts":partition_lang,"train_sha256":trhash,"validation_sha256":vhash,"train_source_license_terms":["MIT","CC-BY-SA-4.0","CC-BY-SA-3.0"],"raw_data_redistribution_allowed":False,"training_authorization":"bounded internal research pilot only; up to 100 LoRA optimizer steps","base_weights_trainable":False,"base_weights_merge_or_overwrite":False,"official_test_splits_used":False,"validation_used_for_optimizer_updates":False,"permissions":{"cpu_mechanics_pilot_only":True,"internal_training_allowed":True,"scale_training_approved":False},"requires_independent_review_before_optimizer_steps":False,"internal_training_approval":{"approved":False,"approval_id":null,"reviewer":null,"reviewed_at":null}}
 (a.output/"manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+"\n")
 print(json.dumps({"status":"DATA_READY_AND_HASHED","train_rows":len(train),"validation_rows":len(val),"source_count":len(prov),"train_sha256":trhash,"validation_sha256":vhash,"optimizer_steps_performed":0,"model_weights_modified":False},indent=2))
if __name__=="__main__":main()
