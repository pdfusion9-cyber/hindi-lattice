#!/usr/bin/env python3
"""Prepare a deterministic, source-attributed external benchmark from TEST splits only.

This tool does not write training data, run optimizer steps, or change model weights.
"""
import argparse
import hashlib
import json
import random
from pathlib import Path

from datasets import load_dataset
from huggingface_hub import HfApi

BASE_REVISION = "7cbe444cd1e45e25197cfa0f683b2cb575858169"
ADAPTER_SOURCE_RUN_ID = 50444625709
ADAPTER_SHA256 = "a553bbc7a94f4f6963236764030ad61965a07b7a266db821267a9e07ae24b778"
SEED = 20261219
PER_SOURCE = 8

SOURCES = [
    {"id":"nvidia/GSM8K-Hi","config":None,"split":"test","license":"CC-BY-4.0","language":"hi","url":"https://huggingface.co/datasets/nvidia/GSM8K-Hi"},
    {"id":"datatune/LogiQA2.0","config":None,"split":"test","license":"MIT (dataset card)","language":"en","url":"https://huggingface.co/datasets/datatune/LogiQA2.0"},
    {"id":"ai4bharat/ai2_arc-hi","config":"ARC-Challenge","split":"test","license":"CC-BY-SA-4.0","language":"hi","url":"https://huggingface.co/datasets/ai4bharat/ai2_arc-hi"}
]

def req(v, field):
    if not isinstance(v,str) or not v.strip():
        raise ValueError("missing field "+field)
    return v.strip()

def load_pinned(source):
    info=HfApi().dataset_info(source["id"],revision="main")
    if not info.sha:
        raise RuntimeError("could not resolve immutable commit for "+source["id"])
    kw={"path":source["id"],"split":source["split"],"revision":info.sha,"trust_remote_code":False}
    if source["config"]:
        kw["name"]=source["config"]
    ds=load_dataset(**kw)
    if len(ds)<PER_SOURCE:
        raise RuntimeError("not enough test rows in "+source["id"])
    return ds,info.sha

def convert(source,row,i):
    if source["id"]=="nvidia/GSM8K-Hi":
        q=req(row.get("question"),"question")
        gold=req(row.get("answer"),"answer")
        return {"id":f"EXT-GSM8KHI-{i:02d}","domain":"Hindi mathematics","language_tag":"hi",
        "prompt":"इस गणितीय शब्द-प्रश्न को हल करें। आवश्यक गणना के चरण दिखाएँ और अंत में उत्तर अलग दें।\n\n"+q,
        "criteria":["सही अंतिम संख्यात्मक उत्तर","गणना के चरण सही","सभी दी गई मात्राओं और शर्तों का उपयोग","उत्तर स्पष्ट और प्रश्न के अनुरूप"],"gold":gold,
        "source_dataset":source["id"],"source_license":source["license"]}
    if source["id"]=="datatune/LogiQA2.0":
        # Some mirrors expose a JSONL record in one column; others expose a
        # flattened MRC record. Normalize both, and accept common passage aliases.
        serialized=row.get("text")
        if isinstance(serialized,str) and serialized.lstrip().startswith("{"):
            try:
                parsed=json.loads(serialized)
            except json.JSONDecodeError as exc:
                raise ValueError("LogiQA text column begins with JSON but is not a valid JSON record") from exc
            if isinstance(parsed,dict) and ("question" in parsed or "options" in parsed):
                row=parsed
        if "question" not in row or "options" not in row or "answer" not in row:
            raise ValueError("LogiQA MRC row missing required question/options/answer fields; available keys="+",".join(sorted(map(str,row.keys()))))
        passage_value=None
        for passage_key in ("text","passage","context","paragraph","article","document"):
            candidate=row.get(passage_key)
            if isinstance(candidate,str) and candidate.strip() and not candidate.lstrip().startswith("{"):
                passage_value=candidate
                break
        if passage_value is None:
            raise ValueError("LogiQA MRC row has no supported passage field; available keys="+",".join(sorted(map(str,row.keys()))))
        passage=req(passage_value,"passage")
        q=req(row.get("question"),"question")
        opts=row.get("options")
        if not isinstance(opts,(list,tuple)) or len(opts)<2: raise ValueError("bad LogiQA options")
        labels="ABCDEFGHIJKLMNOPQRSTUVWXYZ"
        lines=[]
        norm=[]
        for j,o in enumerate(opts):
            o=req(o,"option")
            lines.append(f"{labels[j]}. {o}")
            norm.append(o)
        ans=row.get("answer")
        if isinstance(ans,int): idx=ans
        elif isinstance(ans,str):
            a=ans.strip().upper()
            idx=labels.index(a) if a in labels else int(a)
        else: raise ValueError("bad LogiQA answer")
        if not 0<=idx<len(norm): raise ValueError("answer index out of range")
        return {"id":f"EXT-LOGIQA20-{i:02d}","domain":"English logical reasoning","language_tag":"en",
        "prompt":"Read the passage, select the best answer, and explain why it follows from the text.\n\nPassage:\n"+passage+"\n\nQuestion:\n"+q+"\n\nOptions:\n"+"\n".join(lines),
        "criteria":["Correct option letter","Reasoning follows from passage","No unsupported inference","Briefly justify choice over alternatives"],
        "gold":f"{labels[idx]}. {norm[idx]}","source_dataset":source["id"],"source_license":source["license"]}
    q=req(row.get("question"),"ARC question")
    choices=row.get("choices")
    if not isinstance(choices,dict): raise ValueError("bad ARC choices")
    labs,txts=choices.get("label"),choices.get("text")
    if not isinstance(labs,list) or not isinstance(txts,list) or len(labs)!=len(txts) or len(labs)<2: raise ValueError("bad ARC labels/text")
    norm={}
    lines=[]
    for lab,opt in zip(labs,txts):
        lab=req(lab,"choice label").upper()
        opt=req(opt,"choice text")
        norm[lab]=opt
        lines.append(f"{lab}. {opt}")
    key=req(row.get("answerKey"),"answerKey").upper()
    if key not in norm: raise ValueError("ARC answerKey not in choices")
    return {"id":f"EXT-ARC-HI-{i:02d}","domain":"Hindi science reasoning","language_tag":"hi",
    "prompt":"विज्ञान प्रश्न का सही विकल्प चुनें और वैज्ञानिक कारण स्पष्ट करें।\n\nप्रश्न: "+q+"\n\nविकल्प:\n"+"\n".join(lines),
    "criteria":["सही विकल्प","तथ्यात्मक वैज्ञानिक कारण","परिस्थिति का सही विश्लेषण","चयन का संक्षिप्त औचित्य"],
    "gold":f"{key}. {norm[key]}","source_dataset":source["id"],"source_license":source["license"]}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    cases=[]
    provenance=[]
    for src in SOURCES:
        ds,rev=load_pinned(src)
        rng=random.Random(str(SEED)+":"+src["id"])
        picks=rng.sample(range(len(ds)),PER_SOURCE)
        start=len(cases)
        for i,idx in enumerate(picks,1):
            cases.append(convert(src,ds[idx],i))
        provenance.append({"dataset_id":src["id"],"revision":rev,"config":src["config"],"split":src["split"],
        "license":src["license"],"language":src["language"],"purpose":"external evaluation only; not training",
        "sample_count":PER_SOURCE,"dataset_rows":len(ds),"source_url":src["url"],
        "normalized_cases_sha256":hashlib.sha256(json.dumps(cases[start:],ensure_ascii=False,sort_keys=True).encode()).hexdigest()})
    if len(cases)!=24 or len({x["id"] for x in cases})!=24: raise RuntimeError("expected 24 unique cases")
    benchmark={"schema_version":1,"benchmark_id":"neurocore_external_sources_blind_24_v1","created_utc":"2026-12-19",
    "base_model_id":"zenteiq-ai/Dhir-2B","base_revision":BASE_REVISION,"adapter_source_run_id":ADAPTER_SOURCE_RUN_ID,
    "adapter_sha256":ADAPTER_SHA256,"source_policy":"TEST splits only; evaluation-only; no optimizer updates",
    "sources":provenance,"cases":cases}
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(benchmark,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    m=a.output.with_name("external_source_provenance.json")
    m.write_text(json.dumps({"benchmark_id":benchmark["benchmark_id"],"sources":provenance,
    "case_count":len(cases),"benchmark_sha256":hashlib.sha256(a.output.read_bytes()).hexdigest(),
    "training_performed":False,"model_weights_modified":False},indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"status":"prepared","case_count":24,"source_count":3,"training_performed":False,"weights_modified":False},indent=2))
if __name__=="__main__": main()
