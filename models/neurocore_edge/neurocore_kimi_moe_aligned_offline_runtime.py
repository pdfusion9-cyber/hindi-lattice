#!/usr/bin/env python3
"""Execute an aligned, partial routed-expert pass from NCBAF3 only.

The map contains eight sampled router rows and eight routed experts' aligned
W1/W3 neuron rows plus W2 output rows. Routing is therefore top-k among those
eight candidates, and the returned expert output is a four-row slice, not a
complete Kimi MoE layer or decoder.
"""
from __future__ import annotations
import argparse, hashlib, json, math
from pathlib import Path
from typing import Any

from neurocore_internal_weight_generator import InternalWeightGenerator
from neurocore_offline_atom_tensor_runtime import OfflineAtomTensorRuntime
from neurocore_kimi_cpu_moe import _situ_mul

def _sigmoid(x: float) -> float:
    x=max(-80.0,min(80.0,float(x)))
    return 1.0/(1.0+math.exp(-x))

def _sha(values: list[float]) -> str:
    return hashlib.sha256(json.dumps(values,separators=(",",":"),allow_nan=False).encode()).hexdigest()

def _find_record(metadata: dict[str,dict[str,Any]], predicate, label: str) -> str:
    matches=[name for name,record in metadata.items() if predicate(name,record)]
    if len(matches)!=1:
        raise RuntimeError(f"{label}: expected exactly one mapped tensor, found {len(matches)}")
    return matches[0]

def run_partial_moe(archive: Path, manifest: Path, report_path: Path,
                    *, top_k: int=2) -> dict[str,Any]:
    report=json.loads(report_path.read_text(encoding="utf-8"))
    metadata=report.get("mapped_tensors")
    if not isinstance(metadata,dict) or not metadata:
        raise RuntimeError("map report has no tensor-task metadata")
    if top_k<1: raise ValueError("top_k must be positive")

    generator=InternalWeightGenerator(archive,manifest,cache_bytes=64*1024*1024)
    runtime=OfflineAtomTensorRuntime(generator)
    mapped_layers={int(record["layer"]) for record in metadata.values() if record.get("layer") is not None}
    if len(mapped_layers)!=1:
        raise RuntimeError(f"expected one mapped MoE layer; found {sorted(mapped_layers)}")
    layer=next(iter(mapped_layers))
    router_key_suffix=f"language_model.model.layers.{layer}.block_sparse_moe.gate.weight"
    bias_key_suffix=f"language_model.model.layers.{layer}.block_sparse_moe.gate.e_score_correction_bias"

    bias_name=_find_record(metadata,lambda n,m:str(m.get("tensor_key","")).endswith(bias_key_suffix),"router correction bias")
    bias=runtime.native_vector(bias_name)
    if len(bias)!=896:
        raise RuntimeError(f"router correction bias must cover 896 experts; found {len(bias)}")

    router_rows=[]
    for name,record in metadata.items():
        task_id=str(record.get("task_id",""))
        if (str(record.get("tensor_key","")).endswith(router_key_suffix)
                and "::expert_" in task_id):
            expert_id=int(task_id.rsplit("::expert_",1)[1])
            row=runtime.native_vector(name)
            if len(row)!=7168:
                raise RuntimeError(f"router row for expert {expert_id} must have 7168 values")
            router_rows.append((expert_id,name,row))
    router_rows.sort(key=lambda item:item[0])
    if len(router_rows)!=8 or len({x[0] for x in router_rows})!=8:
        raise RuntimeError(f"expected 8 distinct candidate router rows; found {len(router_rows)}")

    hidden=[0.01*math.sin((i+1)*0.0017)+0.0025*math.cos((i+1)*0.0009) for i in range(7168)]
    scored=[]
    for expert_id,name,row in router_rows:
        logit=math.fsum(w*x for w,x in zip(row,hidden))
        score=_sigmoid(logit)
        scored.append({"expert_id":expert_id,"tensor":name,"logit":logit,
                       "sigmoid_score":score,"choice_score":score+float(bias[expert_id])})
    selected=sorted(scored,key=lambda item:(-item["choice_score"],item["expert_id"]))[:min(top_k,len(scored))]
    raw_weights=[item["sigmoid_score"] for item in selected]
    denominator=math.fsum(raw_weights)
    if denominator<=0 or not math.isfinite(denominator): raise RuntimeError("selected route weights cannot be normalized")
    weights=[x/denominator for x in raw_weights]

    latent=[0.01*math.sin((i+1)*0.0021)-0.003*math.cos((i+1)*0.0011) for i in range(3584)]
    selected_outputs=[]
    for item in selected:
        expert_id=int(item["expert_id"])
        names={}
        records={}
        for name,record in metadata.items():
            if record.get("expert") is not None and record.get("layer") is not None and int(record["expert"])==expert_id and int(record["layer"])==layer:
                projection=record.get("projection")
                if projection in {"w1","w2","w3"}:
                    names[str(projection)]=name
                    records[str(projection)]=record
        if set(names)!={"w1","w2","w3"}:
            raise RuntimeError(f"expert {expert_id}: missing W1/W2/W3 mapped slice")
        s1=runtime.tensor_shape(names["w1"]);s3=runtime.tensor_shape(names["w3"]);s2=runtime.tensor_shape(names["w2"])
        if len(s1)!=2 or len(s2)!=2 or s1!=s3 or s1[1]!=3584 or s1[0]!=4 or s2[0]!=4 or s2[1]!=3072:
            raise RuntimeError(f"expert {expert_id}: sampled W1/W3/W2 shapes are incompatible: {s1}, {s3}, {s2}")
        row1=records["w1"].get("sampled_row_start")
        row3=records["w3"].get("sampled_row_start")
        if row1 is None or row1!=row3:
            raise RuntimeError(f"expert {expert_id}: W1/W3 sampled neuron coordinates are not aligned")
        column_start=int(row1)
        if column_start<0 or column_start+s1[0]>s2[1]:
            raise RuntimeError(f"expert {expert_id}: aligned W2 input-column range is out of bounds")

        gate=runtime.native_matvec(names["w1"],latent)
        up=runtime.native_matvec(names["w3"],latent)
        intermediate=[_situ_mul(float(g),float(u),4.0,25.0) for g,u in zip(gate,up)]
        down=runtime.native_tensor_values(names["w2"])
        down_output=[
            math.fsum(down[r*s2[1]+column_start+i]*intermediate[i] for i in range(len(intermediate)))
            for r in range(s2[0])
        ]
        if any(not math.isfinite(x) for x in down_output):
            raise RuntimeError(f"expert {expert_id}: partial W2 output is non-finite")
        selected_outputs.append(down_output)

    combined=[
        math.fsum(weight*output[i] for weight,output in zip(weights,selected_outputs))
        for i in range(4)
    ]
    stats=runtime.stats()
    if (stats.get("network_fetch_during_generation") is not False
            or stats.get("original_checkpoint_required_at_runtime") is not False
            or stats.get("decoded_weights_written_to_disk") is not False):
        raise RuntimeError("runtime violated map-only execution constraints")
    proof={
        "status":"PASS_ALIGNED_REAL_KIMI_ROUTED_EXPERT_SLICE_FROM_NCBAF3",
        "model_id":report.get("source_model"),
        "revision":report.get("source_revision"),
        "layer_index":layer,
        "router_candidates_total":896,
        "router_candidate_rows_mapped":len(router_rows),
        "routing_scope":"top-k among 8 mapped candidate router rows, not all 896 logits",
        "top_k":len(selected),
        "selected_expert_ids":[int(item["expert_id"]) for item in selected],
        "selected_route_weights":weights,
        "w1_w3_aligned_neuron_rows_per_expert":4,
        "w2_output_rows_per_expert":4,
        "expert_intermediate_scope":"4 selected neuron channels from a 3072-wide expert MLP",
        "latent_input_kind":"deterministic synthetic 3584-wide vector",
        "router_input_kind":"deterministic synthetic 7168-wide vector",
        "selected_expert_outputs":[{"expert_id":int(item["expert_id"]),
                                    "partial_output":output,"sha256":_sha(output)}
                                   for item,output in zip(selected,selected_outputs)],
        "combined_partial_output":combined,
        "combined_partial_output_sha256":_sha(combined),
        "runtime_stats":stats,
        "network_calls_during_runtime":0,
        "original_checkpoint_required_at_runtime":False,
        "decoded_weights_written_to_disk":False,
        "complete_expert_mlp_executed":False,
        "complete_moe_layer_executed":False,
        "full_decoder_generation":False
    }
    report["aligned_partial_moe_runtime"]=proof
    report["status"]="PASS_REAL_KIMI_MAP_ONLY_WITH_ALIGNED_PARTIAL_MOE_CPU"
    report_path.write_text(json.dumps(report,indent=2,sort_keys=True,allow_nan=False)+"\n",encoding="utf-8")
    return proof

def main()->int:
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive",type=Path,required=True)
    p.add_argument("--manifest",type=Path,required=True)
    p.add_argument("--report",type=Path,required=True)
    p.add_argument("--top-k",type=int,default=2)
    a=p.parse_args()
    proof=run_partial_moe(a.archive,a.manifest,a.report,top_k=a.top_k)
    print(json.dumps(proof,indent=2,sort_keys=True,allow_nan=False))
    return 0
if __name__=="__main__": raise SystemExit(main())
