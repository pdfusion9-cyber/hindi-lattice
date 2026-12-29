#!/usr/bin/env python3
"""Partitioned metadata-only builder for NeuroCore's Kimi parameter atlas.

Consumes the 20 already verified shard-header inventory artifacts. It never
fetches, decodes, modifies, or embeds model weight payloads. Tensor atom IDs
are stable identifiers only, not learned value atoms or a compressed model.
"""
from __future__ import annotations
import argparse, collections, gzip, hashlib, heapq, json, math, re
from pathlib import Path
from typing import Any, Iterator
try:
    import orjson
except ImportError:
    orjson = None

MODEL_ID = "moonshotai/Kimi-K3.1-Pro"
REVISION = "c51ef0766d2cef8b78c972f97710245f9866c939"
INDEX_SHA256 = "6500b553254ae3955e19bbf93d8cf3eee17101df4430493b33ce44d8ea1e2925"
WORKERS, TENSORS, SHARDS, PAYLOAD = 20, 497340, 96, 1561217377280
DSA = tuple(range(3, 92, 4)) + (92,)
KDA = tuple(i for i in range(93) if i not in DSA)
LAYER_RE = re.compile(r"(?:^|\.)layers\.(\d+)(?:\.|$)", re.I)
EXPERT_RE = re.compile(r"(?:^|\.)(?:experts|routed_experts)\.(\d+)(?:\.|$)", re.I)
DTYPE_BYTES = {"U8": 1, "BF16": 2, "F32": 4}


def loads(data: bytes | str) -> Any:
    return orjson.loads(data) if orjson else json.loads(data)


def dumps(value: Any) -> bytes:
    return (orjson.dumps(value, option=orjson.OPT_SORT_KEYS) if orjson else
            json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode())


def stable_id(prefix: str, name: str) -> str:
    raw = f"{MODEL_ID}\0{REVISION}\0{name}".encode()
    return prefix + hashlib.sha256(raw).hexdigest()


def classify(key: str) -> dict[str, Any]:
    low = key.casefold()
    lm = LAYER_RE.search(key)
    layer = int(lm.group(1)) if lm else None
    shared = re.search(r"(?:^|\.)(?:shared_experts|shared_expert)(?:\.(\d+))?(?:\.|$)", key, re.I)
    expert = EXPERT_RE.search(key)
    if any(t in low for t in ("vision", "moonvit", "visual")): role = "vision"
    elif shared: role = "shared_expert"
    elif expert: role = "routed_expert"
    elif "block_sparse_moe.routed_expert_" in low: role = "routed_latent"
    elif any(t in low for t in ("router", "block_sparse_moe.gate", "expert_gate")): role = "router"
    elif any(t in low for t in ("self_attn", "attention", ".kda.", ".mla.", ".dsa.", "indexer")): role = "attention"
    elif any(t in low for t in ("embed_tokens", "tok_embeddings", "word_embeddings")): role = "embedding"
    elif "lm_head" in low or "output_projection" in low: role = "output_head"
    elif "mm_projector." in low: role = "multimodal_projector"
    elif "res_proj" in low: role = "residual_projection"
    elif low.endswith("norm.weight") or "layernorm.weight" in low: role = "normalization"
    elif any(t in low for t in (".mlp.", "dense_h_to_4h", "dense_4h_to_h")): role = "mlp"
    else: role = "other"
    return {"role": role, "layer": layer,
            "expert": int(expert.group(1)) if expert and role == "routed_expert" else None,
            "shared_expert": int(shared.group(1)) if shared and shared.group(1) is not None else None}


def storage_kind(name: str) -> str:
    if name.endswith(".weight_packed"): return "mxfp4_packed"
    if name.endswith(".weight_scale"): return "mxfp4_e8m0_scale"
    return "native"


def operation(role: str, name: str, storage: str, layer: int | None) -> tuple[str, str, str]:
    leaf, low = name.rsplit(".", 1)[-1], name.casefold()
    if role == "routed_expert":
        projection = name.rsplit(".experts.", 1)[-1].split(".", 1)[-1].split(".", 1)[0]
        node = {"w1":"expert_gate", "w3":"expert_up", "w2":"expert_down"}.get(projection, "expert_projection")
        return "moe.routed_expert", f"{node}.{storage}", "dynamic_top16_selected_by_layer_router"
    if role == "shared_expert":
        stem = name.rsplit(".shared_experts.", 1)[-1]
        return "moe.shared_expert", "shared_" + stem.rsplit(".", 1)[0], "shared_branch_when_layer_active"
    if role == "routed_latent":
        stem = name.rsplit(".block_sparse_moe.", 1)[-1]
        return "moe.routed_latent", "latent_" + stem.rsplit(".", 1)[0], "always_executed_when_layer_active"
    if role == "router":
        return "moe.router", "router_correction_bias" if "correction_bias" in low else "router_gate", "executed_before_top16_expert_selection"
    if role == "attention":
        family = "attention.dsa_mla" if layer in DSA else "attention.kda"
        stem = name.rsplit(".self_attn.", 1)[-1] if ".self_attn." in name else name.rsplit(".layers.", 1)[-1]
        return family, "attention." + stem.removesuffix(".weight"), "always_executed_when_layer_active"
    if role == "residual_projection": return "attnres", "attnres." + leaf, "always_executed_in_residual_mix"
    if role == "normalization": return "normalization", "norm." + leaf, "always_executed_when_layer_active"
    if role == "mlp": return "dense_mlp", "mlp." + leaf, "layer0_dense_feed_forward"
    if role == "embedding": return "token_embedding", "embedding.lookup", "input_token_lookup"
    if role == "output_head": return "output_head", "lm_head.projection", "after_final_decoder_norm"
    if role == "vision": return "vision", "vision." + leaf, "conditional_on_vision_input"
    if role == "multimodal_projector": return "multimodal_projector", "multimodal." + leaf, "conditional_on_multimodal_input"
    return "other", "unclassified." + leaf, "preserve_and_audit_no_silent_drop"


def tensor_record(row: dict[str, Any], shard: dict[str, Any]) -> dict[str, Any]:
    name = row.get("tensor_key")
    if not isinstance(name, str) or not name: raise ValueError("missing tensor_key")
    if row.get("source_model") != MODEL_ID or row.get("source_revision") != REVISION: raise ValueError(f"{name}: source pin mismatch")
    if row.get("index_sha256") != INDEX_SHA256: raise ValueError(f"{name}: index SHA mismatch")
    shape, dtype, offsets = row.get("shape"), row.get("stored_dtype"), row.get("data_offsets")
    if not isinstance(shape, list) or not shape or any(type(x) is not int or x < 1 for x in shape): raise ValueError(f"{name}: invalid shape")
    if dtype not in DTYPE_BYTES or not isinstance(offsets, list) or len(offsets) != 2 or any(type(x) is not int for x in offsets): raise ValueError(f"{name}: invalid dtype/offsets")
    elements, (start, end) = math.prod(shape), offsets
    nbytes = elements * DTYPE_BYTES[dtype]
    if start < 0 or end < start or end - start != nbytes or int(row.get("stored_bytes", -1)) != nbytes: raise ValueError(f"{name}: shape/dtype/bytes mismatch")
    if row.get("source_shard") != shard.get("source_shard"): raise ValueError(f"{name}: shard disagreement")
    data_start, shard_size = int(shard.get("header_bytes", -1)), int(shard.get("shard_size_bytes", -1))
    if data_start < 8 or data_start + end > shard_size: raise ValueError(f"{name}: byte range exceeds shard")
    cls = classify(name)
    old_layer = row.get("layer_index")
    if cls["role"] == "vision":
        if cls["layer"] is not None or row.get("expert_index") is not None: raise ValueError(f"{name}: vision tensor assigned a decoder/expert index")
    elif cls["layer"] != old_layer or cls["expert"] != row.get("expert_index"):
        raise ValueError(f"{name}: atlas layer/expert mismatch")
    storage = storage_kind(name)
    chr_name = f"layer-{cls['layer']:03d}" if cls["layer"] is not None else "shared"
    chr_id = stable_id("NCGF1-CHR:", chr_name)
    family, node, policy = operation(cls["role"], name, storage, cls["layer"])
    pair = None; quant = None
    if storage == "mxfp4_packed":
        pair = name[:-len(".weight_packed")] + ".weight_scale"
        if len(shape) < 2 or shape[-1] * 2 % 32: raise ValueError(f"{name}: invalid MXFP4 width")
        quant = {"format":"MXFP4_E2M1_with_E8M0_scales", "group_size":32, "paired_scale_tensor_key":pair, "nibble_order":"low_nibble_first_then_high_nibble"}
    elif storage == "mxfp4_e8m0_scale":
        pair = name[:-len(".weight_scale")] + ".weight_packed"
        quant = {"format":"E8M0_scale_for_MXFP4", "group_size":32, "paired_packed_tensor_key":pair}
    return {"gene_id":stable_id("NCGF1-GENE:",name), "atom_id":stable_id("NCGF1-ATOM:",name),
      "chromosome_id":chr_id, "chromosome_name":chr_name, "tensor_key":name,
      "layer_index":cls["layer"], "source_atlas_layer_index":old_layer, "expert_index":cls["expert"],
      "shared_expert_index":cls["shared_expert"], "role":cls["role"], "operation_family":family,
      "operation_node":node, "execution_policy":policy, "stored_dtype":dtype, "stored_shape":shape,
      "storage_kind":storage, "payload_bytes":nbytes, "stored_elements":elements,
      "logical_parameter_elements_estimate":elements*2 if storage=="mxfp4_packed" else 0 if storage=="mxfp4_e8m0_scale" else elements,
      "source_shard":row["source_shard"], "source_header_sha256":shard.get("header_sha256"),
      "relative_data_offsets":offsets, "absolute_source_range":[data_start+start,data_start+end],
      "paired_tensor_key":pair, "quantization":quant, "payload_embedded":False}


def run_worker(input_dir: Path, output_dir: Path, worker_id: int) -> dict[str, Any]:
    if type(worker_id) is not int or not 0 <= worker_id < WORKERS: raise ValueError("worker_id must be 0..19")
    tp, sp, rp = (input_dir / f"worker-{worker_id:02d}.{suffix}" for suffix in ("tensors.jsonl","shards.json","summary.json"))
    if not all(p.is_file() for p in (tp,sp,rp)): raise FileNotFoundError(f"worker {worker_id}: incomplete source artifact")
    src = loads(rp.read_bytes())
    if (src.get("status")!="SHARD_HEADERS_VALIDATED_NO_WEIGHT_PAYLOAD_FETCHED" or src.get("worker_index")!=worker_id or src.get("worker_count")!=WORKERS or src.get("source_model")!=MODEL_ID or src.get("source_revision")!=REVISION or src.get("index_sha256")!=INDEX_SHA256): raise ValueError("source inventory identity/status mismatch")
    shard_rows=loads(sp.read_bytes())
    if not isinstance(shard_rows,list) or not shard_rows: raise ValueError("empty shard list")
    shards={x.get("source_shard"):x for x in shard_rows}
    if len(shards)!=len(shard_rows) or sorted(shards)!=sorted(src.get("assigned_shards",[])): raise ValueError("assigned shard coverage mismatch")
    rows=[]; counts=collections.Counter(); byte_counts=collections.Counter(); roles=collections.Counter(); stores=collections.Counter(); dtypes=collections.Counter(); families=collections.Counter(); logical=0
    with tp.open("rb") as stream:
        for line_no,line in enumerate(stream,1):
            if not line.strip(): continue
            row=loads(line); shard=shards.get(row.get("source_shard"))
            if shard is None: raise ValueError(f"line {line_no}: unassigned shard")
            rec=tensor_record(row,shard); rows.append(rec)
            counts[rec["source_shard"]]+=1; byte_counts[rec["source_shard"]]+=rec["payload_bytes"]
            roles[rec["role"]]+=1; stores[rec["storage_kind"]]+=1; dtypes[rec["stored_dtype"]]+=rec["payload_bytes"]; families[rec["operation_family"]]+=1; logical+=rec["logical_parameter_elements_estimate"]
    rows.sort(key=lambda x:x["tensor_key"])
    if len(rows)!=int(src.get("tensors_validated",-1)): raise ValueError("source tensor count mismatch")
    for name,meta in shards.items():
        if counts[name]!=int(meta.get("tensor_count",-1)) or byte_counts[name]!=int(meta.get("tensor_payload_bytes",-1)): raise ValueError(f"{name}: per-shard tensor/byte mismatch")
    output_dir.mkdir(parents=True,exist_ok=True); mp=output_dir/f"worker-{worker_id:02d}.parameter-map.jsonl.gz"
    with mp.open("wb") as raw:
        with gzip.GzipFile(fileobj=raw,mode="wb",compresslevel=1,mtime=0) as gz:
            for rec in rows: gz.write(dumps(rec)+b"\n")
    report={"status":"PASS_PARAMETER_ATLAS_WORKER","worker_id":worker_id,"worker_count":WORKERS,"source_model":MODEL_ID,"source_revision":REVISION,"index_sha256":INDEX_SHA256,"tensor_count":len(rows),"shard_count":len(shards),"source_payload_bytes":sum(byte_counts.values()),"logical_parameter_elements_estimate":logical,"role_counts":dict(sorted(roles.items())),"storage_counts":dict(sorted(stores.items())),"dtype_payload_bytes":dict(sorted(dtypes.items())),"operation_family_counts":dict(sorted(families.items())),"shards":sorted(shards),"parameter_map_file":mp.name,"parameter_map_bytes":mp.stat().st_size,"parameter_map_sha256":hashlib.sha256(mp.read_bytes()).hexdigest(),"source_payload_downloaded":False,"weight_values_decoded":False,"neurocore_parameters_modified":False,"training_started":False}
    (output_dir/f"worker-{worker_id:02d}.summary.json").write_bytes(dumps(report)+b"\n")
    return report


def iter_records(path: Path) -> Iterator[dict[str, Any]]:
    with gzip.open(path,"rb") as stream:
        for line in stream:
            if line.strip(): yield loads(line)


def execution_graph(layer_counts: dict[str,dict[str,int]]) -> dict[str,Any]:
    layers=[]
    for i in range(93):
        layers.append({"layer_index":i,"chromosome_name":f"layer-{i:03d}","attnres_block_index":i//12,"attention_family":"DSA_MLA" if i in DSA else "KDA","feed_forward_path":"dense_situ_mlp" if i==0 else "routed_moe","expert_count":0 if i==0 else 896,"top_k":0 if i==0 else 16,"routing_rule":"not_applicable" if i==0 else "sigmoid(logits)+correction_bias selects top16; unbiased sigmoid scores mix","shared_expert_path":"not_applicable" if i==0 else "shared branch executes in parallel and is added to routed output","role_counts":layer_counts.get(str(i),{})})
    return {"schema":"neurocore.kimi.internal_execution_graph.v1","model_id":MODEL_ID,"revision":REVISION,"hidden_size":7168,"vocabulary_size":163840,"decoder_layer_count":93,"attnres":{"block_count":8,"block_size":12,"layer_ranges":[[0,11],[12,23],[24,35],[36,47],[48,59],[60,71],[72,83],[84,92]]},"attention_layout":{"KDA_layers":list(KDA),"DSA_MLA_layers":list(DSA)},"feed_forward_layout":{"layer_0":"dense SiTU-GLU MLP","layers_1_to_92":"896 routed experts with top-16 plus shared expert branch"},"global_execution_path":["token_embedding","decoder_layers_0_to_92","final_model_norm","lm_head"],"layers":layers,"scope":{"is_parameter_execution_map":True,"is_inference_result":False,"weight_payload_embedded":False,"canonical_dictionary_trained":False,"full_weight_reconstruction_proven":False}}


def run_merge(workers_dir: Path, output_dir: Path) -> dict[str, Any]:
    maps=[]; reports=[]
    for wid in range(WORKERS):
        m=list(workers_dir.rglob(f"worker-{wid:02d}.parameter-map.jsonl.gz")); r=list(workers_dir.rglob(f"worker-{wid:02d}.summary.json"))
        if len(m)!=1 or len(r)!=1: raise FileNotFoundError(f"worker {wid}: expected exactly one map and report")
        report=loads(r[0].read_bytes())
        if report.get("status")!="PASS_PARAMETER_ATLAS_WORKER" or report.get("worker_id")!=wid or report.get("worker_count")!=WORKERS or report.get("source_model")!=MODEL_ID or report.get("source_revision")!=REVISION or report.get("index_sha256")!=INDEX_SHA256: raise ValueError(f"worker {wid}: identity/status mismatch")
        if hashlib.sha256(m[0].read_bytes()).hexdigest()!=report.get("parameter_map_sha256") or m[0].stat().st_size!=report.get("parameter_map_bytes"): raise ValueError(f"worker {wid}: map hash/size mismatch")
        maps.append(m[0]); reports.append(report)
    all_shards=[s for r in reports for s in r["shards"]]
    expected={f"model-{i:05d}-of-000096.safetensors" for i in range(1,97)}
    if len(all_shards)!=SHARDS or set(all_shards)!=expected: raise ValueError("20 workers do not cover 96 unique shards")
    roles=collections.Counter(); stores=collections.Counter(); dtype_bytes=collections.Counter(); families=collections.Counter(); layer_counts=collections.defaultdict(collections.Counter); chroms=collections.Counter()
    count=payload=packed=scaled=logical=0; previous=None; pending=None
    output_dir.mkdir(parents=True,exist_ok=True); mp=output_dir/"neurocore-kimi-full-internal-parameter-map.jsonl.gz"
    with mp.open("wb") as raw:
        with gzip.GzipFile(fileobj=raw,mode="wb",compresslevel=1,mtime=0) as out:
            for rec in heapq.merge(*(iter_records(p) for p in maps),key=lambda x:x["tensor_key"]):
                key=rec["tensor_key"]
                if key==previous: raise ValueError(f"duplicate tensor key: {key}")
                if pending is not None:
                    if key!=pending["paired_tensor_key"] or rec["storage_kind"]!="mxfp4_e8m0_scale": raise ValueError(f"{pending['tensor_key']}: MXFP4 scale pair mismatch")
                    shp=pending["stored_shape"]
                    if rec["stored_shape"]!=shp[:-1]+[shp[-1]*2//32] or rec["layer_index"]!=pending["layer_index"] or rec["expert_index"]!=pending["expert_index"]: raise ValueError(f"{key}: scale shape/identity mismatch")
                    pending=None; scaled+=1
                elif rec["storage_kind"]=="mxfp4_packed": pending=rec; packed+=1
                elif rec["storage_kind"]=="mxfp4_e8m0_scale": raise ValueError(f"{key}: orphan scale tensor")
                out.write(dumps(rec)+b"\n"); count+=1; payload+=int(rec["payload_bytes"]); logical+=int(rec["logical_parameter_elements_estimate"])
                roles[rec["role"]]+=1; stores[rec["storage_kind"]]+=1; dtype_bytes[rec["stored_dtype"]]+=rec["payload_bytes"]; families[rec["operation_family"]]+=1; chroms[rec["chromosome_name"]]+=1
                if rec["layer_index"] is not None: layer_counts[str(rec["layer_index"])][rec["role"]]+=1
                previous=key
    if pending is not None: raise ValueError("last MXFP4 packed tensor has no scale pair")
    if count!=TENSORS or payload!=PAYLOAD: raise ValueError(f"global tensor/byte count mismatch: {count}/{payload}")
    if packed!=247296 or scaled!=247296: raise ValueError("global MXFP4 pair count mismatch")
    expected_roles={"attention":1557,"embedding":1,"mlp":3,"multimodal_projector":3,"normalization":188,"output_head":1,"residual_projection":94,"routed_expert":494592,"routed_latent":276,"router":184,"shared_expert":276,"vision":165}
    if dict(sorted(roles.items()))!=expected_roles: raise ValueError(f"role coverage mismatch: {dict(roles)}")
    if len(chroms)!=94: raise ValueError("expected 93 decoder chromosomes plus shared chromosome")
    for i in range(93):
        c=layer_counts[str(i)]
        if (i==0 and c["mlp"]!=3) or (i>0 and (c["routed_expert"]!=5376 or c["router"]!=2 or c["routed_latent"]!=3 or c["shared_expert"]!=3)): raise ValueError(f"layer {i}: internal parameter coverage mismatch")
    digest=hashlib.sha256(mp.read_bytes()).hexdigest(); root="NCGF1-ROOT:"+hashlib.sha256(f"{MODEL_ID}\0{REVISION}\0{INDEX_SHA256}".encode()).hexdigest()
    layer_json={k:dict(sorted(v.items())) for k,v in sorted(layer_counts.items(),key=lambda p:int(p[0]))}
    summary={"schema":"neurocore.kimi.full_internal_parameter_atlas.v1","status":"PASS_COMPLETE_OPERATION_AWARE_PARAMETER_MAP","model_id":MODEL_ID,"revision":REVISION,"index_sha256":INDEX_SHA256,"genome_root_id":root,"tensor_count":count,"unique_tensor_keys":count,"shard_count":len(all_shards),"chromosome_count":len(chroms),"decoder_layer_count":93,"moe_layer_count":92,"routed_expert_count_per_moe_layer":896,"routed_expert_tensor_count":roles["routed_expert"],"mxfp4_packed_tensor_count":packed,"mxfp4_scale_tensor_count":scaled,"indexed_payload_bytes":payload,"logical_parameter_elements_estimate":logical,"logical_parameter_count_trillions_estimate":logical/1e12,"role_counts":dict(sorted(roles.items())),"storage_counts":dict(sorted(stores.items())),"dtype_payload_bytes":dict(sorted(dtype_bytes.items())),"operation_family_counts":dict(sorted(families.items())),"chromosome_tensor_counts":dict(sorted(chroms.items())),"layer_role_counts":layer_json,"parameter_map_file":mp.name,"parameter_map_compressed_bytes":mp.stat().st_size,"parameter_map_sha256":digest,"source_payload_downloaded":False,"weight_values_decoded":False,"canonical_dictionary_trained":False,"full_model_weight_reconstruction_proven":False,"atom_id_semantics":"one deterministic identity per tensor, not a learned value atom or codebook assignment"}
    (output_dir/"neurocore-kimi-full-internal-parameter-map-summary.json").write_bytes(dumps(summary)+b"\n")
    (output_dir/"neurocore-kimi-internal-execution-graph.json").write_bytes(dumps(execution_graph(layer_json))+b"\n")
    return summary


def main() -> int:
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest="mode",required=True)
    w=sub.add_parser("worker"); w.add_argument("--input-dir",type=Path,required=True); w.add_argument("--output-dir",type=Path,required=True); w.add_argument("--worker-id",type=int,required=True)
    m=sub.add_parser("merge"); m.add_argument("--workers-dir",type=Path,required=True); m.add_argument("--output-dir",type=Path,required=True)
    a=p.parse_args(); result=run_worker(a.input_dir,a.output_dir,a.worker_id) if a.mode=="worker" else run_merge(a.workers_dir,a.output_dir)
    print(json.dumps(result,ensure_ascii=False,indent=2,sort_keys=True)); return 0

if __name__ == "__main__": raise SystemExit(main())
