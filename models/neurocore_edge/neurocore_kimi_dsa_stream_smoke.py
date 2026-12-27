#!/usr/bin/env python3
"""Compare full-prefix vs 2+2 incremental Kimi DSA attention on real weights."""
from __future__ import annotations
import argparse, hashlib, json, os
from pathlib import Path
from typing import Any
from neurocore_kimi_dsa_cpu import HIDDEN_SIZE, KimiDSAAttentionRuntime, KimiDSAState, NON_KDA_LAYER_INDICES
from neurocore_kimi_dsa_real_layer_smoke import fetch_verified_header, synthetic_hidden, REQUIRED_SUFFIXES, MODEL_ID, REVISION, suffix_is_input_norm
from kimi_full_model_map_codec import decode_full_model_map
from neurocore_kimi_local_weight_runtime import LocalSparseTensorPayloadRuntime
from neurocore_kimi_sparse_range_ingest import SparseTensorRangeIngestor

def main():
 p=argparse.ArgumentParser()
 p.add_argument("--map",required=True,type=Path);p.add_argument("--cache",type=Path,default=Path("dsa-stream-cache"))
 p.add_argument("--layer",type=int,default=3);p.add_argument("--sequence-length",type=int,default=4)
 p.add_argument("--chunk-size",type=int,default=2);p.add_argument("--max-payload-bytes",type=int,default=800_000_000)
 p.add_argument("--token",default=os.environ.get("HF_TOKEN"));p.add_argument("--output",type=Path,default=Path("stream-report.json"))
 a=p.parse_args()
 if a.layer not in NON_KDA_LAYER_INDICES:raise ValueError("layer must be a pinned non-KDA layer")
 if not 2<=a.sequence_length<=8 or not 1<=a.chunk_size<a.sequence_length:raise ValueError("sequence length 2..8 and chunk size smaller than sequence required")
 cat=decode_full_model_map(a.map)
 if cat.get("model_id")!=MODEL_ID or cat.get("revision")!=REVISION:raise RuntimeError("wrong pinned model map")
 prefix=f"language_model.model.layers.{a.layer}."
 names=[prefix+s for s in REQUIRED_SUFFIXES];records=cat["tensors"];total=0;shards=set()
 for n in names:
  r=records.get(n)
  if not isinstance(r,dict) or r.get("dtype")!="BF16" or r.get("storage_kind")!="native" or r.get("layer")!=a.layer:raise RuntimeError(f"bad mapped tensor {n}")
  role="normalization" if suffix_is_input_norm(n,prefix) else "attention"
  if r.get("role")!=role:raise RuntimeError(f"wrong role for {n}")
  total+=int(r["payload_bytes"]);shards.add(r["shard"])
 if total>a.max_payload_bytes:raise RuntimeError("payload byte budget exceeded")
 root=a.cache.resolve();root.mkdir(parents=True,exist_ok=True);ing=SparseTensorRangeIngestor(cat,root,token=a.token)
 manifest={n:ing.fetch_tensor(n) for n in names}
 headers={s:fetch_verified_header(cat,s,root,a.token) for s in sorted(shards)}
 rt=LocalSparseTensorPayloadRuntime(cat,manifest,root,headers,max_output_elements=1_000_000)
 att=KimiDSAAttentionRuntime.from_tensor_catalog(rt,cat,layer_index=a.layer,index_topk=2048)
 hidden=synthetic_hidden(a.sequence_length)
 full=att.forward(hidden,include_output=True)
 state=KimiDSAState.empty(a.layer);chunk_outputs=[];chunk_selected=[]
 for start in range(0,a.sequence_length,a.chunk_size):
  end=min(start+a.chunk_size,a.sequence_length)
  part=att.forward_chunk(hidden[start:end],state,positions=list(range(start,end)))
  state=part["state"];chunk_outputs.extend(part["output"]);chunk_selected.extend(part["selected_key_indices"])
 full_out=full["output"]
 if len(full_out)!=len(chunk_outputs):raise RuntimeError("full and streaming output token counts differ")
 max_abs=max((abs(x-y) for row_a,row_b in zip(full_out,chunk_outputs) for x,y in zip(row_a,row_b)),default=0.0)
 if any(len(x)!=len(y) for x,y in zip(full_out,chunk_outputs)):raise RuntimeError("output row width mismatch")
 if full["selected_key_indices"]!=chunk_selected:raise RuntimeError("selected DSA key indices differ full vs stream")
 if max_abs>1e-6:raise RuntimeError(f"full vs stream max abs error {max_abs} > 1e-6")
 flat=[x for row in chunk_outputs for x in row];digest=hashlib.sha256(json.dumps(flat,separators=(",",":"),allow_nan=False).encode()).hexdigest()
 stats=rt.stats()
 if stats.get("verified_payload_tensors")!=len(names) or stats.get("network_calls_by_runtime")!=0 or stats.get("decoded_weights_written_to_disk")!=0:raise RuntimeError("runtime safety/verification counters failed")
 report={"status":"PASS_REAL_KIMI_DSA_FULL_VS_INCREMENTAL_STREAM","model_id":MODEL_ID,"revision":REVISION,"layer":a.layer,"sequence_length":a.sequence_length,"chunk_size":a.chunk_size,"chunking":"incremental key/value/index-key cache","verified_tensor_count":stats["verified_payload_tensors"],"payload_bytes":total,"source_shards":sorted(shards),"runtime_stats":stats,"full_selected_key_indices":full["selected_key_indices"],"stream_selected_key_indices":chunk_selected,"max_abs_output_error":max_abs,"tolerance":1e-6,"output_sha256":digest,"cache_tokens":state.token_count,"synthetic_hidden_input":True,"tokenizer_or_real_prompt_embeddings":False,"full_transformer_generation":False,"full_shard_downloaded":False,"runtime_network_calls":0,"decoded_weights_written_to_disk":0}
 a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n");print(json.dumps(report,indent=2,allow_nan=False))
if __name__=="__main__":raise SystemExit(main())
