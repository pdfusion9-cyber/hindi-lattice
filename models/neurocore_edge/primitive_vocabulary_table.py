"""Primitive per-token/per-character calculations for NeuroCore."""
from __future__ import annotations
from collections import OrderedDict, defaultdict
from decimal import Decimal, InvalidOperation
import hashlib, json, re, unicodedata
from pathlib import Path
from typing import Mapping, Sequence
import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from neurocore_tokenizer import tokenizer_vocab_sha256
from primitive_arithmetic import (
    PrimitiveArithmeticTable,
    calculate_prompt_expressions,
    grapheme_like_clusters,
    normalize_decimal_digits,
    write_numeric_primitive_payload,
)

SCHEMA_VERSION=2
OPERATORS={"+":"addition","＋":"addition","-":"subtraction","−":"subtraction","×":"multiplication","*":"multiplication","÷":"division","/":"division","=":"equality","≠":"inequality","<":"less_than",">":"greater_than","≤":"less_or_equal","≥":"greater_or_equal","^":"power","√":"square_root","%":"percent","(": "open_parenthesis",")":"close_parenthesis","[":"open_bracket","]":"close_bracket","{":"open_brace","}":"close_brace","∑":"summation","∏":"product","∫":"integral","∂":"partial_derivative","∞":"infinity","π":"pi","∆":"delta","Δ":"delta","±":"plus_minus","∓":"minus_plus","°":"degree",",":"comma",".":"period_or_decimal_point"}
NUMBER_RE=re.compile(r"(?<![\w.])[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?![\w.])")

def _weight(embedding):
    w=getattr(embedding,"weight",embedding)
    if not isinstance(w,torch.Tensor) or w.ndim!=2: raise TypeError("embedding must be [vocab, hidden]")
    return w
def _tokens(tokenizer):
    vocab,size=tokenizer.get_vocab(),len(tokenizer)
    if not isinstance(vocab,Mapping) or len(vocab)!=size: raise ValueError("vocab size mismatch")
    out=[None]*size
    for token,raw in vocab.items():
        i=int(raw)
        if not 0<=i<size or out[i] is not None: raise ValueError("token IDs must be unique and contiguous")
        out[i]=str(token)
    if any(x is None for x in out): raise ValueError("unassigned token ID")
    return out
def _ids(v):
    if isinstance(v,Mapping): v=v.get("input_ids")
    if isinstance(v,torch.Tensor): v=v.detach().cpu().reshape(-1).tolist()
    elif v and isinstance(v[0],(list,tuple)):
        if len(v)!=1: raise ValueError("only one sequence supported")
        v=v[0]
    if v is None: raise ValueError("input_ids missing")
    return [int(x) for x in v]
def _script(name):
    for prefix,label in (("DEVANAGARI","Devanagari"),("BENGALI","Bengali"),("GURMUKHI","Gurmukhi"),("GUJARATI","Gujarati"),("ORIYA","Odia"),("TAMIL","Tamil"),("TELUGU","Telugu"),("KANNADA","Kannada"),("MALAYALAM","Malayalam"),("SINHALA","Sinhala"),("THAI","Thai"),("LAO","Lao"),("MYANMAR","Myanmar"),("ARABIC","Arabic"),("HEBREW","Hebrew"),("CYRILLIC","Cyrillic"),("LATIN","Latin"),("GREEK","Greek"),("HIRAGANA","Hiragana"),("KATAKANA","Katakana"),("HANGUL","Hangul"),("CJK","Han"),("IDEOGRAPH","Han")):
        if name.startswith(prefix): return label
    return "Common_or_Other"
def _char(ch):
    name=unicodedata.name(ch,"UNNAMED"); cat=unicodedata.category(ch)
    try: dec=unicodedata.decimal(ch)
    except (TypeError,ValueError): dec=None
    try: digit=unicodedata.digit(ch)
    except (TypeError,ValueError): digit=None
    try: num=str(Decimal(str(unicodedata.numeric(ch))))
    except (TypeError,ValueError,InvalidOperation): num=None
    kind=("operator" if ch in OPERATORS else "decimal_digit" if cat=="Nd" else "letter" if cat.startswith("L") else "combining_mark" if cat.startswith("M") else "punctuation" if cat.startswith("P") else "symbol" if cat.startswith("S") else "whitespace" if ch.isspace() else "control_or_format" if cat.startswith("C") else "other")
    return {"character":ch,"codepoint":"U+%04X"%ord(ch),"unicode_name":name,"general_category":cat,"script":_script(name),"kind":kind,"decimal_value":dec,"digit_value":digit,"numeric_value":num,"operator":OPERATORS.get(ch)}
def _numeric(token):
    s=normalize_decimal_digits(token.strip())
    if not s:return None
    if len(s)==1 and s not in "0123456789":
        try:return str(Decimal(str(unicodedata.numeric(s))))
        except (TypeError,ValueError,InvalidOperation):return None
    if not re.fullmatch(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)",s):return None
    try:v=Decimal(s)
    except InvalidOperation:return None
    return str(v) if v.is_finite() else None
def _token(i,t):
    chars=[_char(c) for c in t]; counts={}
    for c in chars:counts[c["general_category"]]=counts.get(c["general_category"],0)+1
    op=OPERATORS.get(t.strip()) if len(t.strip())==1 else None; num=_numeric(t)
    kind="operator" if op else "numeric_literal" if num is not None else "whitespace" if t and all(c.isspace() for c in t) else "letter_sequence" if t and all(unicodedata.category(c).startswith("L") for c in t) else "punctuation" if t and all(unicodedata.category(c).startswith("P") for c in t) else "symbol" if t and all(unicodedata.category(c).startswith("S") for c in t) else "mixed_or_subword"
    return {"token_id":i,"token":t,"utf8_hex":t.encode().hex(),"character_count":len(t),"codepoints":["U+%04X"%ord(c) for c in t],"grapheme_like_clusters":grapheme_like_clusters(t),"character_kinds":[x["kind"] for x in chars],"category_counts":counts,"kind":kind,"numeric_value":num,"operator":op,"embedding_row":i}
def _hash(w,chunk=1024):
    h=hashlib.sha256()
    for s in range(0,w.shape[0],chunk):h.update(w.detach()[s:s+chunk].contiguous().cpu().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()

class PrimitiveVocabularyTable:
    """Persistent primitive facts and safe cached calculations."""
    def __init__(self,directory,*,model_id,model_revision,tokenizer,composition_cache_entries=512,token_cache_entries=4096):
        self.root=Path(directory).resolve(); self.manifest=json.loads((self.root/"manifest.json").read_text())
        if self.manifest.get("schema_version")!=SCHEMA_VERSION:raise ValueError("schema mismatch")
        if self.manifest.get("model_id")!=model_id:raise ValueError("model ID mismatch")
        if self.manifest.get("model_revision")!=model_revision:raise ValueError("revision mismatch")
        self.vocab_sha=tokenizer_vocab_sha256(tokenizer)
        if self.manifest.get("tokenizer_vocab_sha256")!=self.vocab_sha:raise ValueError("tokenizer fingerprint mismatch")
        self.model_id,self.model_revision=model_id,model_revision
        self.vocab_size,self.hidden_size=int(self.manifest["vocab_size"]),int(self.manifest["hidden_size"])
        with (self.root/"token_primitives.jsonl").open(encoding="utf-8") as f:self.token_records=[json.loads(x) for x in f if x.strip()]
        if len(self.token_records)!=self.vocab_size:raise ValueError("token records mismatch")
        self.character_records={}
        with (self.root/"character_primitives.jsonl").open(encoding="utf-8") as f:
            for line in f:
                x=json.loads(line);self.character_records[x["character"]]=x
        self.embedding_stats=load_file(str(self.root/"embedding_statistics.safetensors"),device="cpu")
        if any(self.embedding_stats[k].numel()!=self.vocab_size for k in ("l2_norm","squared_l2_norm","mean","max_abs")):raise ValueError("embedding stats mismatch")
        self.arithmetic_table=PrimitiveArithmeticTable(self.root)
        self.composition_cache,self.tokenization_cache=OrderedDict(),OrderedDict()
        self.composition_limit,self.tokenization_limit=int(composition_cache_entries),int(token_cache_entries)
        if min(self.composition_limit,self.tokenization_limit)<1:raise ValueError("cache limit must be positive")
        self._embedding_id,self._embedding_version=None,None
        self.counters={"tokenization_hits":0,"tokenization_misses":0,"composition_hits":0,"composition_misses":0,"live_embedding_lookups":0,"primitive_lookup_hits":0}
    @classmethod
    def build(cls,embedding,tokenizer,directory,*,model_id,model_revision,chunk_size=1024,threads=4):
        w=_weight(embedding)
        if w.requires_grad:raise ValueError("precompute requires frozen base embedding")
        if not model_id or not re.fullmatch(r"[0-9a-f]{40}",str(model_revision)):raise ValueError("immutable model revision required")
        if chunk_size<1 or not 1<=threads<=32:raise ValueError("invalid chunk/thread count")
        tokens=_tokens(tokenizer);vocab,hidden=map(int,w.shape)
        if len(tokens)!=vocab:raise ValueError("tokenizer and embedding rows differ")
        root=Path(directory).resolve()
        if root.exists() and any(root.iterdir()):
            mp=root/"manifest.json"
            if mp.is_file():
                old=json.loads(mp.read_text())
                if old.get("schema_version")==SCHEMA_VERSION and (root/"numeric_primitives.json").is_file() and old.get("model_id")==model_id and old.get("model_revision")==model_revision and old.get("tokenizer_vocab_sha256")==tokenizer_vocab_sha256(tokenizer) and old.get("embedding_sha256")==_hash(w,chunk_size):return {"status":"ALREADY_PRECOMPUTED_MATCHING_IDENTITY",**old}
            raise FileExistsError("non-empty output directory with different identity")
        root.mkdir(parents=True,exist_ok=True);torch.set_num_threads(threads)
        numeric_payload=write_numeric_primitive_payload(root)
        char_tokens=defaultdict(list);unique=set()
        with (root/"token_primitives.jsonl").open("w",encoding="utf-8") as f:
            for i,t in enumerate(tokens):
                f.write(json.dumps(_token(i,t),ensure_ascii=False,separators=(",",":"))+"\n")
                for c in set(t):unique.add(c);char_tokens[c].append(i)
        token_lookup={t:i for i,t in enumerate(tokens)}
        with (root/"character_primitives.jsonl").open("w",encoding="utf-8") as f:
            for c in sorted(unique,key=ord):
                x=_char(c);x["token_ids_containing_character"]=char_tokens[c];x["exact_standalone_token_id"]=token_lookup.get(c)
                f.write(json.dumps(x,ensure_ascii=False,separators=(",",":"))+"\n")
        norms=torch.empty(vocab);sq=torch.empty_like(norms);means=torch.empty_like(norms);maxabs=torch.empty_like(norms);digest=hashlib.sha256()
        for s in range(0,vocab,chunk_size):
            rows=w.detach()[s:s+chunk_size].contiguous();digest.update(rows.cpu().view(torch.uint8).numpy().tobytes());v=rows.float();n=len(rows)
            norms[s:s+n]=torch.linalg.vector_norm(v,dim=1).cpu();sq[s:s+n]=(v*v).sum(1).cpu();means[s:s+n]=v.mean(1).cpu();maxabs[s:s+n]=v.abs().amax(1).cpu()
        save_file({"l2_norm":norms,"squared_l2_norm":sq,"mean":means,"max_abs":maxabs},str(root/"embedding_statistics.safetensors"))
        manifest={"schema_version":SCHEMA_VERSION,"status":"FULL_PRIMITIVE_VOCABULARY_PRECOMPUTED","model_id":model_id,"model_revision":model_revision,"tokenizer_vocab_sha256":tokenizer_vocab_sha256(tokenizer),"embedding_sha256":digest.hexdigest(),"vocab_size":vocab,"hidden_size":hidden,"token_primitive_count":vocab,"distinct_character_count":len(unique),"precomputed_properties":["token ID/text/UTF-8","Unicode codepoints/name/category/script/kind","approximate grapheme-like akshara clusters","digit/numeric values","operator and punctuation role","unambiguous numeric literal","10 unary digit fact groups","100 exact digit-pair arithmetic cells","embedding row L2/squared norm/mean/max_abs"],"numeric_primitive_pair_count":numeric_payload["pair_count"],"grapheme_segmentation":"combining marks and common Indic viramas/joiners; approximate, not full UAX #29","native_embedding_table_is_source_of_truth":True,"context_dependent_hidden_states_precomputed":False,"all_combinations_precomputed":False,"reuse_policy":"token IDs reusable; exact sequence composition lazy and memoized","training_policy":{"unicode and token IDs reusable":True,"trainable embeddings recompute with autograd":True,"frozen stats tied to exact embedding SHA256":True}}
        (root/"manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+"\n")
        return {"status":manifest["status"],**manifest}
    @classmethod
    def build_from_safetensors(
        cls,
        safetensors_path,
        embedding_key,
        tokenizer,
        directory,
        *,
        model_id,
        model_revision,
        expected_vocab_size=None,
        expected_hidden_size=None,
        expected_dtype="BF16",
        chunk_size=256,
        threads=2,
    ):
        """Precompute all token facts and frozen embedding statistics by streaming tensor rows."""
        from safetensors import safe_open

        source = Path(safetensors_path).resolve()
        if not source.is_file():
            raise FileNotFoundError(source)
        if not model_id or not re.fullmatch(r"[0-9a-f]{40}", str(model_revision)):
            raise ValueError("immutable model revision required")
        if chunk_size < 1 or not 1 <= threads <= 32:
            raise ValueError("invalid chunk/thread count")
        if not embedding_key:
            raise ValueError("embedding tensor key is required")

        tokens = _tokens(tokenizer)
        root = Path(directory).resolve()
        if root.exists() and any(root.iterdir()):
            raise FileExistsError("primitive vocabulary output directory must be empty")
        root.mkdir(parents=True, exist_ok=True)
        torch.set_num_threads(threads)

        with safe_open(str(source), framework="pt", device="cpu") as handle:
            if embedding_key not in handle.keys():
                raise KeyError(
                    f"embedding key {embedding_key!r} not found in {source.name}; "
                    f"available keys={list(handle.keys())[:24]}"
                )
            tensor_slice = handle.get_slice(embedding_key)
            shape = tuple(int(x) for x in tensor_slice.get_shape())
            source_dtype = str(tensor_slice.get_dtype())
            if len(shape) != 2:
                raise ValueError(f"embedding tensor must be rank 2, observed shape={shape}")
            vocab, hidden = shape
            if expected_vocab_size is not None and vocab != int(expected_vocab_size):
                raise ValueError(f"embedding vocabulary mismatch: {vocab} != {expected_vocab_size}")
            if expected_hidden_size is not None and hidden != int(expected_hidden_size):
                raise ValueError(f"embedding hidden size mismatch: {hidden} != {expected_hidden_size}")
            if len(tokens) != vocab:
                raise ValueError(f"tokenizer and embedding rows differ: {len(tokens)} != {vocab}")
            if expected_dtype is not None and source_dtype != str(expected_dtype):
                raise ValueError(f"embedding dtype mismatch: {source_dtype} != {expected_dtype}")

            numeric_payload = write_numeric_primitive_payload(root)
            char_tokens = defaultdict(list)
            unique = set()
            with (root / "token_primitives.jsonl").open("w", encoding="utf-8") as stream:
                for token_id, token in enumerate(tokens):
                    stream.write(json.dumps(
                        _token(token_id, token),
                        ensure_ascii=False,
                        separators=(",", ":"),
                    ) + "\n")
                    for character in set(token):
                        unique.add(character)
                        char_tokens[character].append(token_id)

            token_lookup = {token: token_id for token_id, token in enumerate(tokens)}
            with (root / "character_primitives.jsonl").open("w", encoding="utf-8") as stream:
                for character in sorted(unique, key=ord):
                    record = _char(character)
                    record["token_ids_containing_character"] = char_tokens[character]
                    record["exact_standalone_token_id"] = token_lookup.get(character)
                    stream.write(json.dumps(
                        record,
                        ensure_ascii=False,
                        separators=(",", ":"),
                    ) + "\n")

            norms = torch.empty(vocab, dtype=torch.float32)
            squared_norms = torch.empty_like(norms)
            means = torch.empty_like(norms)
            max_abs = torch.empty_like(norms)
            digest = hashlib.sha256()
            for start in range(0, vocab, chunk_size):
                rows = tensor_slice[start:min(start + chunk_size, vocab)].contiguous().cpu()
                if rows.ndim != 2 or rows.shape[1] != hidden:
                    raise RuntimeError("Safetensors returned an unexpected embedding slice shape")
                digest.update(rows.view(torch.uint8).numpy().tobytes())
                values = rows.float()
                if not bool(torch.isfinite(values).all()):
                    raise FloatingPointError(f"non-finite embedding values in rows {start}:{start + len(rows)}")
                count = len(rows)
                norms[start:start + count] = torch.linalg.vector_norm(values, dim=1)
                squared_norms[start:start + count] = (values * values).sum(1)
                means[start:start + count] = values.mean(1)
                max_abs[start:start + count] = values.abs().amax(1)

        save_file(
            {
                "l2_norm": norms.contiguous(),
                "squared_l2_norm": squared_norms.contiguous(),
                "mean": means.contiguous(),
                "max_abs": max_abs.contiguous(),
            },
            str(root / "embedding_statistics.safetensors"),
        )
        manifest = {
            "schema_version": SCHEMA_VERSION,
            "status": "FULL_PINNED_DHIR_PRIMITIVE_VOCABULARY_PRECOMPUTED",
            "model_id": model_id,
            "model_revision": model_revision,
            "tokenizer_vocab_sha256": tokenizer_vocab_sha256(tokenizer),
            "embedding_sha256": digest.hexdigest(),
            "vocab_size": vocab,
            "hidden_size": hidden,
            "token_primitive_count": vocab,
            "distinct_character_count": len(unique),
            "source_safetensors_file": source.name,
            "embedding_tensor_key": embedding_key,
            "embedding_tensor_dtype": source_dtype,
            "embedding_rows_streamed": vocab,
            "embedding_chunk_rows": int(chunk_size),
            "embedding_statistics_dtype": "float32",
            "embedding_statistics": ["l2_norm", "squared_l2_norm", "mean", "max_abs"],
            "precomputed_properties": [
                "exact Dhīr token ID/text/UTF-8",
                "Unicode codepoints/name/category/script/kind",
                "approximate grapheme-like akshara clusters",
                "digit/numeric values",
                "operator and punctuation role",
                "unambiguous numeric literal",
                "10 unary digit fact groups",
                "100 exact digit-pair arithmetic cells",
                "frozen source embedding row L2/squared norm/mean/max_abs",
            ],
            "numeric_primitive_pair_count": numeric_payload["pair_count"],
            "grapheme_segmentation": (
                "combining marks and common Indic viramas/joiners; approximate, not full UAX #29"
            ),
            "native_embedding_table_is_source_of_truth": True,
            "context_dependent_hidden_states_precomputed": False,
            "all_combinations_precomputed": False,
            "reuse_policy": "token IDs reusable; exact sequence composition lazy and memoized",
            "training_policy": {
                "unicode and token IDs reusable": True,
                "trainable embeddings recompute with autograd": True,
                "frozen stats tied to exact embedding SHA256": True,
            },
            "model_weights_modified": False,
            "training_performed": False,
            "optimizer_steps": 0,
        }
        (root / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        return {"status": manifest["status"], **manifest}
    def validate_embedding(self,embedding):
        w=_weight(embedding)
        if tuple(w.shape)!=(self.vocab_size,self.hidden_size):raise ValueError("embedding shape mismatch")
        if self._embedding_id!=id(w):
            if _hash(w)!=self.manifest["embedding_sha256"]:raise ValueError("embedding hash mismatch")
            self._embedding_id=id(w);self._embedding_version=int(getattr(w,"_version",0))
        elif int(getattr(w,"_version",0))!=self._embedding_version and not w.requires_grad:raise RuntimeError("frozen embedding changed; rebuild table")
        return w
    def encode_text(self,text,tokenizer,**kwargs):
        key=hashlib.sha256(json.dumps({"vocab":self.vocab_sha,"text":text,"kwargs":kwargs},ensure_ascii=False,sort_keys=True,default=str).encode()).hexdigest()
        if key in self.tokenization_cache:self.counters["tokenization_hits"]+=1;self.tokenization_cache.move_to_end(key);return list(self.tokenization_cache[key])
        ids=_ids(tokenizer(text,**kwargs))
        if any(x<0 or x>=self.vocab_size for x in ids):raise ValueError("token ID out of range")
        self.tokenization_cache[key]=list(ids);self.counters["tokenization_misses"]+=1
        while len(self.tokenization_cache)>self.tokenization_limit:self.tokenization_cache.popitem(last=False)
        return ids
    def encode_batch_cached(self,texts,tokenizer,**kwargs):return [self.encode_text(t,tokenizer,**kwargs) for t in texts]
    def lookup_token_ids(self,ids):
        out=[]
        for i in _ids(ids):
            if not 0<=i<self.vocab_size:raise ValueError("token ID out of table")
            out.append(self.token_records[i])
        self.counters["primitive_lookup_hits"]+=len(out);return out
    def analyze_text(self,text,tokenizer,*,max_token_records=64):
        ids=self.encode_text(text,tokenizer,add_special_tokens=False);normalized=normalize_decimal_digits(text)
        numbers=[{"text":m.group(0),"decimal_value":str(Decimal(m.group(0))),"start":m.start(),"end":m.end()} for m in NUMBER_RE.finditer(normalized)]
        ops=[{"symbol":c,"operation":OPERATORS[c],"position":i} for i,c in enumerate(text) if c in OPERATORS]
        chars=[];seen=set()
        for c in text:
            if c not in seen:seen.add(c);chars.append(self.character_records.get(c,_char(c)))
        rows=self.lookup_token_ids(ids[:max_token_records])
        arithmetic_operations=calculate_prompt_expressions(text,self.arithmetic_table)
        return {"token_ids":ids,"token_count":len(ids),"distinct_character_count":len(seen),"grapheme_like_clusters":grapheme_like_clusters(text),"characters":chars,"numeric_literals":numbers,"operators":ops,"primitive_arithmetic_operations":arithmetic_operations,"token_primitives":[{k:x[k] for k in ("token_id","token","kind","numeric_value","operator","codepoints","grapheme_like_clusters")} for x in rows]}
    def embedding_vector(self,token_id,embedding):
        w=self.validate_embedding(embedding)
        if not 0<=int(token_id)<self.vocab_size:raise ValueError("token ID out of range")
        self.counters["live_embedding_lookups"]+=1;return F.embedding(torch.tensor(int(token_id),device=w.device),w)
    def embedding_scalar_statistics(self,ids,embedding):
        w=self.validate_embedding(embedding);ids=[int(i) for i in ids]
        if any(i<0 or i>=self.vocab_size for i in ids):raise ValueError("token ID out of range")
        if w.requires_grad:
            rows=F.embedding(torch.tensor(ids,device=w.device),w).float()
            return {"l2_norm":torch.linalg.vector_norm(rows,dim=-1),"squared_l2_norm":(rows*rows).sum(-1),"mean":rows.mean(-1),"max_abs":rows.abs().amax(-1),"source":"live_trainable_weights_with_autograd"}
        ix=torch.tensor(ids)
        return {k:self.embedding_stats[k].index_select(0,ix) for k in ("l2_norm","squared_l2_norm","mean","max_abs")}|{"source":"precomputed_frozen_embedding_statistics"}
    def compose_embedding(self,ids,embedding,*,mode="mean"):
        if mode not in {"mean","sum"}:raise ValueError("mode must be mean or sum")
        ids=[int(i) for i in ids]
        if not ids or any(i<0 or i>=self.vocab_size for i in ids):raise ValueError("invalid token sequence")
        w=self.validate_embedding(embedding)
        if w.requires_grad:
            rows=F.embedding(torch.tensor(ids,device=w.device),w);return rows.mean(0) if mode=="mean" else rows.sum(0)
        key=tuple(ids)+((-1,) if mode=="mean" else (-2,))
        if key in self.composition_cache:self.counters["composition_hits"]+=1;self.composition_cache.move_to_end(key);return self.composition_cache[key].to(device=w.device,dtype=w.dtype)
        rows=F.embedding(torch.tensor(ids,device=w.device),w);value=rows.mean(0) if mode=="mean" else rows.sum(0)
        self.composition_cache[key]=value.detach().cpu().contiguous();self.counters["composition_misses"]+=1
        while len(self.composition_cache)>512:self.composition_cache.popitem(last=False)
        return value
    def stats(self):
        return {**self.counters,"vocab_size":self.vocab_size,"distinct_character_count":self.manifest["distinct_character_count"],"precomputed_token_count":self.manifest["token_primitive_count"],"composition_cache_entries":len(self.composition_cache),"tokenization_cache_entries":len(self.tokenization_cache),"weights_modified":False}
