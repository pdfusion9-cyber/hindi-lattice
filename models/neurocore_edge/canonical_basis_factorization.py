from __future__ import annotations
import hashlib, json, math, struct, zlib
from dataclasses import dataclass
from typing import Sequence

MAGIC=b'NCBAF1'+bytes(2); VERSION=1
class AtomFactorizationError(ValueError): pass
def _f16(x): return struct.unpack('<e',struct.pack('<e',float(x)))[0]
def _f16pack(xs): return b''.join(struct.pack('<e',float(x)) for x in xs)
def _f16unpack(b): return tuple(x[0] for x in struct.iter_unpack('<e',b))
def _sha(b): return hashlib.sha256(b).hexdigest()
def _n(shape):
    if not shape or any(type(x)!=int or x<1 for x in shape): raise AtomFactorizationError('invalid shape')
    z=1
    for x in shape: z*=x
    return z
def canonicalize_atoms(atoms):
    raw=[]
    for a in atoms:
        a=tuple(float(x) for x in a)
        if not a or any(not math.isfinite(x) for x in a): raise AtomFactorizationError('invalid atom')
        raw.append(_f16pack(a))
    if not raw or len({len(x) for x in raw})!=1: raise AtomFactorizationError('atom dimensions differ')
    uniq=sorted(set(raw)); bank=tuple(_f16unpack(x) for x in uniq); ids={x:i for i,x in enumerate(uniq)}
    return bank,tuple(ids[x] for x in raw)
def fit_atoms(samples, atom_count, iterations=8):
    rows=[tuple(map(float,x)) for x in samples]
    if not rows or any(len(x)!=len(rows[0]) or any(not math.isfinite(v) for v in x) for x in rows): raise AtomFactorizationError('bad samples')
    if not 1<=atom_count<=len(rows) or not 1<=iterations<=100: raise AtomFactorizationError('bad fit parameters')
    dist=lambda a,b:sum((x-y)**2 for x,y in zip(a,b))
    centers=[list(max(rows,key=lambda r:sum(x*x for x in r)))]
    while len(centers)<atom_count: centers.append(list(max(rows,key=lambda r:min(dist(r,c) for c in centers))))
    for _ in range(iterations):
        buckets=[[] for _ in centers]
        for r in rows: buckets[min(range(len(centers)),key=lambda i:dist(r,centers[i]))].append(r)
        for i,b in enumerate(buckets):
            if b: centers[i]=[sum(r[j] for r in b)/len(b) for j in range(len(rows[0]))]
    return canonicalize_atoms(centers)[0]
@dataclass(frozen=True)
class TensorCodes:
    shape:tuple[int,...]; terms:int; ids:tuple[int,...]; coeff:tuple[float,...]; scales:tuple[float,...]; residual:bytes
    def decode(self,bank,dim):
        n=_n(self.shape); tiles=(n+dim-1)//dim
        if len(self.ids)!=tiles*self.terms or len(self.coeff)!=len(self.ids): raise AtomFactorizationError('code length mismatch')
        if len(self.scales)!=tiles or len(self.residual)!=tiles*dim: raise AtomFactorizationError('residual length mismatch')
        out=[]; p=0
        for t in range(tiles):
            v=[0.]*dim
            for _ in range(self.terms):
                i=self.ids[p]; c=self.coeff[p]; p+=1
                if not 0<=i<len(bank): raise AtomFactorizationError('bad atom ID')
                for j,x in enumerate(bank[i]): v[j]+=c*x
            for j in range(dim):
                q=self.residual[t*dim+j]; q=q if q<128 else q-256
                v[j]+=q*self.scales[t]
            out.extend(v)
        return tuple(out[:n])
@dataclass(frozen=True)
class ModelAtomPack:
    dim:int; atoms:tuple[tuple[float,...],...]; tensors:dict[str,TensorCodes]
    def decode(self,name):
        if name not in self.tensors: raise AtomFactorizationError('missing tensor '+name)
        return self.tensors[name].decode(self.atoms,self.dim)
    def validate_shapes(self,expected,strict=True):
        if strict and set(expected)!=set(self.tensors): raise AtomFactorizationError('state dict key mismatch')
        for k in set(expected)&set(self.tensors):
            if tuple(expected[k])!=self.tensors[k].shape: raise AtomFactorizationError('shape mismatch '+k)
        return {k:self.decode(k) for k in sorted(self.tensors)}
    def encode_archive(self):
        width=1 if len(self.atoms)<=256 else 2 if len(self.atoms)<=65536 else 4
        payload=bytearray(_f16pack(x for a in self.atoms for x in a)); rec=[]
        for name in sorted(self.tensors):
            t=self.tensors[name]; payload.extend(b''.join(i.to_bytes(width,'little') for i in t.ids)); payload.extend(_f16pack(t.coeff)); payload.extend(_f16pack(t.scales)); payload.extend(t.residual)
            rec.append(dict(name=name,shape=t.shape,terms=t.terms,n=len(t.ids),ns=len(t.scales),nr=len(t.residual)))
        h=dict(format='NCBAF-model-atoms',version=VERSION,dim=self.dim,na=len(self.atoms),width=width,tensors=rec,sha=_sha(payload))
        hb=json.dumps(h,sort_keys=True,separators=(',',':')).encode(); return MAGIC+struct.pack('<I',len(hb))+hb+zlib.compress(payload,9)
    @classmethod
    def decode_archive(cls,b):
        if len(b)<12 or b[:8]!=MAGIC: raise AtomFactorizationError('bad archive magic')
        hl=struct.unpack_from('<I',b,8)[0]; h=json.loads(b[12:12+hl]); p=zlib.decompress(b[12+hl:])
        if h.get('format')!='NCBAF-model-atoms' or h.get('version')!=VERSION or _sha(p)!=h.get('sha'): raise AtomFactorizationError('archive digest/format failure')
        dim,na,w=int(h['dim']),int(h['na']),int(h['width']); nbytes=dim*na*2; bankflat=_f16unpack(p[:nbytes]); bank=tuple(tuple(bankflat[i*dim:(i+1)*dim]) for i in range(na)); pos=nbytes; ts={}
        if len(set(_f16pack(x) for x in bank))!=na: raise AtomFactorizationError('duplicate canonical atom in dictionary')
        for r in h['tensors']:
            n,ns,nr=int(r['n']),int(r['ns']),int(r['nr']); il=n*w; ids=tuple(int.from_bytes(p[pos+i:pos+i+w],'little') for i in range(0,il,w)); pos+=il; coeff=_f16unpack(p[pos:pos+n*2]); pos+=n*2; scales=_f16unpack(p[pos:pos+ns*2]); pos+=ns*2; residual=p[pos:pos+nr]; pos+=nr; ts[r['name']]=TensorCodes(tuple(r['shape']),int(r['terms']),ids,coeff,scales,residual)
        if pos!=len(p): raise AtomFactorizationError('trailing payload')
        obj=cls(dim,bank,ts)
        for name in ts: obj.decode(name)
        return obj

def fit_model_atoms(tensors, atom_dim, atom_count, max_samples=10000, iterations=8):
    """Fit one shared codebook from deterministic samples across every tensor.

    tensors maps names to (flattened_values, shape). Tiles from all layers and
    experts participate in one global fit; the returned bank is then reused
    for every tensor by encode_model().
    """
    if not isinstance(tensors, dict) or not tensors:
        raise AtomFactorizationError("empty model tensor inventory")
    if type(atom_dim) is not int or atom_dim < 1 or type(max_samples) is not int or max_samples < 1:
        raise AtomFactorizationError("invalid sampling configuration")
    ordered = []
    total_tiles = 0
    for name in sorted(tensors):
        values, shape = tensors[name]
        if len(values) != _n(shape):
            raise AtomFactorizationError("tensor value/shape mismatch: " + name)
        total_tiles += (len(values) + atom_dim - 1) // atom_dim
        ordered.append((name, values))
    stride = max(1, (total_tiles + max_samples - 1) // max_samples)
    samples = []
    global_tile = 0
    for name, values in ordered:
        for start in range(0, len(values), atom_dim):
            if global_tile % stride == 0 and len(samples) < max_samples:
                tile = [float(x) for x in values[start:start + atom_dim]]
                tile.extend([0.0] * (atom_dim - len(tile)))
                samples.append(tuple(tile))
            global_tile += 1
    if not samples:
        raise AtomFactorizationError("no model weight tiles sampled")
    return fit_atoms(samples, atom_count=atom_count, iterations=iterations)

def encode_model(tensors,atoms,terms=2):
    bank,_=canonicalize_atoms(atoms); dim=len(bank[0]); ts={}
    if not tensors: raise AtomFactorizationError('empty model')
    for name,(values,shape) in tensors.items():
        values=tuple(map(float,values)); n=_n(shape)
        if len(values)!=n or terms<1: raise AtomFactorizationError('tensor size/terms mismatch')
        tiles=(n+dim-1)//dim; ids=[]; coeff=[]; scales=[]; residual=bytearray()
        for t in range(tiles):
            v=list(values[t*dim:(t+1)*dim])+[0.] * max(0,dim-len(values[t*dim:(t+1)*dim])); r=v[:]
            for _ in range(terms):
                best=max(range(len(bank)),key=lambda i:abs(sum(x*y for x,y in zip(r,bank[i])))/(math.sqrt(sum(x*x for x in bank[i])) or 1))
                a=bank[best]; norm=sum(x*x for x in a); c=_f16(sum(x*y for x,y in zip(r,a))/(norm or 1)); ids.append(best); coeff.append(c)
                r=[x-c*y for x,y in zip(r,a)]
            scale=_f16(max(map(abs,r),default=0)/127) if max(map(abs,r),default=0)>0 else 0.; scales.append(scale)
            for x in r: residual.append(max(-127,min(127,round(x/scale)))&255 if scale else 0)
        ts[name]=TensorCodes(tuple(shape),terms,tuple(ids),tuple(coeff),tuple(scales),bytes(residual))
    return ModelAtomPack(dim,bank,ts)