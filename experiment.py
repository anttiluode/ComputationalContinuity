"""Computational Continuity. Endpoints are AFTER zero-based blocks."""
import argparse, json, time, statistics, zlib, re
from pathlib import Path
import numpy as np
import torch
import inspect
from transformers.masking_utils import create_causal_mask
MASK_ARGS=inspect.signature(create_causal_mask).parameters
import torch.nn.functional as F
from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM
import data as D

REV="70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
OPS=["opposite","capital","female","past","young","kind"]
def family_split(pairs, idx, rng, share):
    idx = np.asarray(idx)
    fams = sorted({pairs[i][2] for i in idx})
    if len(fams) < 2:
        p = rng.permutation(idx)
        k = max(int(round(share * len(idx))), 1)
        return np.sort(p[k:]), np.sort(p[:k])
    rng.shuffle(fams)
    held, cnt = [], 0
    for f in fams:
        if cnt >= share * len(idx) or len(held) >= len(fams) - 1:
            break
        held.append(f)
        cnt += sum(1 for i in idx if pairs[i][2] == f)
    return (np.array([i for i in idx if pairs[i][2] not in held]), np.array([i for i in idx if pairs[i][2] in held]))



def episodes(seed):
    rng=np.random.default_rng(seed)
    for op in OPS:
        pairs=D.R[op]
        idx=np.arange(len(pairs))
        train,test=family_split(pairs,idx,rng,.3)
        fit,_=family_split(pairs,train,rng,.25)
        demos=[[(pairs[j][0],pairs[j][1]) for j in rng.choice(
            [j for j in fit if j!=i],size=min(5,len(fit)-1),replace=False)] for i in idx]
        assert not {pairs[i][2] for i in fit}&{pairs[i][2] for i in test}
        yield op,pairs,fit,test,demos

def solve(x,y,r):
    # Reduced-rank ridge, minimized in the regularized design metric.
    a=x.T@x
    a.diagonal().add_(a.diagonal().mean()*.05+1e-7)
    L=torch.linalg.cholesky(a)
    c=torch.linalg.solve_triangular(L,x.T@y,upper=False)
    u,s,v=torch.linalg.svd(c,full_matrices=False)
    return torch.linalg.solve_triangular(L.T,u[:,:r]*s[:r],upper=True),v[:r]

def maps(x,y,dx,dy,r):
    u,v=solve(x,y-x,r)
    scale=(len(x)/len(dx))**.5
    j,k=solve(torch.cat([x,dx*scale]),torch.cat([y-x,(dy-dx)*scale]),r)
    # Same input distribution and extra rows, with broken response pairing.
    residual=(dy-dx).roll(1,dims=0)
    shuffled=solve(torch.cat([x,dx*scale]),torch.cat([y-x,residual*scale]),r)
    # Orthogonal output shuffle keeps the update norm exactly for every input.
    out={'ridge':(u,v),'response':(j,k),'shuffled':shuffled}
    for i in range(3):
        sign=2*torch.randint(2,(v.shape[1],),device=v.device)-1
        out['random'+str(i+1)]=(u,v[:,torch.randperm(v.shape[1])]*sign)
    # Orthogonal Procrustes and skew part of a low-rank map.
    p,_,q=torch.linalg.svd(x.T@y,full_matrices=False)
    out['rotation']=(p@q,)
    a,b=u[:,:r//2],v[:r//2]
    out['skew']=(torch.cat([a,b.T],1),torch.cat([b,-a.T],0)*.5)
    return out

def replace(x,w):
    if len(w)==1: return x@w[0]
    return x+(x@w[0])@w[1]

class Engine:
    def __init__(self,a):
        self.a=a
        self.device='cpu' if a.tiny or not torch.cuda.is_available() else 'cuda'
        if a.tiny:
            torch.set_num_threads(2)
            cfg=Qwen3Config(vocab_size=512,hidden_size=64,num_hidden_layers=24,
                num_attention_heads=4,num_key_value_heads=2,head_dim=16,intermediate_size=128)
            self.net=Qwen3ForCausalLM(cfg)
            self.enc=lambda s:[1+zlib.crc32(t.encode())%511 for t in re.findall(r'\S+',s)]
            self.word=lambda t:str(t)
        else:
            kw={} if a.model!='Qwen/Qwen3-1.7B' else dict(revision=REV)
            tok=AutoTokenizer.from_pretrained(a.model,**kw)
            self.enc=lambda s:tok.encode(s,add_special_tokens=False)
            self.word=lambda t:tok.decode([t])
            self.net=Qwen3ForCausalLM.from_pretrained(a.model,**kw,dtype=torch.float32 if self.device=='cpu' else torch.bfloat16,attn_implementation='sdpa')
        self.net.to(self.device).eval()
        self.m=self.net.model
        self.n=len(self.m.layers)
        assert 0<=a.source<a.dest<self.n and 2<=a.rank<=self.net.config.hidden_size
        self.weights={}
    def ids(self,texts):
        rows=[self.enc(t) for t in texts]
        ids=torch.zeros(len(rows),max(map(len,rows)),device=self.device,dtype=torch.long)
        for i,row in enumerate(rows): ids[i,:len(row)]=torch.tensor(row,device=self.device)
        return ids,torch.arange(len(rows),device=self.device),torch.tensor([len(r)-1 for r in rows],device=self.device)
    def layers(self,x,start,end):
        # Right padding cannot influence real tokens with causal SDPA.
        pos=torch.arange(x.shape[1],device=self.device)[None]
        rope=self.m.rotary_emb(x,pos)
        mask_args=dict(config=self.net.config,attention_mask=None,past_key_values=None,position_ids=pos)
        mask_args['inputs_embeds' if 'inputs_embeds' in MASK_ARGS else 'input_embeds']=x
        if 'cache_position' in MASK_ARGS: mask_args['cache_position']=pos[0]
        mask=create_causal_mask(**mask_args)
        for i in range(start,end+1):
            x=self.m.layers[i](x,position_embeddings=rope,position_ids=pos,attention_mask=mask)
        return x
    def begin(self,texts):
        ids,i,t=self.ids(texts)
        return self.layers(self.m.embed_tokens(ids),0,self.a.source),i,t
    def span(self,x,arm):
        if arm=='intact': return self.layers(x,self.a.source+1,self.a.dest)
        if arm=='bypass': return x
        return replace(x,self.weights[arm])
    def finish(self,y,i,t):
        z=self.layers(y,self.a.dest+1,self.n-1)
        return self.net.lm_head(self.m.norm(z)[i,t].unsqueeze(1))[:,0].float()
    def batches(self,seq):
        for j in range(0,len(seq),self.a.batch): yield seq[j:j+self.a.batch]
    def calibrate(self):
        X,Y,DX,DY=[],[],[],[]
        for texts in self.batches((D.PROTECT+D.WIDE_PROMPTS)[:12 if self.a.tiny else 80]):
            x,i,t=self.begin(texts)
            y=self.span(x,'intact')
            mask=torch.arange(x.shape[1],device=self.device)[None]<=t[:,None]
            X.append(x[mask].float())
            Y.append(y[mask].float())
            for _ in range(self.a.probes):
                # Independent local probes, only at the last real position.
                eps=.05*x[i,t].float().norm(dim=-1,keepdim=True).clamp_min(1e-6)
                d=F.normalize(torch.randn_like(x[i,t].float()))*eps
                plus,minus=x.clone(),x.clone()
                plus[i,t]+=d
                minus[i,t]-=d
                factor=x[i,t].float().norm(dim=-1,keepdim=True)/(2*eps)
                DX.append((plus[i,t].float()-minus[i,t].float())*factor)
                DY.append((self.span(plus,'intact')[i,t].float()-self.span(minus,'intact')[i,t].float())*factor)
        x,y,dx,dy=map(torch.cat,(X,Y,DX,DY))
        self.weights={k:tuple(t.to(self.net.dtype) for t in w)
                      for k,w in maps(x,y,dx,dy,self.a.rank).items()}
        self.arms=['intact','bypass',*self.weights]
        # Independent ordinary-text transport reference, no semantic examples.
        xc=x-x.mean(0)
        A=xc.T@xc
        A.diagonal().add_(.01*A.diagonal().mean()+1e-7)
        self.T=torch.linalg.solve(A,xc.T@(y-y.mean(0)))
        return dict(tokens=len(x),probes=len(dx))
    def neutral(self):
        rows={k:[] for k in self.arms}
        for batch in self.batches(D.HELDOUT+D.EVAL_PROMPTS):
            x,i,t=self.begin(batch)
            for k in self.arms:
                q=self.finish(self.span(x,k),i,t).log_softmax(1)
                if k=='intact': p=q
                rows[k].extend(torch.stack([(p.exp()*(p-q)).sum(1),(p.argmax(1)==q.argmax(1)).float()],1).tolist())
        return {k:dict(kl=float(np.mean(v,0)[0]),agreement=float(np.mean(v,0)[1])) for k,v in rows.items()}
    def benchmark(self):
        x,i,t=self.begin([D.HELDOUT[0]])
        def sync():
            if self.device=='cuda': torch.cuda.synchronize()
        out={}
        for arm in self.arms:
            ts=[]
            for _ in range(6):
                sync()
                start=time.perf_counter()
                self.finish(self.span(x,arm),i,t)
                sync()
                ts.append((time.perf_counter()-start)*1000)
            out[arm]=statistics.median(ts[1:])
        return out
    def operation(self,op,pairs,fit,test,demos):
        cue=D.CUES[op]
        bare=[D.zero(x,cue) for x,y,f in pairs]
        few=[D.few(x,cue,demos[j]) for j,(x,y,f) in enumerate(pairs)]
        target=torch.tensor([self.enc(' '+y)[0] for _,y,_ in pairs],device=self.device)
        def states(texts):
            rows=[]
            for batch in self.batches(texts):
                x,i,t=self.begin(batch)
                y=self.span(x,'intact')
                rows.append((x[i,t].float(),y[i,t].float(),self.finish(y,i,t).argmax(1)))
            return [torch.cat(a) for a in zip(*rows)]
        z,w,zero=states(bare)
        f,g,pred=states(few)
        good=[int(j) for j in fit if pred[j]==target[j]]
        use=good if len(good)>=4 else fit.tolist()
        delta=(f-z)[use].mean(0)
        native=(g-w)[use].mean(0)
        result=[]
        for js in self.batches(test.tolist()):
            x,i,t=self.begin([bare[j] for j in js])
            xp=x.clone()
            xp[i,t]+=delta
            gold=target[js]
            trials=[dict(word=pairs[j][0],answer=pairs[j][1],family=pairs[j][2],target=self.word(int(target[j])),
                         few=bool(pred[j]==target[j]),bare=bool(zero[j]==target[j]),arms={},transport={}) for j in js]
            for arm in self.arms:
                y=self.span(x,arm)
                yp=self.span(xp,arm)
                diff=yp[i,t].float()-y[i,t].float()
                base=self.finish(y,i,t).log_softmax(1)
                logit=self.finish(yp,i,t)
                if arm=='intact':
                    ref=diff
                    clean=y
                metrics=torch.stack([F.cosine_similarity(diff,ref),
                    (diff-ref).norm(dim=1)/ref.norm(dim=1).clamp_min(1e-7),
                    logit.log_softmax(1)[i,gold]-base[i,gold],
                    (logit.argmax(1)==gold).float(),(base.argmax(1)==gold).float(),logit.argmax(1).float()],1)
                for row,(cos,err,lift,hit,raw,token) in zip(trials,metrics.tolist()):
                    row['arms'][arm]=dict(cos=cos,error=err,lift=lift,hit=bool(hit),bare=bool(raw),guess=self.word(int(token)))
            for key,d in [('raw',delta),('carried',delta@self.T),('native',native),('oracle',(g-w)[js])]:
                y=clean.clone()
                y[i,t]+=d
                hit=self.finish(y,i,t).argmax(1)==gold
                for row,h in zip(trials,hit.tolist()): row['transport'][key]=h
            result.extend(trials)
        return dict(fit=len(use),trials=result)

def summarize(rows,arms):
    def avg(values): return float(np.mean(list(values)))
    s={}
    for arm in arms:
        s[arm]={k:avg(r['arms'][arm][k] for r in rows) for k in ('hit','bare','cos','error','lift')}
    wins=sum(r['arms']['response']['hit'] and not r['arms']['ridge']['hit'] for r in rows)
    losses=sum(r['arms']['ridge']['hit'] and not r['arms']['response']['hit'] for r in rows)
    return dict(arms=s,response_only=wins,ridge_only=losses,
        transport={k:avg(r['transport'][k] for r in rows) for k in rows[0]['transport']})

def check_logits(actual, expected, dtype):
    """Allow sparse rounding differences but reject systematic drift."""
    if actual.shape != expected.shape:
        raise ValueError(f'Native shape mismatch: {actual.shape} vs {expected.shape}')
    delta=(actual.float()-expected.float()).abs()
    if not torch.isfinite(delta).all():
        raise ValueError('Nonfinite logits during native check')
    peak=float(delta.max())
    rms=float(delta.square().mean().sqrt())
    bf=dtype==torch.bfloat16
    # One relative BF16 rounding interval, with a small floor near zero.
    bound=(expected.float().abs()*torch.finfo(dtype).eps+.001 if bf else 1e-4)
    if (delta>bound).any() or rms>(.005 if bf else 1e-5):
        raise ValueError(f'Native forward check failed ({dtype}): max={peak:.6g}, RMS={rms:.6g}')
    return peak,rms

@torch.inference_mode()
def run(a):
    torch.manual_seed(a.seed)
    out=Path(a.out)/time.strftime('%Y%m%d-%H%M%S')
    out.mkdir(parents=True,exist_ok=False)
    print(out.resolve(),flush=True)
    e=Engine(a)
    ids,i,t=e.ids(['The sky is clear'])
    x,_,_=e.begin(['The sky is clear'])
    # Project one position on both paths to avoid different GEMM shapes.
    expected=e.net(ids,use_cache=False,logits_to_keep=1).logits[:,-1].float()
    err,rms=check_logits(e.finish(e.span(x,'intact'),i,t),expected,e.net.dtype)
    print('Native check',e.net.dtype,'max',err,'RMS',rms,'· calibrating',flush=True)
    d=dict(config=vars(a),device=e.device,revision=REV if not a.tiny and a.model=='Qwen/Qwen3-1.7B' else None,
           native_error=err,native_rms=rms,dtype=str(e.net.dtype),calibration=e.calibrate(),neutral=e.neutral(),ms=e.benchmark(),ops={})
    for op,*rest in sorted(episodes(a.seed),key=lambda row:row[0]!='past'):
        if op not in a.ops: continue
        v=e.operation(op,*rest)
        v.update(summarize(v['trials'],e.arms))
        d['ops'][op]=v
        print(op,'n=',len(v['trials']),' '.join(f"{k}={v['arms'][k]['hit']:.2f}" for k in e.arms),flush=True)
        s=json.dumps(d,ensure_ascii=False,allow_nan=False)
        (out/'results.json').write_text(s,encoding='utf8')
        template=Path(__file__).with_name('viewer.html').read_text(encoding='utf8')
        (out/'report.html').write_text(template.replace('/*DATA*/',s.replace('<',r'\u003c')),encoding='utf8')
    print('Open',out.resolve()/'report.html')
    return d

def parse(argv=None):
    p=argparse.ArgumentParser()
    p.add_argument('--tiny',action='store_true',help='random plumbing test only')
    p.add_argument('--model',default='Qwen/Qwen3-1.7B')
    p.add_argument('--ops',nargs='+',choices=OPS,default=OPS)
    for k,v in dict(source=18,dest=21,seed=0,probes=4,rank=16,batch=8).items():
        p.add_argument('--'+k,type=int,default=v)
    p.add_argument('--out',default='runs')
    a=p.parse_args(argv)
    if a.probes<1 or a.batch<1 or a.rank%2: p.error('Positive batch/probes and even rank required')
    return a

if __name__=='__main__': run(parse())
