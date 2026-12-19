"""Follow a shared instruction pulse and exchange its induced change between items.

The donor contributes only its pulsed-minus-clean residual at the final prompt
position. All other recipient activations remain its own. No bridges are fitted.
"""
import argparse
import json
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import data as D
from experiment import Engine, OPS, REV, check_logits, episodes

ARMS = ("bare", "own", "donor", "matched", "other", "random")


def donor_pairs(targets, seed):
    """Fixed, approximately balanced assignment, independent of model outputs."""
    rng = np.random.default_rng(seed)
    targets = list(targets)
    if len(set(targets)) < 2:
        raise ValueError("Need at least two different answer-token IDs")
    use = [0] * len(targets)
    other_use = use.copy()
    donors, others = [], []
    for i, t in enumerate(targets):
        def choose(exclude, counts, omit=()):
            choices = [j for j, v in enumerate(targets) if v not in exclude and j not in omit]
            if not choices: return None
            low = min(counts[j] for j in choices)
            j = int(rng.choice([j for j in choices if counts[j] == low]))
            counts[j] += 1
            return j
        d = choose({t}, use)
        donors.append(d)
        other = choose({t, targets[d]}, other_use)
        # Two-class category tasks need an alternate item from the receiver's
        # class. Keep it distinct from the receiver when possible.
        if other is None:
            other = choose({targets[d]}, other_use, omit=(i,))
        others.append(i if other is None else other)
    return donors, others


def add_last(x, i, t, d):
    y = x.clone()
    y[i, t] = (x[i, t].float() + d.float()).to(x.dtype)
    return y


def match_norm(d, reference):
    norm = d.norm(dim=-1, keepdim=True)
    return torch.where(norm > 1e-12,
                       d / norm.clamp_min(1e-12) * reference.norm(dim=-1, keepdim=True),
                       torch.zeros_like(d))


def residual_change(clean, pulsed, i, t):
    return pulsed[i, t].float() - clean[i, t].float()


class Lab(Engine):
    def projection(self, z, i, t):
        return self.net.lm_head(self.m.norm(z)[i, t].unsqueeze(1))[:, 0].float()

    def tail(self, z, i, t, block, phase="out"):
        if phase == "attn":
            layer = self.m.layers[block]
            z = z + layer.mlp(layer.post_attention_layernorm(z))
        return self.projection(self.layers(z, block + 1, self.n - 1), i, t)

    def trace(self, x, i, t, keep=True):
        """Use the native layer and capture the residual immediately after attention."""
        states = {f"B{self.a.source}": x} if keep else {}
        for b in range(self.a.source + 1, self.a.dest + 1):
            if keep:
                key = f"B{b}.attn"
                def capture(_m, args):
                    states[key] = args[0]
                handle = self.m.layers[b].post_attention_layernorm.register_forward_pre_hook(capture)
            try:
                x = self.layers(x, b, b)
            finally:
                if keep:
                    handle.remove()
            if keep:
                states[f"B{b}"] = x
        return states, self.tail(x, i, t, self.a.dest)

    @contextmanager
    def cut(self, blocks, kind, scope, i, t):
        """Zero sublayer outputs. Native kernels still run: causal tests, not timings."""
        handles = []
        def zero(v):
            if scope == "all":
                return torch.zeros_like(v)
            z = v.clone()
            z[i, t] = 0
            return z

        def attn_hook(_m, _in, out):
            return (zero(out[0]), *out[1:]) if isinstance(out, tuple) else zero(out)
        def mlp_hook(_m, _in, out):
            return zero(out)
        try:
            for b in blocks:
                layer = self.m.layers[b]
                if kind in ("attn", "both"):
                    handles.append(layer.self_attn.register_forward_hook(attn_hook))
                if kind in ("mlp", "both"):
                    handles.append(layer.mlp.register_forward_hook(mlp_hook))
            yield
        finally:
            for h in handles:
                h.remove()

    def cut_state(self, x, i, t, blocks, kind, scope):
        with self.cut(blocks, kind, scope, i, t):
            return self.layers(x, self.a.source + 1, self.a.dest)

    def validate(self):
        # Same shape and dtype as the actual batched, unpadded last-token path.
        ids, i, t = self.ids(["The sky is clear"])
        x, _, _ = self.begin(["The sky is clear"])
        expected = self.net(ids, use_cache=False, logits_to_keep=1).logits[:, -1]
        states, native = self.trace(x, i, t)
        peak, rms = check_logits(native, expected, self.net.dtype)
        for key, z in states.items():
            b, phase = split_key(key)
            check_logits(self.tail(z, i, t, b, phase), native, self.net.dtype)
        cut = self.cut_state(x, i, t, range(self.a.source + 1, self.a.dest + 1), "both", "all")
        if not torch.equal(x, cut):
            raise RuntimeError("Zeroing both sublayers failed to reproduce identity bypass")
        return {"native_max": peak, "native_rms": rms}

    def fit_pulse(self, op, pairs, fit, demos):
        # Same few-minus-bare and solved-fit selection as experiment.py.
        zs, fs, preds = [], [], []
        for js in self.batches(fit.tolist()):
            bare = [D.zero(pairs[j][0], D.CUES[op]) for j in js]
            few = [D.few(pairs[j][0], D.CUES[op], demos[j]) for j in js]
            x, xi, xt = self.begin(bare)
            z, i, t = self.begin(few)
            zs.append(x[xi, xt].float())
            fs.append(z[i, t].float())
            preds.extend(self.tail(z, i, t, self.a.source).argmax(1).tolist())
        target = [self.enc(" " + pairs[j][1])[0] for j in fit]
        good = [j for j,(a,b) in enumerate(zip(preds,target)) if a == b]
        use = good if len(good) >= 4 else list(range(len(fit)))
        delta = (torch.cat(fs) - torch.cat(zs))[use].mean(0)
        return delta, {"fit_total": len(fit), "few_correct": len(good), "used": len(use),
                       "fit_families": sorted({pairs[j][2] for j in fit}),
                       "pulse_norm": float(delta.norm())}

    def score(self, logits, receiver, donor):
        p = logits.log_softmax(-1)
        ix = torch.arange(len(logits), device=self.device)
        r, d = p[ix, receiver], p[ix, donor]
        rr = (logits > logits[ix, receiver, None]).sum(1) + 1
        dr = (logits > logits[ix, donor, None]).sum(1) + 1
        top = logits.argmax(1)
        rows = []
        for a,b,c,e,g in zip(r.tolist(),d.tolist(),rr.tolist(),dr.tolist(),top.tolist()):
            rows.append(dict(rec_lp=a,don_lp=b,rec_rank=c,don_rank=e,margin=b-a,top=self.word(g),top_id=g))
        return rows

    def operation_transplant(self, op, pairs, fit, test, demos):
        delta, meta = self.fit_pulse(op, pairs, fit, demos)
        items = [pairs[j] for j in test]
        target = [self.enc(" " + y)[0] for _,y,_ in items]
        donors, others = donor_pairs(target, self.a.seed + 157)
        rows = [dict(word=x, answer=y, family=f, target=self.word(target[j]),
                     target_id=target[j], donor=donors[j], other=others[j],
                     other_is_receiver_class=target[j]==target[others[j]], other_is_self=j==others[j],
                     stages={}, cuts={}) for j,(x,y,f) in enumerate(items)]
        # Cache only each clean checkpoint, final-position differences and final logits.
        # Small bare frames; CPU cache prevents a large collection of GPU activation tensors.
        batches, notes = [], {}
        for js in self.batches(list(range(len(items)))):
            texts = [D.zero(items[j][0], D.CUES[op]) for j in js]
            x,i,t = self.begin(texts)
            xp = add_last(x,i,t,delta)
            clean, bare_logits = self.trace(x,i,t)
            pulsed, pulse_logits = self.trace(xp,i,t)
            changes = {key:residual_change(z,pulsed[key],i,t).cpu() for key,z in clean.items()}
            for key, change in changes.items(): notes.setdefault(key,[]).append(change)
            batches.append((js,i,t,{key:v.cpu() for key,v in clean.items()},changes,
                            bare_logits.cpu(),pulse_logits.cpu()))
        allchanges = {k:torch.cat(v) for k,v in notes.items()}
        stages = list(allchanges)
        # One direction per recipient, reused throughout depth, with own-pulse norm.
        gen = torch.Generator(device="cpu").manual_seed(self.a.seed + 812)
        noise = torch.randn((len(rows),self.net.config.hidden_size),generator=gen)
        noise = F.normalize(noise).to(self.device)
        worst = 0.
        for key in stages:
            block,phase = split_key(key)
            for js,i,t,clean,changes,bare_logits,pulse_logits in batches:
                z=clean[key].to(self.device)
                own=changes[key].to(self.device)
                donor=allchanges[key][[donors[j] for j in js]].to(self.device)
                other=allchanges[key][[others[j] for j in js]].to(self.device)
                r=torch.tensor([target[j] for j in js],device=self.device)
                d=torch.tensor([target[donors[j]] for j in js],device=self.device)
                scores={}
                # Source is shared up to numerical rounding. Native own transplant
                # should reproduce the same final logits at every boundary.
                for arm,v in [("bare",None),("own",own),("donor",donor),
                              ("matched",match_norm(donor,own)),("other",match_norm(other,own)),
                              ("random",match_norm(noise[js],own))]:
                    if arm == "bare": logits=bare_logits.to(self.device)
                    else: logits=self.tail(add_last(z,i,t,v),i,t,block,phase)
                    if arm == "own":
                        err=(logits-pulse_logits.to(self.device)).abs().max().item()
                        worst=max(worst,err)
                        # A stronger result-level control is stored per trial below.
                    scores[arm]=self.score(logits,r,d)
                cos=F.cosine_similarity(own,donor).tolist()
                on, dn=own.norm(dim=1).tolist(),donor.norm(dim=1).tolist()
                native_top=pulse_logits.argmax(1).tolist()
                for bi,j in enumerate(js):
                    rows[j]["stages"][key]=dict(arms={k:v[bi] for k,v in scores.items()},
                        own_norm=on[bi], donor_norm=dn[bi],cos=cos[bi],
                        native_top_id=native_top[bi])
            print(op,key, "donor margin shift", round(stage_summary(rows,key)["matched_shift"],3),
                  flush=True)
        meta["test_families"]=sorted({f for _,_,f in items})
        meta["other_receiver_class_count"]=sum(r["other_is_receiver_class"] for r in rows)
        meta["other_self_count"]=sum(r["other_is_self"] for r in rows)
        meta["own_reconstruction_max_logit_error"]=worst
        meta["own_reconstruction_top_mismatches"]=sum(
            s["arms"]["own"]["top_id"] != s["native_top_id"]
            for row in rows for s in row["stages"].values())

        # Independent ablations on the path from source to destination. Carry
        # clean and perturbed states from exactly the same recipient prompt.
        span=list(range(self.a.source+1,self.a.dest+1))
        cuts=[]
        for b in span:
            for kind in ("attn","mlp","both"):
                cuts.append((f"B{b} / {kind} / all",[b],kind,"all"))
        for scope in ("all","cue"):
            for kind in ("attn","mlp","both"):
                cuts.append((f"Span / {kind} / {scope}",span,kind,scope))
        # Skip exact duplicates for a one-block span.
        if len(span)==1: cuts=[c for c in cuts if not (c[0].startswith("Span") and c[3]=="all")]
        if not self.a.no_cuts:
            for name,blocks,kind,scope in cuts:
                for js,i,t,clean,changes,bare_logits,pulse_logits in batches:
                    x=clean[stages[0]].to(self.device)
                    xp=add_last(x,i,t,changes[stages[0]].to(self.device))
                    f=clean[stages[-1]].to(self.device)
                    df=changes[stages[-1]].to(self.device)
                    g=self.cut_state(x,i,t,blocks,kind,scope)
                    gp=self.cut_state(xp,i,t,blocks,kind,scope)
                    dg=residual_change(g,gp,i,t)
                    r=torch.tensor([target[j] for j in js],device=self.device)
                    d=torch.tensor([target[donors[j]] for j in js],device=self.device)
                    out={}
                    # The mixed arms retain the chosen full background, and
                    # exchange only the final-position difference at the span end.
                    for arm,state in [("cut_bare",g),("cut_pulse",gp),
                                      ("intact_bg_cut_pulse",add_last(f,i,t,dg)),
                                      ("cut_bg_intact_pulse",add_last(g,i,t,df))]:
                        out[arm]=self.score(self.tail(state,i,t,self.a.dest),r,d)
                    for bi,j in enumerate(js):
                        rows[j]["cuts"][name]={k:v[bi] for k,v in out.items()}
                print(op,name,flush=True)
        return dict(meta=meta,rows=rows,stages=stages,
                    stage_summary={k:stage_summary(rows,k) for k in stages},
                    cut_summary={name:cut_summary(rows,name,stages[-1]) for name,_,_,_ in cuts}
                    if not self.a.no_cuts else {})


def split_key(key):
    return int(key[1:].split(".")[0]), "attn" if key.endswith(".attn") else "out"


def avg(xs):
    return float(np.mean(list(xs)))


def stage_summary(rows, key):
    """Paired shifts on all assigned trials. No selection by successful transfer."""
    cells=[r["stages"][key]["arms"] for r in rows]
    out={}
    for arm in ARMS:
        a=[c[arm] for c in cells]
        out[arm]=dict(rec_hit=avg(x["top_id"]==r["target_id"] for x,r in zip(a,rows)),
                      donor_hit=avg(x["top_id"]==rows[r["donor"]]["target_id"] for x,r in zip(a,rows)),
                      donor_pair_win=avg(x["margin"]>0 for x in a),
                      mean_margin=avg(x["margin"] for x in a),
                      mean_rec_rank=avg(x["rec_rank"] for x in a),
                      mean_don_rank=avg(x["don_rank"] for x in a),
                      donor_lp_change=avg(x["don_lp"]-c["own"]["don_lp"] for x,c in zip(a,cells)),
                      rec_lp_change=avg(x["rec_lp"]-c["own"]["rec_lp"] for x,c in zip(a,cells)),
                      margin_shift=avg(x["margin"]-c["own"]["margin"] for x,c in zip(a,cells)))
    return dict(arms=out,matched_shift=out["matched"]["margin_shift"],
                matched_vs_other=avg(c["matched"]["don_lp"]-c["other"]["don_lp"] for c in cells),
                matched_margin_vs_other=avg(c["matched"]["margin"]-c["other"]["margin"] for c in cells),
                cos=avg(r["stages"][key]["cos"] for r in rows),
                n=len(rows))


def cut_summary(rows, name, last):
    out={}
    for arm in ("cut_bare","cut_pulse","intact_bg_cut_pulse","cut_bg_intact_pulse"):
        a=[r["cuts"][name][arm] for r in rows]
        out[arm]=dict(hit=avg(x["top_id"]==r["target_id"] for x,r in zip(a,rows)),
                      logp=avg(x["rec_lp"] for x in a),
                      mean_rank=avg(x["rec_rank"] for x in a))
    out["lift"]=avg(r["cuts"][name]["cut_pulse"]["rec_lp"]-r["cuts"][name]["cut_bare"]["rec_lp"] for r in rows)
    out["intact_hit"]=avg(r["stages"][last]["arms"]["own"]["top_id"]==r["target_id"] for r in rows)
    return out


def parse(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tiny", action="store_true")
    p.add_argument("--model", default="Qwen/Qwen3-1.7B")
    p.add_argument("--ops", nargs="+", choices=OPS, default=["capital","past","opposite","kind"])
    p.add_argument("--source", type=int, default=18)
    p.add_argument("--dest", type=int, default=21)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="runs")
    p.add_argument("--no-cuts", action="store_true",help="Only pulse exchange, no ablations")
    a=p.parse_args(argv)
    a.rank=16  # Engine's constructor validates rank, but no matrix is fitted.
    if not (0<=a.source<a.dest and a.batch>0):
        p.error("Need 0 <= source < dest and batch > 0")
    return a


@torch.inference_mode()
def run(a):
    torch.manual_seed(a.seed)
    out=Path(a.out)/(time.strftime("%Y%m%d-%H%M%S")+"_transplant")
    out.mkdir(parents=True,exist_ok=False)
    print(out.resolve(),flush=True)
    lab=Lab(a)
    report=dict(config=vars(a),device=lab.device,dtype=str(lab.net.dtype),
                revision=REV if not a.tiny and a.model=="Qwen/Qwen3-1.7B" else None,
                check=lab.validate(),ops={},skipped={})
    print("Native checks:",report["check"],flush=True)
    # Resolve all splits in the original order; selected operations run in CLI order.
    eps={e[0]:e[1:] for e in episodes(a.seed)}
    template=Path(__file__).with_name("transplant.html").read_text(encoding="utf-8")
    for op in a.ops:
        pairs,fit,test,demos=eps[op]
        if len({lab.enc(" "+pairs[j][1])[0] for j in test}) < 2:
            message="Held-out split has fewer than two distinct answer-token IDs; cannot exchange different answers."
            report["skipped"][op]=message
            print(op,"SKIPPED",message,flush=True)
            continue
        report["ops"][op]=lab.operation_transplant(op,pairs,fit,test,demos)
        s=json.dumps(report,ensure_ascii=False,allow_nan=False)
        # Separate compact index and per-operation records for convenient review.
        (out/(op+".json")).write_text(json.dumps(report["ops"][op],ensure_ascii=False,allow_nan=False),encoding="utf-8")
        summary={**report,"ops":{name:{k:v for k,v in obj.items() if k!="rows"} for name,obj in report["ops"].items()}}
        (out/"summary.json").write_text(json.dumps(summary,ensure_ascii=False,allow_nan=False,indent=2),encoding="utf-8")
        (out/"transplant.json").write_text(s,encoding="utf-8")
        (out/"transplant.html").write_text(template.replace("/*DATA*/",s.replace("<",r"\u003c")),encoding="utf-8")
    if not report["ops"]:
        (out/"summary.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
        raise ValueError("No requested relation has two distinct held-out answer tokens; see summary.json.")
    s=json.dumps(report,ensure_ascii=False,allow_nan=False)
    (out/"transplant.json").write_text(s,encoding="utf-8")
    summary={**report,"ops":{name:{k:v for k,v in obj.items() if k!="rows"} for name,obj in report["ops"].items()}}
    (out/"summary.json").write_text(json.dumps(summary,ensure_ascii=False,allow_nan=False,indent=2),encoding="utf-8")
    (out/"transplant.html").write_text(template.replace("/*DATA*/",s.replace("<",r"\u003c")),encoding="utf-8")
    print("Open",out.resolve()/"transplant.html",flush=True)
    return report


if __name__=="__main__":
    run(parse())
