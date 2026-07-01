#!/usr/bin/env python3
"""honest_eval.py — Permea honest-evaluation harness (Paper 1 main result engine).
Condition A (random/stratified CV) vs Condition B (identity-controlled grouped CV),
multi-seed point estimates + paired bootstrap 95% CI on Delta=B-A at a FIXED operating point.
Representation-agnostic (physchem CSV or (N,D) .npy) and cluster-agnostic (TSV from any tool)."""
import argparse, csv, json, hashlib, sys
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
from sklearn.metrics import (roc_auc_score, average_precision_score, matthews_corrcoef,
                             f1_score, balanced_accuracy_score, precision_score, recall_score)
PHYSCHEM_COLS = ["length","charge","gravy","pI","aromaticity"]
THRESHOLD_METRICS = ["mcc","f1","balanced_acc","precision","recall"]
RANK_METRICS = ["roc_auc","pr_auc"]
ALL_METRICS = RANK_METRICS + THRESHOLD_METRICS

def load_data(path):
    rows=list(csv.DictReader(open(path)))
    ids=[r["sequence_id"] for r in rows]
    y=np.array([int(r["label"]) for r in rows])
    physchem=np.array([[float(r[c]) for c in PHYSCHEM_COLS] for r in rows])
    return rows, ids, y, physchem

def get_representation(args, rows, physchem):
    if args.representation=="physchem": return physchem
    X=np.load(args.embeddings)
    if X.shape[0]!=len(rows): sys.exit(f"Embedding rows {X.shape[0]} != dataset rows {len(rows)}.")
    return X

def read_clusters(path, ids):
    m={}
    for line in open(path):
        line=line.strip()
        if not line: continue
        sid,cid=line.split("\t")[:2]; m[sid]=cid
    if any(s not in m for s in ids): sys.exit("cluster file missing sequence_ids.")
    uniq={}; groups=np.empty(len(ids),dtype=int)
    for i,s in enumerate(ids):
        c=m[s]; uniq.setdefault(c,len(uniq)); groups[i]=uniq[c]
    return groups

def make_models():
    return [("dummy", lambda: DummyClassifier(strategy="most_frequent"), False),
            ("logreg", lambda: LogisticRegression(max_iter=2000, class_weight="balanced"), True),
            ("rf", lambda: RandomForestClassifier(n_estimators=400, class_weight="balanced",
                                                  random_state=42, n_jobs=-1), False)]

def oof_predict(X,y,splitter,split_args,factory,scale):
    oof=np.zeros(len(y))
    for tr,te in splitter.split(X,y,*split_args):
        Xtr,Xte=X[tr],X[te]
        if scale:
            sc=StandardScaler().fit(Xtr); Xtr,Xte=sc.transform(Xtr),sc.transform(Xte)
        clf=factory(); clf.fit(Xtr,y[tr])
        oof[te]=clf.predict_proba(Xte)[:,1] if hasattr(clf,"predict_proba") else clf.predict(Xte)
    return oof

def tune_threshold(y,oof):
    if len(np.unique(oof))<=1: return 0.5
    ths=np.linspace(0.05,0.95,19)
    return float(max(ths,key=lambda t:f1_score(y,(oof>=t).astype(int),zero_division=0)))

def metrics_at(y,oof,thr):
    out={}
    try:
        out["roc_auc"]=roc_auc_score(y,oof); out["pr_auc"]=average_precision_score(y,oof)
    except ValueError:
        out["roc_auc"]=float("nan"); out["pr_auc"]=float("nan")
    pred=(oof>=thr).astype(int)
    out["mcc"]=matthews_corrcoef(y,pred) if len(np.unique(pred))>1 else 0.0
    out["f1"]=f1_score(y,pred,zero_division=0)
    out["balanced_acc"]=balanced_accuracy_score(y,pred)
    out["precision"]=precision_score(y,pred,zero_division=0)
    out["recall"]=recall_score(y,pred,zero_division=0)
    return out

def run_condition(X,y,groups,factory,scale,seeds,k):
    oofs=[]; mets=[]; thrs=[]
    for s in seeds:
        if groups is None: sp=StratifiedKFold(k,shuffle=True,random_state=s); sa=()
        else: sp=StratifiedGroupKFold(k,shuffle=True,random_state=s); sa=(groups,)
        oof=oof_predict(X,y,sp,sa,factory,scale)
        thr=tune_threshold(y,oof)
        oofs.append(oof); thrs.append(thr); mets.append(metrics_at(y,oof,thr))
    return oofs,mets,thrs

def agg(mets,key):
    v=np.array([m[key] for m in mets],float); return float(np.nanmean(v)),float(np.nanstd(v))

def make_cluster_resampler(groups):
    """resample(rng,n) -> row indices, resampling CLUSTERS with replacement.
    Independent unit under identity control is the cluster, not the row; row-level
    resampling understates the CI. groups=None falls back to row-level."""
    if groups is None:
        return lambda rng,n: rng.integers(0,n,n)
    groups=np.asarray(groups); uniq=np.unique(groups)
    members=[np.where(groups==c)[0] for c in uniq]
    def resample(rng,n=None):
        drawn=rng.integers(0,len(uniq),len(uniq))
        return np.concatenate([members[j] for j in drawn])
    return resample

def paired_bootstrap(y,oofA,thrA,oofB,thrB,n_boot,seed=0,groups=None):
    """All-metric paired bootstrap at FIXED thresholds. Returns key->(med,lo,hi).
    Resamples at the CLUSTER level when groups is given (correct independent unit
    under identity-controlled splitting); falls back to row-level if groups is None."""
    rng=np.random.default_rng(seed); n=len(y)
    resample=make_cluster_resampler(groups)
    acc={k:[] for k in ALL_METRICS}
    for _ in range(n_boot):
        idx=resample(rng,n); yb=y[idx]
        if len(np.unique(yb))<2: continue
        mA=metrics_at(yb,oofA[idx],thrA); mB=metrics_at(yb,oofB[idx],thrB)
        for k in ALL_METRICS: acc[k].append(mB[k]-mA[k])
    out={}
    for k in ALL_METRICS:
        d=np.array(acc[k])
        out[k]=(float(np.nanmedian(d)),float(np.nanpercentile(d,2.5)),float(np.nanpercentile(d,97.5)))
    return out

def sha256(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for chunk in iter(lambda:f.read(8192),b""): h.update(chunk)
    return h.hexdigest()

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--data",required=True)
    ap.add_argument("--representation",required=True,
                    choices=["physchem","esm2_35m","esm2_150m","esm2_650m","custom"])
    ap.add_argument("--embeddings",default=None)
    ap.add_argument("--clusters",required=True)
    ap.add_argument("--threshold-label",default="NA")
    ap.add_argument("--seeds",type=int,default=5)
    ap.add_argument("--k",type=int,default=5)
    ap.add_argument("--n-boot",type=int,default=2000)
    ap.add_argument("--out",required=True)
    args=ap.parse_args()
    if args.representation!="physchem" and not args.embeddings: sys.exit("Embeddings required.")
    rows,ids,y,physchem=load_data(args.data)
    X=get_representation(args,rows,physchem); groups=read_clusters(args.clusters,ids)
    seeds=list(range(args.seeds)); nc=len(set(groups.tolist())); sizes=np.bincount(groups)
    print(f"[info] N={len(y)} pos={int(y.sum())} rep={args.representation} dim={X.shape[1]} "
          f"clusters={nc} largest={sizes.max()} singletons={(sizes==1).sum()}")
    out_rows=[]
    for name,factory,scale in make_models():
        oA,mA,tA=run_condition(X,y,None,factory,scale,seeds,args.k)
        oB,mB,tB=run_condition(X,y,groups,factory,scale,seeds,args.k)
        # n_boot==0 skips the (expensive) paired bootstrap and leaves CI fields empty:
        # use this for fast point-estimate passes; rerun with n_boot>0 for headline CIs.
        boot=paired_bootstrap(y,oA[0],tA[0],oB[0],tB[0],args.n_boot,seed=0,groups=groups) if args.n_boot>0 else None
        for key in ALL_METRICS:
            aA,sA=agg(mA,key); aB,sB=agg(mB,key)
            if boot is None:
                med=lo=hi=""; ci_excl=""
            else:
                m,l,h=boot[key]; med,lo,hi=round(m,4),round(l,4),round(h,4); ci_excl=bool(lo>0 or hi<0)
            out_rows.append(dict(representation=args.representation,model=name,metric=key,
                threshold_label=args.threshold_label,
                A_mean=round(aA,4),A_std=round(sA,4),B_mean=round(aB,4),B_std=round(sB,4),
                delta_point=round(aB-aA,4),delta_boot_median=med,
                delta_ci_lo=lo,delta_ci_hi=hi,
                ci_excludes_zero=ci_excl,n_clusters=nc,seeds=args.seeds,k=args.k))
        print(f"  [{name}] PR-AUC A={agg(mA,'pr_auc')[0]:.3f} B={agg(mB,'pr_auc')[0]:.3f} | "
              f"MCC A={agg(mA,'mcc')[0]:.3f} B={agg(mB,'mcc')[0]:.3f}")
    fields=list(out_rows[0].keys())
    with open(args.out,"w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(out_rows)
    man=dict(artifact_type="public_safe_aggregate_honest_eval",data_sha256=sha256(args.data),
             clusters_file=args.clusters,threshold_label=args.threshold_label,
             representation=args.representation,embeddings=args.embeddings,
             seeds=args.seeds,k=args.k,n_boot=args.n_boot,n=len(y),pos=int(y.sum()),
             neg=int((y==0).sum()),n_clusters=nc,
             claim_boundary="computational evaluation only; no wet-lab/transport/clinical claim")
    json.dump(man,open(args.out.replace(".csv","_manifest.json"),"w"),indent=2)
    print(f"[done] wrote {args.out}")

if __name__=="__main__": main()
