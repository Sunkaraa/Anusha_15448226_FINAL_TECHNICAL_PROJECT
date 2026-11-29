from __future__ import annotations
import argparse, gzip, json, math
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, MinMaxScaler, FunctionTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import roc_auc_score, roc_curve
from common import (BASE_COLS,NUMERIC_COLS,CATEGORICAL_COLS,EDU_GROUPS,INCOME_GROUPS,load_config,resolve_path,
                    read_csv_typed,stable_seed,write_json)

def _scale_onehot(x): return x*(1.0/math.sqrt(2.0))

def make_repr_fit(member,nonmember):
    base=pd.concat([member[BASE_COLS],nonmember[BASE_COLS]],ignore_index=True)
    num=Pipeline([("imp",SimpleImputer(strategy="median")),("scale",MinMaxScaler(clip=True))])
    cat=Pipeline([("imp",SimpleImputer(strategy="most_frequent")),("oh",OneHotEncoder(handle_unknown="ignore",sparse_output=True,dtype=np.float64)),("scale_mismatch",FunctionTransformer(_scale_onehot,accept_sparse=True))])
    pre=ColumnTransformer([("num",num,NUMERIC_COLS),("cat",cat,CATEGORICAL_COLS)],sparse_threshold=0.1); pre.fit(base); return pre

def nearest_distances(pre,reference,targets,n_neighbors=1,batch=256):
    Xr=pre.transform(reference[BASE_COLS]); Xr=sparse.csr_matrix(Xr) if not sparse.issparse(Xr) else Xr.tocsr()
    nn=NearestNeighbors(n_neighbors=n_neighbors,metric="euclidean",algorithm="brute",n_jobs=-1); nn.fit(Xr); out=[]
    for i in range(0,len(targets),batch):
        Xq=pre.transform(targets.iloc[i:i+batch][BASE_COLS]); Xq=sparse.csr_matrix(Xq) if not sparse.issparse(Xq) else Xq.tocsr(); d,_=nn.kneighbors(Xq,return_distance=True); out.append(d)
    return np.vstack(out)

def metric_bundle(y,score,low_fpr):
    y=np.asarray(y,int); score=np.asarray(score,float); auc=float(roc_auc_score(y,score)); fpr,tpr,_=roc_curve(y,score)
    adv=float(np.max(tpr-fpr)); valid=np.where(fpr<=float(low_fpr))[0]; tpr_low=float(np.max(tpr[valid])) if len(valid) else 0.0
    return {"roc_auc":auc,"attack_advantage":adv,"tpr_at_low_fpr":tpr_low}

def bootstrap_metrics(y,score,B,seed,low_fpr):
    y=np.asarray(y,int); score=np.asarray(score,float); rng=np.random.default_rng(int(seed)); i0=np.where(y==0)[0]; i1=np.where(y==1)[0]; vals=[]
    for _ in range(int(B)):
        idx=np.r_[rng.choice(i0,len(i0),replace=True),rng.choice(i1,len(i1),replace=True)]; vals.append(metric_bundle(y[idx],score[idx],low_fpr))
    out={}
    for k in ["roc_auc","attack_advantage","tpr_at_low_fpr"]:
        q=np.quantile([v[k] for v in vals],[.025,.975]); out[k+"_ci_low"],out[k+"_ci_high"]=float(q[0]),float(q[1])
    return out

def balanced_target_sample(member,nonmember,dimension,groups,n,seed):
    rng=np.random.default_rng(int(seed)); parts=[]
    for df,y in [(member,1),(nonmember,0)]:
        for g in groups:
            sub=df[df[dimension].astype(str)==str(g)]
            if len(sub)<n: raise ValueError(f"Not enough targets for {dimension}={g}, membership={y}: {len(sub)}<{n}")
            idx=rng.choice(sub.index.to_numpy(),n,replace=False); x=sub.loc[idx].copy(); x["_Y"]=y; x["_GROUP"]=str(g); parts.append(x)
    return pd.concat(parts,ignore_index=True)

def main(config_path):
    cfg=load_config(config_path); proc=resolve_path(cfg,"processed_dir"); res=resolve_path(cfg,"results_dir"); (res/"raw").mkdir(parents=True,exist_ok=True)
    member=read_csv_typed(proc/"02_member_train.csv"); nonmember=read_csv_typed(proc/"03_nonmember_audit.csv")
    pc=cfg["privacy"]; pre=make_repr_fit(member,nonmember); rng=np.random.default_rng(int(pc["random_seed"]))
    n0=min(int(pc["overall_targets_per_class"]),len(member),len(nonmember)); midx=rng.choice(member.index,n0,replace=False); nidx=rng.choice(nonmember.index,n0,replace=False)
    overall=pd.concat([member.loc[midx].assign(_Y=1),nonmember.loc[nidx].assign(_Y=0)],ignore_index=True); overall["_TARGET_ID"]="overall:"+overall["ROW_ID"].astype(int).astype(str)
    specs={"EDU_GROUP":EDU_GROUPS,"INCOME_GROUP":INCOME_GROUPS}; subs={}; target_manifest=[]
    for dim,groups in specs.items():
        min_avail=min(min((member[dim].astype(str)==g).sum(),(nonmember[dim].astype(str)==g).sum()) for g in groups); n=min(int(pc["subgroup_targets_per_class"]),int(min_avail))
        t=balanced_target_sample(member,nonmember,dim,groups,n,stable_seed(pc["random_seed"],"targets",dim)); t["_TARGET_ID"]=dim+":"+t["ROW_ID"].astype(int).astype(str); subs[dim]=t; target_manifest.append({"dimension":dim,"groups":groups,"n_per_group_per_class":n,"total_targets":len(t)})
    write_json({"attack_name":pc["attack_name"],"attack_definition":pc["attack_definition"],"distance":"Euclidean over numeric min-max [0,1] and categorical one-hot blocks scaled by 1/sqrt(2), making a categorical mismatch contribute squared distance 1","overall_n_per_class":n0,"subgroup_target_pools":target_manifest,"targets_fixed_across_models_and_seeds":True},res/"attack_protocol.json")
    overall_rows=[]; subgroup_rows=[]; proxy_rows=[]; score_rows=[]
    for seed in cfg["models"]["seeds"]:
        for model in ["ctgan","tvae"]:
            syn=read_csv_typed(proc/f"synthetic_{model}_seed{seed}.csv"); d=nearest_distances(pre,syn,overall,1,int(pc["query_batch_size"]))[:,0]; y=overall["_Y"].to_numpy(int); score=-d
            met=metric_bundle(y,score,pc["low_fpr"]); ci=bootstrap_metrics(y,score,pc["bootstrap_iterations"],stable_seed(seed,model,"overall"),pc["low_fpr"])
            overall_rows.append({"model":model.upper(),"seed":int(seed),"attack":pc["attack_name"],"n_member":n0,"n_nonmember":n0,**met,**ci,"mean_member_distance":float(d[y==1].mean()),"mean_nonmember_distance":float(d[y==0].mean())})
            for i,row in overall[["_TARGET_ID","ROW_ID","_Y"]].iterrows(): score_rows.append({"scope":"overall","dimension":"OVERALL","group":"ALL","target_id":row["_TARGET_ID"],"row_id":int(row["ROW_ID"]),"membership":int(row["_Y"]),"model":model.upper(),"seed":int(seed),"distance":float(d[i]),"score":float(score[i])})
            for dim,targ in subs.items():
                dd=nearest_distances(pre,syn,targ,1,int(pc["query_batch_size"]))[:,0]; tmp=targ[["_TARGET_ID","ROW_ID","_Y","_GROUP"]].copy(); tmp["_DIST"]=dd; tmp["_SCORE"]=-dd
                for g,sub in tmp.groupby("_GROUP",sort=False):
                    yy=sub["_Y"].to_numpy(int); ss=sub["_SCORE"].to_numpy(float); mm=metric_bundle(yy,ss,pc["low_fpr"]); ci=bootstrap_metrics(yy,ss,pc["bootstrap_iterations"],stable_seed(seed,model,dim,g),pc["low_fpr"])
                    subgroup_rows.append({"model":model.upper(),"seed":int(seed),"attack":pc["attack_name"],"dimension":dim,"group":str(g),"n_member":int((yy==1).sum()),"n_nonmember":int((yy==0).sum()),**mm,**ci})
                for _,row in tmp.iterrows(): score_rows.append({"scope":"subgroup","dimension":dim,"group":str(row["_GROUP"]),"target_id":row["_TARGET_ID"],"row_id":int(row["ROW_ID"]),"membership":int(row["_Y"]),"model":model.upper(),"seed":int(seed),"distance":float(row["_DIST"]),"score":float(row["_SCORE"])})
            pn=min(int(pc["proxy_sample_size"]),len(syn)); prng=np.random.default_rng(stable_seed(pc["random_seed"],"proxy",model,seed)); psyn=syn.iloc[prng.choice(len(syn),pn,replace=False)].reset_index(drop=True); pdist=nearest_distances(pre,member,psyn,2,int(pc["query_batch_size"])); d1,d2=pdist[:,0],pdist[:,1]; ratio=d1/(d2+1e-12)
            proxy_rows.append({"model":model.upper(),"seed":int(seed),"n":pn,"dcr_mean":float(np.mean(d1)),"dcr_median":float(np.median(d1)),"dcr_p01":float(np.quantile(d1,.01)),"dcr_p05":float(np.quantile(d1,.05)),"nndr_mean":float(np.mean(ratio)),"nndr_median":float(np.median(ratio)),"nndr_p01":float(np.quantile(ratio,.01)),"nndr_p05":float(np.quantile(ratio,.05))})
    pd.DataFrame(overall_rows).to_csv(res/"privacy_overall.csv",index=False); pd.DataFrame(subgroup_rows).to_csv(res/"privacy_subgroups.csv",index=False); pd.DataFrame(proxy_rows).to_csv(res/"privacy_proxies.csv",index=False)
    scores=pd.DataFrame(score_rows); scores.to_csv(res/"raw"/"privacy_target_scores.csv.gz",index=False,compression="gzip")

if __name__=="__main__":
    ap=argparse.ArgumentParser(); ap.add_argument("--config",default="config.yaml"); main(ap.parse_args().config)
