from __future__ import annotations
import argparse, itertools, json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score
from common import load_config,resolve_path,write_json,sha256,stable_seed,EDU_GROUPS,INCOME_GROUPS

def holm(pvals):
    p=np.asarray(pvals,float); m=len(p); order=np.argsort(p); adj=np.empty(m); running=0.0
    for rank,idx in enumerate(order): running=max(running,(m-rank)*p[idx]); adj[idx]=min(1.0,running)
    return adj

def seed_boot_ci(x,B,seed):
    x=np.asarray(x,float); rng=np.random.default_rng(int(seed)); vals=np.array([rng.choice(x,len(x),replace=True).mean() for _ in range(int(B))]); return np.quantile(vals,[.025,.975]).tolist()

def summarize(df,by,metrics,B,seed):
    rows=[]
    for keys,g in df.groupby(by,dropna=False):
        keys=keys if isinstance(keys,tuple) else (keys,); row=dict(zip(by,keys)); row["n_seeds"]=int(g["seed"].nunique()) if "seed" in g else len(g)
        for m in metrics:
            vals=g[m].dropna().to_numpy(float); ci=seed_boot_ci(vals,B,stable_seed(seed,*keys,m)) if len(vals) else [np.nan,np.nan]; row[m+"_mean"]=float(vals.mean()) if len(vals) else np.nan; row[m+"_sd"]=float(vals.std(ddof=1)) if len(vals)>1 else 0.0; row[m+"_min"]=float(vals.min()) if len(vals) else np.nan; row[m+"_max"]=float(vals.max()) if len(vals) else np.nan; row[m+"_ci_low"],row[m+"_ci_high"]=ci
        rows.append(row)
    return pd.DataFrame(rows)

def aucs_by_group(df,groups):
    return {g:float(roc_auc_score(d["membership"],d["score_mean"])) for g in groups if len((d:=df[df["group"]==g])) and d["membership"].nunique()==2}

def permute_group_labels_within_membership(df,rng):
    x=df.copy(); labels=x["group"].to_numpy().copy(); y=x["membership"].to_numpy()
    for cls in [0,1]:
        idx=np.where(y==cls)[0]; labels[idx]=rng.permutation(labels[idx])
    x["group"]=labels; return x

def subgroup_inference(scores,groups,Bperm,Bboot,seed):
    obs=aucs_by_group(scores,groups); obs_range=max(obs.values())-min(obs.values()); rng=np.random.default_rng(int(seed)); null=[]
    for _ in range(int(Bperm)):
        a=aucs_by_group(permute_group_labels_within_membership(scores,rng),groups)
        if len(a)==len(obs): null.append(max(a.values())-min(a.values()))
    omnibus_p=(1+sum(v>=obs_range for v in null))/(1+len(null))
    pair=[]
    for a,b in itertools.combinations(groups,2):
        da=scores[scores["group"]==a].copy(); db=scores[scores["group"]==b].copy(); obs_diff=obs[a]-obs[b]
        comb=pd.concat([da,db],ignore_index=True); rr=np.random.default_rng(stable_seed(seed,a,b,"perm")); pv=[]
        for _ in range(int(Bperm)):
            z=permute_group_labels_within_membership(comb,rr); aa=aucs_by_group(z,[a,b]); pv.append(abs(aa[a]-aa[b]))
        p=(1+sum(v>=abs(obs_diff) for v in pv))/(1+len(pv))
        rb=np.random.default_rng(stable_seed(seed,a,b,"boot")); diffs=[]
        for _ in range(int(Bboot)):
            def boot_group(d):
                parts=[]
                for cls in [0,1]:
                    q=d[d["membership"]==cls]; parts.append(q.iloc[rb.integers(0,len(q),len(q))])
                return pd.concat(parts,ignore_index=True)
            ba,bb=boot_group(da),boot_group(db); diffs.append(roc_auc_score(ba["membership"],ba["score_mean"])-roc_auc_score(bb["membership"],bb["score_mean"]))
        lo,hi=np.quantile(diffs,[.025,.975]); pair.append({"group_a":a,"group_b":b,"auc_a":obs[a],"auc_b":obs[b],"auc_diff_a_minus_b":obs_diff,"ci_low":float(lo),"ci_high":float(hi),"p_raw":float(p)})
    if pair:
        adj=holm([r["p_raw"] for r in pair])
        for r,p in zip(pair,adj): r["p_holm_within_model_dimension"]=float(p)
    return {"subgroup_auc_range":float(obs_range),"omnibus_p":float(omnibus_p),"group_aucs":obs},pair

def model_swap_test(scores_a,scores_b,B,seed):
    a=scores_a.set_index("target_id"); b=scores_b.set_index("target_id"); common=a.index.intersection(b.index); a=a.loc[common]; b=b.loc[common]
    if not np.array_equal(a["membership"].to_numpy(),b["membership"].to_numpy()): raise AssertionError("Membership labels misaligned")
    y=a["membership"].to_numpy(int); sa=a["score_mean"].to_numpy(float); sb=b["score_mean"].to_numpy(float); obs=roc_auc_score(y,sa)-roc_auc_score(y,sb); rng=np.random.default_rng(int(seed)); null=[]
    for _ in range(int(B)):
        swap=rng.integers(0,2,len(y)).astype(bool); xa=np.where(swap,sb,sa); xb=np.where(swap,sa,sb); null.append(abs(roc_auc_score(y,xa)-roc_auc_score(y,xb)))
    p=(1+sum(v>=abs(obs) for v in null))/(1+len(null)); return float(obs),float(p)

def main(config_path):
    cfg=load_config(config_path); res=resolve_path(cfg,"results_dir"); figs=resolve_path(cfg,"figures_dir"); figs.mkdir(parents=True,exist_ok=True); (res/"derived").mkdir(parents=True,exist_ok=True)
    B=int(cfg["statistics"]["seed_bootstrap_iterations"]); seed=int(cfg["statistics"]["random_seed"]); pc=cfg["privacy"]
    po=pd.read_csv(res/"privacy_overall.csv"); ps=pd.read_csv(res/"privacy_subgroups.csv"); pp=pd.read_csv(res/"privacy_proxies.csv"); ut=pd.read_csv(res/"utility_tstr.csv")
    summarize(po,["model"],["roc_auc","attack_advantage","tpr_at_low_fpr","mean_member_distance","mean_nonmember_distance"],B,seed).to_csv(res/"summary_privacy_overall.csv",index=False)
    summarize(ps,["model","dimension","group"],["roc_auc","attack_advantage","tpr_at_low_fpr"],B,seed).to_csv(res/"summary_privacy_subgroups.csv",index=False)
    summarize(pp,["model"],["dcr_mean","dcr_median","dcr_p01","dcr_p05","nndr_mean","nndr_median","nndr_p01","nndr_p05"],B,seed).to_csv(res/"summary_privacy_proxies.csv",index=False)
    summarize(ut,["generator","utility_model"],["auroc","auprc","f1","balanced_accuracy"],B,seed).to_csv(res/"summary_utility.csv",index=False)
    scores=pd.read_csv(res/"raw"/"privacy_target_scores.csv.gz"); avg=scores.groupby(["scope","dimension","group","target_id","row_id","membership","model"],as_index=False)["score"].mean().rename(columns={"score":"score_mean"}); avg.to_csv(res/"derived"/"privacy_target_scores_mean_over_seeds.csv",index=False)
    model_tests=[]
    oa=avg[(avg.scope=="overall")&(avg.model=="CTGAN")]; ob=avg[(avg.scope=="overall")&(avg.model=="TVAE")]; diff,p=model_swap_test(oa,ob,int(pc["subgroup_permutation_iterations"]),stable_seed(seed,"ctgan_tvae_overall")); model_tests.append({"comparison":"CTGAN_vs_TVAE","metric":"overall_mean_seed_score_AUC","auc_diff_CTGAN_minus_TVAE":diff,"p_permutation":p})
    pd.DataFrame(model_tests).to_csv(res/"model_level_target_permutation_tests.csv",index=False)
    omnibus=[]; pairs=[]
    for model in ["CTGAN","TVAE"]:
        for dim,groups in [("EDU_GROUP",EDU_GROUPS),("INCOME_GROUP",INCOME_GROUPS)]:
            d=avg[(avg.scope=="subgroup")&(avg.model==model)&(avg.dimension==dim)].copy(); om,pa=subgroup_inference(d,groups,int(pc["subgroup_permutation_iterations"]),int(pc["subgroup_pairwise_bootstrap_iterations"]),stable_seed(seed,model,dim)); omnibus.append({"model":model,"dimension":dim,**om})
            for r in pa: pairs.append({"model":model,"dimension":dim,**r})
    pd.DataFrame(omnibus).to_csv(res/"subgroup_omnibus_tests.csv",index=False); pd.DataFrame(pairs).to_csv(res/"subgroup_pairwise_auc_tests.csv",index=False)
    disp=ps.groupby(["model","seed","dimension"])["roc_auc"].agg(lambda s:float(s.max()-s.min())).reset_index(name="auc_max_min_disparity"); disp.to_csv(res/"subgroup_auc_disparity_by_seed.csv",index=False)
    sm=pd.read_csv(res/"summary_privacy_subgroups.csv")
    for dim in sm["dimension"].unique():
        d=sm[sm["dimension"]==dim]; pivot=d.pivot(index="group",columns="model",values="roc_auc_mean"); ax=pivot.plot(kind="bar",figsize=(9,5)); ax.set_ylabel("Mean membership-inference ROC-AUC"); ax.set_xlabel(dim); ax.set_title(f"Subgroup privacy risk: {dim}"); plt.tight_layout(); plt.savefig(figs/f"privacy_auc_{dim.lower()}.png",dpi=180); plt.close()
    su=pd.read_csv(res/"summary_utility.csv")
    for um in su["utility_model"].unique():
        d=su[(su["utility_model"]==um)&(su["generator"]!="REAL_BASELINE")].set_index("generator")["auroc_mean"]; ax=d.plot(kind="bar",figsize=(7,4)); ax.set_ylabel("Mean holdout AUROC"); ax.set_title(f"TSTR utility: {um}"); plt.tight_layout(); plt.savefig(figs/f"utility_{um.lower()}.png",dpi=180); plt.close()
    files=[]
    for pth in sorted([p for p in res.rglob("*") if p.is_file() and p.name not in {"evidence_manifest.json","validation_report.json"}]+[p for p in figs.rglob("*") if p.is_file()]): files.append({"path":str(pth.relative_to(res.parent)),"sha256":sha256(pth),"bytes":pth.stat().st_size})
    write_json({"files":files,"generated_by":"05_stats_evidence.py","note":"Seed-level confidence intervals are descriptive with five seeds; subgroup inferential tests use fixed targets with scores averaged over seeds and membership-stratified permutations."},res/"evidence_manifest.json")

if __name__=="__main__":
    ap=argparse.ArgumentParser(); ap.add_argument("--config",default="config.yaml"); main(ap.parse_args().config)
