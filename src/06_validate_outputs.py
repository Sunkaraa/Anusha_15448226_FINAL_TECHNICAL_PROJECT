from __future__ import annotations
import argparse,json,re,zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from common import load_config,resolve_path,read_csv_typed,sha256,BASE_COLS,EDU_GROUPS,INCOME_GROUPS,package_versions

def finite_between(s,lo=None,hi=None):
    x=pd.to_numeric(s,errors="coerce"); ok=np.isfinite(x)
    if lo is not None: ok &= x>=lo
    if hi is not None: ok &= x<=hi
    return bool(ok.all())

def main(config_path):
    cfg=load_config(config_path); proc=resolve_path(cfg,"processed_dir"); res=resolve_path(cfg,"results_dir"); models=resolve_path(cfg,"models_dir"); raw=resolve_path(cfg,"raw_zip")
    checks={}; failures=[]
    def ck(name,cond,detail=None):
        checks[name]={"pass":bool(cond),"detail":detail};
        if not cond: failures.append(name)
    ck("raw_zip_exists",raw.exists(),str(raw));
    if raw.exists():
        try:
            with zipfile.ZipFile(raw) as z: bad=z.testzip(); person=[n for n in z.namelist() if Path(n).name.lower().startswith("psam_pus") and n.lower().endswith(".csv")]
            ck("raw_zip_crc_ok",bad is None,bad); ck("raw_zip_person_member_present",bool(person),person); checks["raw_zip_sha256"]={"pass":True,"detail":sha256(raw)}
            srcm=raw.parent/"source_download_manifest.json"
            if srcm.exists():
                sm=json.load(open(srcm)); ck("raw_hash_matches_download_manifest",sm.get("sha256")==sha256(raw),(sm.get("sha256"),sha256(raw)))
        except Exception as e: ck("raw_zip_readable",False,repr(e))
    req_split=[proc/"02_member_train.csv",proc/"03_nonmember_audit.csv",proc/"04_utility_holdout.csv"]
    ck("split_files_present",all(p.exists() for p in req_split),[str(p) for p in req_split])
    if all(p.exists() for p in req_split):
        m,n,h=[read_csv_typed(p) for p in req_split]; sets=[set(x["ROW_ID"].astype(int)) for x in [m,n,h]]
        ck("split_overlap_none",sets[0].isdisjoint(sets[1]) and sets[0].isdisjoint(sets[2]) and sets[1].isdisjoint(sets[2]))
        ck("member_rows",len(m)==int(cfg["sampling"]["member_size"]),len(m)); ck("nonmember_rows",len(n)==int(cfg["sampling"]["nonmember_size"]),len(n)); ck("holdout_rows",len(h)==int(cfg["sampling"]["holdout_size"]),len(h))
        for split_name,df in [("member",m),("nonmember",n),("holdout",h)]:
            ck(f"{split_name}_columns",all(c in df.columns for c in BASE_COLS+["PWGTP","ADJINC","ROW_ID","EDU_GROUP","INCOME_GROUP"]),df.columns.tolist())
            ck(f"{split_name}_age_range",pd.to_numeric(df.AGEP,errors="coerce").between(25,64).all())
            ck(f"{split_name}_education_coverage",set(df.EDU_GROUP.astype(str))==set(EDU_GROUPS),sorted(df.EDU_GROUP.astype(str).unique()))
            ck(f"{split_name}_income_coverage",set(df.INCOME_GROUP.astype(str))==set(INCOME_GROUPS),sorted(df.INCOME_GROUP.astype(str).unique()))
            ck(f"{split_name}_pincp_finite",finite_between(df.PINCP))
    seeds=[int(x) for x in cfg["models"]["seeds"]]; expected={(g,s) for g in ["ctgan","tvae"] for s in seeds}
    synth={(m.group(1),int(m.group(2))):p for p in proc.glob("synthetic_*_seed*.csv") if (m:=re.fullmatch(r"synthetic_(ctgan|tvae)_seed(\d+)\.csv",p.name))}
    ck("synthetic_exact_seed_model_grid",set(synth)==expected,sorted(synth));
    for key,p in synth.items():
        df=read_csv_typed(p); ck(f"synthetic_{key[0]}_{key[1]}_rows",len(df)==int(cfg["models"]["synthetic_rows"]),len(df)); ck(f"synthetic_{key[0]}_{key[1]}_columns",list(df.columns)==BASE_COLS,list(df.columns)); ck(f"synthetic_{key[0]}_{key[1]}_nonempty",p.stat().st_size>1000,p.stat().st_size)
        if list(df.columns)==BASE_COLS:
            age=pd.to_numeric(df['AGEP'],errors='coerce'); ck(f"synthetic_{key[0]}_{key[1]}_age",bool(age.between(25,64).all())); ck(f"synthetic_{key[0]}_{key[1]}_age_integer",bool(np.allclose(age.to_numpy(float),np.round(age.to_numpy(float)),equal_nan=False)))
            ck(f"synthetic_{key[0]}_{key[1]}_pincp_finite",finite_between(df['PINCP']))
            wk=pd.to_numeric(df['WKHP'],errors='coerce'); ck(f"synthetic_{key[0]}_{key[1]}_wkhp",bool((wk.isna()|wk.between(1,99)).all())); wkf=wk.dropna().to_numpy(float); ck(f"synthetic_{key[0]}_{key[1]}_wkhp_integer",bool(np.allclose(wkf,np.round(wkf))) if len(wkf) else True)
            schl=pd.to_numeric(df['SCHL'],errors='coerce'); ck(f"synthetic_{key[0]}_{key[1]}_schl",bool(schl.between(1,24).all()))
            cow=df['COW'].astype(str); ck(f"synthetic_{key[0]}_{key[1]}_cow",bool((cow.eq('NA')|cow.isin([str(i) for i in range(1,10)])).all()))
            mar=df['MAR'].astype(str); ck(f"synthetic_{key[0]}_{key[1]}_mar",bool(mar.isin([str(i) for i in range(1,6)]).all()))
            occ=df['OCCP'].astype(str); ck(f"synthetic_{key[0]}_{key[1]}_occp",bool((occ.eq('NA')|occ.str.fullmatch(r'\d{4}',na=False)).all()))
    man=res/"training_run_manifest.csv"; ck("training_manifest_present",man.exists())
    if man.exists():
        tr=pd.read_csv(man); ck("training_manifest_10_runs",len(tr)==len(expected),len(tr)); ck("training_manifest_exact_grid",set(zip(tr.model.str.lower(),tr.seed.astype(int)))==expected,sorted(set(zip(tr.model.str.lower(),tr.seed.astype(int))))); ck("same_train_hash_all_runs",tr.train_sha256.nunique()==1,tr.train_sha256.unique().tolist()); ck("same_config_hash_all_runs",tr.config_sha256.nunique()==1,tr.config_sha256.unique().tolist()); ck("loss_status_recorded",tr.loss_status.notna().all(),tr.loss_status.tolist())
        for _,r in tr.iterrows():
            mp=Path(r.model_file); sp=Path(r.synthetic_file); ck(f"model_file_{r.model}_{int(r.seed)}",mp.exists() and mp.stat().st_size>0,str(mp)); ck(f"model_hash_{r.model}_{int(r.seed)}",mp.exists() and sha256(mp)==r.model_sha256); ck(f"synthetic_hash_{r.model}_{int(r.seed)}",sp.exists() and sha256(sp)==r.synthetic_sha256)
    raw_scores=res/"raw"/"privacy_target_scores.csv.gz"; raw_preds=res/"raw"/"utility_holdout_predictions.csv.gz"; ck("privacy_target_scores_present",raw_scores.exists()); ck("utility_holdout_predictions_present",raw_preds.exists())
    required=["privacy_overall.csv","privacy_subgroups.csv","privacy_proxies.csv","utility_tstr.csv","summary_privacy_overall.csv","summary_privacy_subgroups.csv","summary_privacy_proxies.csv","summary_utility.csv","subgroup_omnibus_tests.csv","subgroup_pairwise_auc_tests.csv","model_level_target_permutation_tests.csv","evidence_manifest.json","attack_protocol.json","environment_manifest.json"]
    ck("all_required_results_present",all((res/x).exists() for x in required),[x for x in required if not (res/x).exists()])
    if (res/"privacy_overall.csv").exists():
        po=pd.read_csv(res/"privacy_overall.csv"); ck("privacy_overall_row_count",len(po)==2*len(seeds),len(po)); ck("privacy_overall_exact_grid",set(zip(po.model.str.lower(),po.seed.astype(int)))==expected,sorted(set(zip(po.model.str.lower(),po.seed.astype(int))))); ck("privacy_auc_bounds",finite_between(po.roc_auc,0,1)); ck("privacy_adv_bounds",finite_between(po.attack_advantage,0,1)); ck("privacy_tpr_bounds",finite_between(po.tpr_at_low_fpr,0,1))
    if (res/"privacy_subgroups.csv").exists():
        ps=pd.read_csv(res/"privacy_subgroups.csv"); exp=2*len(seeds)*(len(EDU_GROUPS)+len(INCOME_GROUPS)); ck("privacy_subgroup_row_count",len(ps)==exp,(len(ps),exp)); ck("privacy_subgroup_auc_bounds",finite_between(ps.roc_auc,0,1)); ok_groups=True
        for mdl in ["CTGAN","TVAE"]:
            for sd in seeds:
                for dim,groups in [("EDU_GROUP",EDU_GROUPS),("INCOME_GROUP",INCOME_GROUPS)]:
                    got=set(ps[(ps.model==mdl)&(ps.seed==sd)&(ps.dimension==dim)].group.astype(str)); ok_groups &= got==set(groups)
        ck("privacy_subgroup_complete_group_grid",ok_groups)
    if (res/"privacy_proxies.csv").exists():
        pp=pd.read_csv(res/"privacy_proxies.csv"); ck("privacy_proxy_row_count",len(pp)==2*len(seeds),len(pp)); ck("dcr_nonnegative",finite_between(pp.dcr_median,0,None)); ck("nndr_bounds",finite_between(pp.nndr_median,0,1+1e-8))
    if (res/"utility_tstr.csv").exists():
        u=pd.read_csv(res/"utility_tstr.csv"); ck("utility_row_count",len(u)==3*len(seeds)*2,len(u));
        for col in ["auroc","auprc","f1","balanced_accuracy"]: ck(f"utility_{col}_bounds",finite_between(u[col],0,1))
    if raw_scores.exists():
        sc=pd.read_csv(raw_scores); ck("target_score_models",set(sc.model.str.lower())=={"ctgan","tvae"},sorted(sc.model.unique())); ck("target_score_seeds",set(sc.seed.astype(int))==set(seeds),sorted(sc.seed.unique()));
        bad_targets=[]
        for (scope,dim),g in sc.groupby(["scope","dimension"]):
            counts=g.groupby("target_id").size(); expected_repeats=2*len(seeds);
            if not bool((counts==expected_repeats).all()): bad_targets.append({"scope":scope,"dimension":dim,"min":int(counts.min()),"max":int(counts.max()),"expected":expected_repeats})
        ck("fixed_targets_reused_across_models_seeds",not bad_targets,bad_targets)
    env=res/"environment_manifest.json"
    if env.exists():
        e=json.load(open(env)); ck("environment_has_software_versions",bool(e.get("packages")),e.get("packages")); ck("sdv_version_recorded",e.get("packages",{}).get("sdv") is not None,e.get("packages",{}).get("sdv")); current=package_versions(); critical=["pandas","numpy","scikit-learn","xgboost","sdv","sdmetrics","torch"]; mism={k:(e.get("packages",{}).get(k),current.get(k)) for k in critical if e.get("packages",{}).get(k)!=current.get(k)}; ck("environment_versions_match_validation",not mism,mism)
    ev=res/"evidence_manifest.json"
    if ev.exists():
        em=json.load(open(ev)); mism=[]
        for x in em.get("files",[]):
            p=res.parent/x["path"]
            if not p.exists() or sha256(p)!=x["sha256"]: mism.append(x["path"])
        ck("evidence_hashes_verify",not mism,mism)
    checks["software_versions_at_validation"]={"pass":True,"detail":package_versions()}; checks["PASS"]={"pass":not failures,"detail":{"failure_count":len(failures),"failures":failures}}
    out=res/"validation_report.json"; out.parent.mkdir(parents=True,exist_ok=True); json.dump(checks,open(out,"w"),indent=2,default=str,sort_keys=True); print(json.dumps(checks,indent=2,default=str))
    if failures: raise SystemExit(2)

if __name__=="__main__":
    ap=argparse.ArgumentParser(); ap.add_argument("--config",default="config.yaml"); main(ap.parse_args().config)
