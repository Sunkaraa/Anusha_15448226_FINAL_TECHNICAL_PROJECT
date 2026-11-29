from __future__ import annotations
import argparse, json, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from common import (ALL_REQUIRED_SOURCE_COLS, CATEGORICAL_COLS, EDU_GROUPS, INCOME_GROUPS,
                    load_config, resolve_path, weighted_quantile, add_education_group,
                    add_income_group, normalize_categorical_codes, write_json, sha256)

USECOLS = ALL_REQUIRED_SOURCE_COLS

def splitmix64(x: np.ndarray, seed: int) -> np.ndarray:
    with np.errstate(over="ignore"):
        z = x.astype(np.uint64) + np.uint64(seed) + np.uint64(0x9E3779B97F4A7C15)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        return z ^ (z >> np.uint64(31))

def candidate_merge(best, chunk, n):
    combined = chunk if best is None else pd.concat([best, chunk], ignore_index=True)
    if len(combined) <= n: return combined
    idx = np.argpartition(combined["_HASH"].to_numpy(dtype=np.uint64), n-1)[:n]
    return combined.iloc[idx].copy()

def source_person_members(z: zipfile.ZipFile):
    members=[m for m in z.namelist() if m.lower().endswith('.csv') and Path(m).name.lower().startswith('psam_pus')]
    if not members:
        members=[m for m in z.namelist() if m.lower().endswith('.csv') and 'psam_p' in Path(m).name.lower()]
    if not members: raise ValueError("No person CSV member detected in source ZIP")
    return sorted(members)

def validate_header(z, member):
    with z.open(member) as fh:
        header=pd.read_csv(fh,nrows=0).columns.tolist()
    missing=sorted(set(USECOLS)-set(header))
    if missing: raise ValueError(f"{member}: missing required columns {missing}")
    return header

def apply_income_adjustment(chunk, divisor, decimals):
    raw=pd.to_numeric(chunk["PINCP"],errors="coerce")
    adj=pd.to_numeric(chunk["ADJINC"],errors="coerce")
    factor=adj/float(divisor)
    adjusted=(raw*factor).round(int(decimals))
    chunk=chunk.copy(); chunk["PINCP"]=adjusted
    return chunk, raw, factor

def validate_source_values(chunk, raw_income, factor):
    problems={}
    def bad(name, mask):
        n=int(mask.fillna(False).sum())
        if n: problems[name]=n
    age=pd.to_numeric(chunk["AGEP"],errors="coerce")
    schl=pd.to_numeric(chunk["SCHL"],errors="coerce")
    cow=chunk["COW"].astype("string").str.strip()
    mar=chunk["MAR"].astype("string").str.strip()
    occ=chunk["OCCP"].astype("string").str.strip()
    wkhp=pd.to_numeric(chunk["WKHP"],errors="coerce")
    pw=pd.to_numeric(chunk["PWGTP"],errors="coerce")
    adj=pd.to_numeric(chunk["ADJINC"],errors="coerce")
    bad("AGEP_outside_dictionary", age.notna() & ~age.between(0,99))
    bad("SCHL_invalid", schl.notna() & ~schl.between(1,24))
    bad("COW_invalid", cow.notna() & (cow!="") & ~cow.isin([str(i) for i in range(1,10)]))
    bad("MAR_invalid", mar.notna() & (mar!="") & ~mar.isin([str(i) for i in range(1,6)]))
    bad("OCCP_invalid_format", occ.notna() & (occ!="") & ~occ.str.fullmatch(r"\d{1,4}",na=False))
    bad("WKHP_invalid", wkhp.notna() & ~wkhp.between(1,99))
    bad("PINCP_raw_invalid", raw_income.notna() & ~raw_income.between(-19998,4209995))
    bad("PWGTP_invalid", pw.notna() & ~pw.between(1,9999))
    bad("ADJINC_invalid", adj.notna() & ((adj<=0) | ~np.isfinite(factor)))
    if problems: raise ValueError(f"Source data dictionary validation failed: {problems}")

def load_uniform_pool(zip_path, pool_size, seed, age_min, age_max, chunksize, divisor, decimals):
    if not zip_path.exists(): raise FileNotFoundError(f"Missing {zip_path}; run 00_download_data.py")
    best=None; eligible_seen=0; source_rows=0; files_used=[]; adj_values=set(); source_headers={}
    with zipfile.ZipFile(zip_path) as z:
        bad=z.testzip()
        if bad is not None: raise IOError(f"ZIP CRC failure: {bad}")
        members=source_person_members(z)
        for member in members:
            source_headers[member]=validate_header(z,member); files_used.append(member)
            with z.open(member) as fh:
                for chunk in pd.read_csv(fh,usecols=USECOLS,chunksize=int(chunksize),dtype={c:"string" for c in CATEGORICAL_COLS},low_memory=False):
                    source_rows += len(chunk)
                    for c in ["AGEP","WKHP","PINCP","PWGTP","ADJINC"]: chunk[c]=pd.to_numeric(chunk[c],errors="coerce")
                    chunk, raw_income, factor=apply_income_adjustment(chunk,divisor,decimals)
                    validate_source_values(chunk,raw_income,factor)
                    adj_values.update(pd.to_numeric(chunk["ADJINC"],errors="coerce").dropna().astype(int).unique().tolist())
                    schl_num=pd.to_numeric(chunk["SCHL"],errors="coerce")
                    eligible=(chunk["AGEP"].between(age_min,age_max,inclusive="both") &
                              schl_num.between(1,24,inclusive="both") & chunk["PINCP"].notna() &
                              chunk["PWGTP"].notna() & (chunk["PWGTP"]>0))
                    c=chunk.loc[eligible,USECOLS].copy()
                    if c.empty: continue
                    start=eligible_seen; eligible_seen += len(c)
                    c["ROW_ID"]=np.arange(start,eligible_seen,dtype=np.int64)
                    c["_HASH"]=splitmix64(c["ROW_ID"].to_numpy(np.uint64),seed)
                    if len(c)>pool_size:
                        idx=np.argpartition(c["_HASH"].to_numpy(np.uint64),pool_size-1)[:pool_size]; c=c.iloc[idx].copy()
                    best=candidate_merge(best,c,pool_size)
    if best is None or len(best)<pool_size: raise ValueError(f"Only {0 if best is None else len(best)} eligible records; need {pool_size}")
    best=best.sort_values("_HASH",kind="mergesort").head(pool_size).drop(columns="_HASH").reset_index(drop=True)
    best=normalize_categorical_codes(best)
    meta={"source_rows_scanned":source_rows,"eligible_rows_seen":eligible_seen,"selected_pool_rows":len(best),
          "zip_members_used":files_used,"source_headers":source_headers,"adjninc_values_observed":sorted(adj_values),
          "pincp_adjustment":"PINCP_adjusted = PINCP_raw * (ADJINC / 1,000,000)","pincp_adjustment_applied":True}
    return best,meta

def validate_analytical(df, age_min, age_max):
    errors=[]
    age=pd.to_numeric(df["AGEP"],errors="coerce")
    if not age.between(age_min,age_max).all(): errors.append("AGEP outside study range")
    if not pd.to_numeric(df["SCHL"],errors="coerce").between(1,24).all(): errors.append("SCHL outside 1-24")
    if not df["MAR"].astype(str).isin([str(i) for i in range(1,6)]).all(): errors.append("MAR invalid")
    cow=df["COW"].astype(str); valid_cow=cow.eq("NA")|cow.isin([str(i) for i in range(1,10)])
    if not valid_cow.all(): errors.append("COW invalid")
    occ=df["OCCP"].astype(str); valid_occ=occ.eq("NA")|occ.str.fullmatch(r"\d{4}",na=False)
    if not valid_occ.all(): errors.append("OCCP invalid")
    wk=pd.to_numeric(df["WKHP"],errors="coerce"); valid_wk=wk.isna()|wk.between(1,99)
    if not valid_wk.all(): errors.append("WKHP invalid")
    if not np.isfinite(pd.to_numeric(df["PINCP"],errors="coerce")).all(): errors.append("PINCP non-finite")
    if not pd.to_numeric(df["PWGTP"],errors="coerce").between(1,9999).all(): errors.append("PWGTP invalid")
    if errors: raise AssertionError(errors)

def main(config_path):
    cfg=load_config(config_path); raw_zip=resolve_path(cfg,"raw_zip"); out=resolve_path(cfg,"processed_dir"); out.mkdir(parents=True,exist_ok=True)
    s=cfg["sampling"]; p=cfg["preprocessing"]; need=int(s["member_size"]+s["nonmember_size"]+s["holdout_size"])
    if int(s["pool_size"])<need: raise ValueError("pool_size must be >= split total")
    pool,scan=load_uniform_pool(raw_zip,int(s["pool_size"]),int(s["sample_seed"]),int(p["age_min"]),int(p["age_max"]),int(p["chunksize"]),float(p["income_adjustment_divisor"]),int(p["income_round_decimals"]))
    validate_analytical(pool,int(p["age_min"]),int(p["age_max"]))
    pool=add_education_group(pool); cuts=weighted_quantile(pool["PINCP"],pool["PWGTP"],[.2,.4,.6,.8]); med=weighted_quantile(pool["PINCP"],pool["PWGTP"],[.5])[0]; pool=add_income_group(pool,cuts)
    if pool[["EDU_GROUP","INCOME_GROUP"]].isna().any().any(): raise AssertionError("Subgroup derivation produced missing values")
    rng=np.random.default_rng(int(s["split_seed"])); order=rng.permutation(len(pool))[:need]
    a=int(s["member_size"]); b=a+int(s["nonmember_size"])
    member=pool.iloc[order[:a]].copy().reset_index(drop=True); nonmember=pool.iloc[order[a:b]].copy().reset_index(drop=True); holdout=pool.iloc[order[b:need]].copy().reset_index(drop=True)
    ids=[set(x["ROW_ID"].astype(int)) for x in [member,nonmember,holdout]]
    if not (ids[0].isdisjoint(ids[1]) and ids[0].isdisjoint(ids[2]) and ids[1].isdisjoint(ids[2])): raise AssertionError("ROW_ID leakage across splits")
    paths={"working_pool":out/"01_real_working_pool.csv","member":out/"02_member_train.csv","nonmember":out/"03_nonmember_audit.csv","holdout":out/"04_utility_holdout.csv"}
    for k,df in [("working_pool",pool),("member",member),("nonmember",nonmember),("holdout",holdout)]: df.to_csv(paths[k],index=False)
    thresholds={"education_groups":{"Below high school":"SCHL 01-15","High school / GED":"SCHL 16-17","Some college / associate":"SCHL 18-20","Bachelor's":"SCHL 21","Postgraduate / professional":"SCHL 22-24"},
                "income_weighted_quintile_cuts":cuts,"income_weighted_median":med,"income_variable":"PINCP_adjusted_2024_dollars","weight_variable":"PWGTP","threshold_source":"01_real_working_pool.csv","thresholds_frozen_before_synthesis":True}
    write_json(thresholds,out/"subgroup_thresholds.json")
    counts=[]
    for name,df in [("working_pool",pool),("member",member),("nonmember",nonmember),("holdout",holdout)]:
        for dim,groups in [("EDU_GROUP",EDU_GROUPS),("INCOME_GROUP",INCOME_GROUPS)]:
            for g in groups: counts.append({"split":name,"dimension":dim,"group":g,"n":int((df[dim].astype(str)==g).sum())})
    counts_df=pd.DataFrame(counts); counts_df.to_csv(out/"subgroup_counts.csv",index=False)
    min_required=int(s["min_required_subgroup_per_class"])
    audit_counts=counts_df[counts_df["split"].isin(["member","nonmember"])]
    if (audit_counts["n"]<min_required).any():
        bad=audit_counts[audit_counts["n"]<min_required].to_dict("records"); raise AssertionError(f"Subgroup counts below required audit size: {bad}")
    dq={"rows":{k:int(sum(1 for _ in open(v,encoding='utf-8'))-1) for k,v in paths.items()},"subgroup_minimum_required":min_required,"subgroup_counts":counts,"validation":"PASS"}
    write_json(dq,out/"data_quality_report.json")
    manifest={"raw_zip_sha256":sha256(raw_zip),"raw_zip_bytes":raw_zip.stat().st_size,**scan,"sample_seed":int(s["sample_seed"]),"split_seed":int(s["split_seed"]),"files":{k:{"path":str(v),"sha256":sha256(v),"bytes":v.stat().st_size} for k,v in paths.items()},"thresholds":thresholds,"data_quality_sha256":sha256(out/"data_quality_report.json")}
    write_json(manifest,out/"preprocessing_manifest.json"); print(json.dumps(manifest,indent=2)[:8000])

if __name__=="__main__":
    ap=argparse.ArgumentParser(); ap.add_argument("--config",default="config.yaml"); main(ap.parse_args().config)
