from __future__ import annotations
import argparse, json, subprocess, sys, time
from pathlib import Path
import pandas as pd
from common import (BASE_COLS,CATEGORICAL_COLS,NUMERIC_COLS,load_config,resolve_path,read_csv_typed,
                    seed_everything,write_json,sha256,environment_manifest)

def build_metadata(df):
    from sdv.metadata import SingleTableMetadata
    md=SingleTableMetadata(); md.detect_from_dataframe(data=df)
    for c in NUMERIC_COLS: md.update_column(column_name=c,sdtype="numerical")
    for c in CATEGORICAL_COLS: md.update_column(column_name=c,sdtype="categorical")
    md.validate(); md.validate_data(data=df); return md

def set_model_seed(synth,seed):
    if hasattr(synth,"set_random_state"):
        synth.set_random_state(int(seed)); return True
    if hasattr(synth,"_model") and hasattr(synth._model,"set_random_state"):
        synth._model.set_random_state(int(seed)); return True
    return False

def verified_existing(run_json, train_hash, config_hash):
    if not run_json.exists(): return None
    try:
        rec=json.load(open(run_json,encoding="utf-8")); mp=Path(rec["model_file"]); sp=Path(rec["synthetic_file"])
        ok=(rec.get("train_sha256")==train_hash and rec.get("config_sha256")==config_hash and mp.exists() and sp.exists() and
            sha256(mp)==rec.get("model_sha256") and sha256(sp)==rec.get("synthetic_sha256"))
        return rec if ok else None
    except Exception:
        return None

def main(config_path):
    cfg=load_config(config_path); proc=resolve_path(cfg,"processed_dir"); models=resolve_path(cfg,"models_dir"); res=resolve_path(cfg,"results_dir")
    models.mkdir(parents=True,exist_ok=True); res.mkdir(parents=True,exist_ok=True); run_dir=res/"training_runs"; run_dir.mkdir(parents=True,exist_ok=True)
    member_path=proc/"02_member_train.csv"; full=read_csv_typed(member_path); train=full[BASE_COLS].copy()
    for c in CATEGORICAL_COLS: train[c]=train[c].fillna("NA").astype(str)
    md=build_metadata(train); md_path=models/"single_table_metadata.json"
    try: md.save_to_json(filepath=str(md_path),mode="overwrite")
    except TypeError: md.save_to_json(filepath=str(md_path))
    config_hash=sha256(Path(config_path)); train_hash=sha256(member_path)
    env=environment_manifest(); env["config_sha256"]=config_hash; env["member_train_sha256"]=train_hash; write_json(env,res/"environment_manifest.json")
    try: (res/"pip_freeze.txt").write_text(subprocess.check_output([sys.executable,"-m","pip","freeze"],text=True),encoding="utf-8")
    except Exception: pass
    from sdv.single_table import CTGANSynthesizer,TVAESynthesizer
    mc=cfg["models"]; recs=[]
    for seed in mc["seeds"]:
        for model_name,cls in [("CTGAN",CTGANSynthesizer),("TVAE",TVAESynthesizer)]:
            run_json=run_dir/f"{model_name.lower()}_seed{seed}.json"
            if bool(mc.get("resume_verified_runs",True)):
                old=verified_existing(run_json,train_hash,config_hash)
                if old is not None:
                    print(f"Verified existing {model_name} seed {seed}; skipping retraining.",flush=True); recs.append(old); continue
            seed_everything(int(seed),strict=bool(mc.get("strict_determinism",True)))
            kwargs=dict(epochs=int(mc["epochs"]),batch_size=int(mc["batch_size"]),enforce_min_max_values=True,enforce_rounding=True,verbose=bool(mc["verbose"]))
            used_cuda=bool(mc["cuda"])
            try: synth=cls(md,cuda=used_cuda,**kwargs)
            except TypeError: synth=cls(md,**kwargs); used_cuda=False
            random_state_applied=set_model_seed(synth,int(seed))
            t0=time.perf_counter(); synth.fit(train); fit_s=time.perf_counter()-t0
            t1=time.perf_counter(); syn=synth.sample(num_rows=int(mc["synthetic_rows"])); sample_s=time.perf_counter()-t1
            for c in CATEGORICAL_COLS: syn[c]=syn[c].astype("string").fillna("NA")
            syn=syn[BASE_COLS]
            out=proc/f"synthetic_{model_name.lower()}_seed{seed}.csv"; syn.to_csv(out,index=False)
            model_path=models/f"{model_name.lower()}_seed{seed}.pkl"; synth.save(filepath=str(model_path))
            loss_path=res/f"loss_{model_name.lower()}_seed{seed}.csv"; loss_status="not_available"
            try: synth.get_loss_values().to_csv(loss_path,index=False); loss_status="saved"
            except Exception as e: loss_status=f"unavailable:{type(e).__name__}"
            rec={"model":model_name,"seed":int(seed),"fit_seconds":fit_s,"sample_seconds":sample_s,"total_seconds":fit_s+sample_s,
                 "train_rows":len(train),"synthetic_rows":len(syn),"batch_size":int(mc["batch_size"]),"epochs":int(mc["epochs"]),
                 "cuda_requested":bool(mc["cuda"]),"cuda_used_constructor":used_cuda,"random_state_applied":bool(random_state_applied),
                 "train_sha256":train_hash,"config_sha256":config_hash,"metadata_sha256":sha256(md_path),"synthetic_sha256":sha256(out),"synthetic_bytes":out.stat().st_size,
                 "model_sha256":sha256(model_path),"model_bytes":model_path.stat().st_size,"loss_status":loss_status,
                 "loss_sha256":sha256(loss_path) if loss_path.exists() else None,"model_file":str(model_path.resolve()),"synthetic_file":str(out.resolve())}
            write_json(rec,run_json); recs.append(rec); print(json.dumps(rec,indent=2)); pd.DataFrame(recs).to_csv(res/"training_run_manifest.partial.csv",index=False)
    pd.DataFrame(recs).sort_values(["seed","model"]).to_csv(res/"training_run_manifest.csv",index=False)
    partial=res/"training_run_manifest.partial.csv"
    if partial.exists(): partial.unlink()

if __name__=="__main__":
    ap=argparse.ArgumentParser(); ap.add_argument("--config",default="config.yaml"); main(ap.parse_args().config)
