from __future__ import annotations
import argparse
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score,average_precision_score,f1_score,balanced_accuracy_score
from xgboost import XGBClassifier
from common import load_config,resolve_path,read_csv_typed,stable_seed

PRED_NUM=["AGEP","WKHP"]; PRED_CAT=["SCHL","COW","MAR","OCCP"]; PRED=PRED_NUM+PRED_CAT

def preprocessor():
    return ColumnTransformer([("num",Pipeline([("imp",SimpleImputer(strategy="median")),("sc",StandardScaler())]),PRED_NUM),("cat",Pipeline([("imp",SimpleImputer(strategy="most_frequent")),("oh",OneHotEncoder(handle_unknown="ignore",min_frequency=5))]),PRED_CAT)])

def evaluate(model,Xtr,ytr,Xte,yte):
    pipe=Pipeline([("pre",preprocessor()),("model",model)]); pipe.fit(Xtr,ytr); p=pipe.predict_proba(Xte)[:,1]; pred=(p>=.5).astype(int)
    return {"metrics":{"auroc":roc_auc_score(yte,p),"auprc":average_precision_score(yte,p),"f1":f1_score(yte,pred,zero_division=0),"balanced_accuracy":balanced_accuracy_score(yte,pred)},"prob":p}

def models(cfg,seed):
    nj=int(cfg["utility"].get("strict_n_jobs",1))
    return {"LogisticRegression":LogisticRegression(max_iter=int(cfg["utility"]["logistic_max_iter"]),solver="saga",random_state=int(seed)),"XGBoost":XGBClassifier(n_estimators=int(cfg["utility"]["xgb_n_estimators"]),max_depth=int(cfg["utility"]["xgb_max_depth"]),learning_rate=float(cfg["utility"]["xgb_learning_rate"]),subsample=float(cfg["utility"]["xgb_subsample"]),colsample_bytree=float(cfg["utility"]["xgb_colsample_bytree"]),eval_metric="logloss",tree_method="hist",n_jobs=nj,random_state=int(seed),verbosity=0)}

def main(config_path):
    cfg=load_config(config_path); proc=resolve_path(cfg,"processed_dir"); res=resolve_path(cfg,"results_dir"); (res/"raw").mkdir(parents=True,exist_ok=True)
    member=read_csv_typed(proc/"02_member_train.csv"); hold=read_csv_typed(proc/"04_utility_holdout.csv")
    import json
    with open(proc/"subgroup_thresholds.json") as f: thr=json.load(f)
    income_threshold=float(thr["income_weighted_median"]); y_hold=(hold["PINCP"].astype(float)>income_threshold).astype(int); y_real=(member["PINCP"].astype(float)>income_threshold).astype(int)
    rows=[]; preds=[]
    for seed in cfg["models"]["seeds"]:
        for mname,mdl in models(cfg,seed).items():
            ev=evaluate(mdl,member[PRED],y_real,hold[PRED],y_hold); rows.append({"generator":"REAL_BASELINE","seed":int(seed),"utility_model":mname,"income_threshold":income_threshold,**ev["metrics"]})
            preds.extend({"row_id":int(rid),"y":int(y),"generator":"REAL_BASELINE","seed":int(seed),"utility_model":mname,"prob":float(p)} for rid,y,p in zip(hold["ROW_ID"],y_hold,ev["prob"]))
        for gen in ["ctgan","tvae"]:
            syn=read_csv_typed(proc/f"synthetic_{gen}_seed{seed}.csv"); y_syn=(syn["PINCP"].astype(float)>income_threshold).astype(int)
            for mname,mdl in models(cfg,seed).items():
                ev=evaluate(mdl,syn[PRED],y_syn,hold[PRED],y_hold); rows.append({"generator":gen.upper(),"seed":int(seed),"utility_model":mname,"income_threshold":income_threshold,**ev["metrics"]})
                preds.extend({"row_id":int(rid),"y":int(y),"generator":gen.upper(),"seed":int(seed),"utility_model":mname,"prob":float(p)} for rid,y,p in zip(hold["ROW_ID"],y_hold,ev["prob"]))
    pd.DataFrame(rows).to_csv(res/"utility_tstr.csv",index=False); pd.DataFrame(preds).to_csv(res/"raw"/"utility_holdout_predictions.csv.gz",index=False,compression="gzip")

if __name__=="__main__":
    ap=argparse.ArgumentParser(); ap.add_argument("--config",default="config.yaml"); main(ap.parse_args().config)
