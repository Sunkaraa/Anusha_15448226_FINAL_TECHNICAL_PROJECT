import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT/"src"))
import numpy as np,pandas as pd
from common import weighted_quantile,add_education_group,add_income_group,stable_seed,normalize_categorical_codes

def test_weighted_quantile_monotone():
    q=weighted_quantile([0,10,20,30,40],[1,1,1,1,1],[.2,.4,.6,.8]); assert q==sorted(q)
def test_groups():
    df=pd.DataFrame({"SCHL":[1,16,18,21,24],"PINCP":[0,10,20,30,40]}); df=add_education_group(df); assert df.EDU_GROUP.notna().all(); df=add_income_group(df,[8,16,24,32]); assert df.INCOME_GROUP.astype(str).tolist()==["Q1","Q2","Q3","Q4","Q5"]
def test_stable_seed(): assert stable_seed(7005,"EDU_GROUP","Bachelor's")==stable_seed(7005,"EDU_GROUP","Bachelor's")
def test_occ_padding():
    d=normalize_categorical_codes(pd.DataFrame({"SCHL":["21"],"COW":["1"],"MAR":["1"],"OCCP":["10"]})); assert d.loc[0,"OCCP"]=="0010"
if __name__=="__main__":
    test_weighted_quantile_monotone(); test_groups(); test_stable_seed(); test_occ_padding(); print("core tests passed")
