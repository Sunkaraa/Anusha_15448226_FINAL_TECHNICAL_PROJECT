from pathlib import Path
import zipfile
ROOT=Path(__file__).resolve().parent
OUT=ROOT/"deliverables"; OUT.mkdir(exist_ok=True)
FILES=[
 "results/environment_manifest.json","results/training_run_manifest.csv","results/attack_protocol.json",
 "results/privacy_overall.csv","results/privacy_subgroups.csv","results/privacy_proxies.csv","results/utility_tstr.csv",
 "results/summary_privacy_overall.csv","results/summary_privacy_subgroups.csv","results/summary_privacy_proxies.csv","results/summary_utility.csv",
 "results/model_level_target_permutation_tests.csv","results/subgroup_omnibus_tests.csv","results/subgroup_pairwise_auc_tests.csv",
 "results/subgroup_auc_disparity_by_seed.csv","results/validation_report.json",
 "data/processed/subgroup_thresholds.json","data/processed/subgroup_counts.csv","data/processed/data_quality_report.json","data/processed/preprocessing_manifest.json"
]
out=OUT/"Anusha_Lightweight_Evidence_Pack.zip"
with zipfile.ZipFile(out,"w",zipfile.ZIP_DEFLATED) as z:
    for rel in FILES:
        p=ROOT/rel
        if p.exists(): z.write(p,rel)
    for p in (ROOT/"figures").glob("*.png"):
        z.write(p,p.relative_to(ROOT))
print(out)
