from __future__ import annotations
import argparse,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
STEPS=["01_prepare_data.py","02_train_synth.py","03_privacy_audit.py","04_utility_eval.py","05_stats_evidence.py","06_validate_outputs.py"]

def run(script,config):
    print(f"\n=== {script} ===",flush=True); subprocess.run([sys.executable,str(ROOT/"src"/script),"--config",str(config)],check=True,cwd=ROOT)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--config",default="config.yaml"); ap.add_argument("--download",action="store_true",help="Download official ACS PUMS if missing"); args=ap.parse_args(); config=(ROOT/args.config).resolve() if not Path(args.config).is_absolute() else Path(args.config)
    raw=ROOT/"data/raw/csv_pus.zip"
    if args.download or not raw.exists(): run("00_download_data.py",config)
    for s in STEPS: run(s,config)
    print("\nCOMPLETE: real-data pipeline finished and validation passed.")
if __name__=="__main__": main()
