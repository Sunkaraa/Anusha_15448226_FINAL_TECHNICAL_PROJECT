from __future__ import annotations
import argparse, datetime as dt, json, os, time, zipfile
from pathlib import Path
import requests
from common import load_config, resolve_path, sha256, write_json

def download(url: str, target: Path, min_bytes: int, expected_sha256: str | None = None, chunk_size=8*1024*1024):
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_suffix(target.suffix + ".part")
    headers = {"User-Agent": "Anusha-ACS-PUMS-Research/1.0"}
    mode = "wb"; existing = 0
    if part.exists():
        existing = part.stat().st_size
        headers["Range"] = f"bytes={existing}-"
        mode = "ab"
    with requests.get(url, stream=True, timeout=(30, 120), headers=headers, allow_redirects=True) as r:
        if existing and r.status_code != 206:
            existing = 0; mode = "wb"
        r.raise_for_status()
        expected_total = None
        if r.headers.get("Content-Range"):
            expected_total = int(r.headers["Content-Range"].split("/")[-1])
        elif r.headers.get("Content-Length"):
            expected_total = existing + int(r.headers["Content-Length"])
        t0=time.time(); written=existing
        with open(part, mode) as f:
            for block in r.iter_content(chunk_size=chunk_size):
                if block:
                    f.write(block); written += len(block)
                    if written % (128*1024*1024) < chunk_size:
                        print(f"Downloaded {written/1024/1024:.1f} MiB", flush=True)
        if expected_total is not None and written != expected_total:
            raise IOError(f"Download size mismatch: {written} != {expected_total}")
    os.replace(part, target)
    if target.stat().st_size < min_bytes:
        raise IOError(f"File unexpectedly small: {target.stat().st_size} bytes")
    digest=sha256(target)
    if expected_sha256 and digest.lower()!=expected_sha256.lower():
        raise IOError(f"SHA-256 mismatch: observed={digest}, expected={expected_sha256}")
    with zipfile.ZipFile(target) as z:
        bad=z.testzip()
        if bad is not None: raise IOError(f"ZIP CRC failure in member: {bad}")
        names=z.namelist()
        person=[n for n in names if n.lower().endswith('.csv') and Path(n).name.lower().startswith('psam_pus')]
        if not person:
            raise IOError("ZIP is valid but no national PSAM_PUS*.csv person file was found")
    return {"url":url,"path":str(target),"bytes":target.stat().st_size,"sha256":digest,
            "expected_sha256":expected_sha256,"zip_crc_ok":True,"zip_members":names,
            "person_members":person,"completed_utc":dt.datetime.now(dt.timezone.utc).isoformat(),
            "elapsed_seconds":time.time()-t0}

def main(config_path):
    cfg=load_config(config_path); src=cfg["source"]; target=resolve_path(cfg,"raw_zip")
    if target.exists() and target.stat().st_size >= int(src.get("expected_min_bytes",1)):
        try:
            with zipfile.ZipFile(target) as z:
                bad=z.testzip(); names=z.namelist(); person=[n for n in names if n.lower().endswith('.csv') and Path(n).name.lower().startswith('psam_pus')]
            if bad is None and person:
                rec={"url":src["url"],"path":str(target),"bytes":target.stat().st_size,"sha256":sha256(target),"expected_sha256":src.get("expected_sha256"),"zip_crc_ok":True,"zip_members":names,"person_members":person,"reused_existing_file":True,"completed_utc":dt.datetime.now(dt.timezone.utc).isoformat()}
                if src.get("expected_sha256") and rec["sha256"].lower()!=src["expected_sha256"].lower(): raise IOError("Existing file SHA-256 mismatch")
                write_json(rec,target.parent/"source_download_manifest.json"); print(json.dumps(rec,indent=2)); return
        except Exception:
            pass
    rec=download(src["url"],target,int(src.get("expected_min_bytes",1)),src.get("expected_sha256"))
    write_json(rec,target.parent/"source_download_manifest.json")
    print(json.dumps(rec,indent=2))

if __name__=="__main__":
    ap=argparse.ArgumentParser(); ap.add_argument("--config",default="config.yaml"); main(ap.parse_args().config)
