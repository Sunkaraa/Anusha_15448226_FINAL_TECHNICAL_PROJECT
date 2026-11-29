from __future__ import annotations
import hashlib, json, os, platform, random, subprocess, sys
from pathlib import Path
import numpy as np
import pandas as pd
import yaml

BASE_COLS = ["AGEP", "SCHL", "COW", "MAR", "OCCP", "WKHP", "PINCP"]
SUPPORT_COLS = ["PWGTP", "ADJINC"]
NUMERIC_COLS = ["AGEP", "WKHP", "PINCP"]
CATEGORICAL_COLS = ["SCHL", "COW", "MAR", "OCCP"]
ALL_REQUIRED_SOURCE_COLS = BASE_COLS + SUPPORT_COLS
EDU_GROUPS = ["Below high school", "High school / GED", "Some college / associate", "Bachelor's", "Postgraduate / professional"]
INCOME_GROUPS = ["Q1", "Q2", "Q3", "Q4", "Q5"]

def load_config(path: str | Path = "config.yaml") -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

def project_root() -> Path:
    return Path(__file__).resolve().parents[1]

def resolve_path(cfg: dict, key: str) -> Path:
    p = Path(cfg["paths"][key])
    return p if p.is_absolute() else project_root() / p

def stable_seed(*parts, modulus: int = 2**32 - 1) -> int:
    payload = "|".join(str(x) for x in parts).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big") % modulus

def seed_everything(seed: int, strict: bool = True) -> None:
    os.environ["PYTHONHASHSEED"] = str(int(seed))
    if strict:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(int(seed))
    np.random.seed(int(seed))
    try:
        import torch
        torch.manual_seed(int(seed))
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(int(seed))
        if strict:
            try:
                torch.use_deterministic_algorithms(True, warn_only=True)
            except Exception:
                pass
            if hasattr(torch.backends, "cudnn"):
                torch.backends.cudnn.deterministic = True
                torch.backends.cudnn.benchmark = False
    except Exception:
        pass

def sha256(path: Path, block: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(block), b""):
            h.update(b)
    return h.hexdigest()

def write_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=str, sort_keys=True)

def read_csv_typed(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={c: "string" for c in CATEGORICAL_COLS}, low_memory=False, keep_default_na=False)
    for c in NUMERIC_COLS + ["PWGTP", "ADJINC", "ROW_ID"]:
        if c in df:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    for c in CATEGORICAL_COLS + ["EDU_GROUP", "INCOME_GROUP"]:
        if c in df:
            df[c] = df[c].astype("string").replace({"": pd.NA, "nan": pd.NA, "<NA>": pd.NA})
            if c in CATEGORICAL_COLS:
                df[c] = df[c].fillna("NA")
    return df

def normalize_categorical_codes(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for c in CATEGORICAL_COLS:
        if c in df:
            s = df[c].astype("string").str.strip()
            s = s.mask(s.isna() | (s == "") | (s.str.lower() == "nan"), "NA")
            if c == "OCCP":
                mask = s.str.fullmatch(r"\d{1,4}", na=False)
                s.loc[mask] = s.loc[mask].str.zfill(4)
            df[c] = s.astype("string")
    return df

def weighted_quantile(values, weights, quantiles):
    v = np.asarray(values, dtype=float)
    w = np.asarray(weights, dtype=float)
    q = np.asarray(quantiles, dtype=float)
    mask = np.isfinite(v) & np.isfinite(w) & (w > 0)
    v, w = v[mask], w[mask]
    if len(v) == 0:
        raise ValueError("No finite values with positive weights")
    order = np.argsort(v, kind="mergesort")
    v, w = v[order], w[order]
    cw = np.cumsum(w)
    cdf = (cw - 0.5 * w) / cw[-1]
    return np.interp(q, cdf, v).tolist()

def add_education_group(df: pd.DataFrame) -> pd.DataFrame:
    x = pd.to_numeric(df["SCHL"], errors="coerce")
    out = pd.Series(pd.NA, index=df.index, dtype="string")
    out[(x >= 1) & (x <= 15)] = EDU_GROUPS[0]
    out[x.isin([16, 17])] = EDU_GROUPS[1]
    out[x.isin([18, 19, 20])] = EDU_GROUPS[2]
    out[x == 21] = EDU_GROUPS[3]
    out[x.isin([22, 23, 24])] = EDU_GROUPS[4]
    df = df.copy(); df["EDU_GROUP"] = out
    return df

def add_income_group(df: pd.DataFrame, cuts: list[float]) -> pd.DataFrame:
    if len(cuts) != 4 or any(not np.isfinite(c) for c in cuts):
        raise ValueError("Income cuts must contain four finite thresholds")
    if list(cuts) != sorted(cuts):
        raise ValueError("Income cuts must be nondecreasing")
    df = df.copy()
    df["INCOME_GROUP"] = pd.cut(
        pd.to_numeric(df["PINCP"], errors="coerce"),
        bins=[-np.inf, *cuts, np.inf], labels=INCOME_GROUPS,
        include_lowest=True, ordered=True
    ).astype("string")
    return df

def package_versions(names=None):
    if names is None:
        names = ["pandas", "numpy", "scipy", "scikit-learn", "xgboost", "matplotlib", "PyYAML", "joblib", "requests", "sdv", "sdmetrics", "torch"]
    from importlib.metadata import version, PackageNotFoundError
    out = {}
    for name in names:
        try: out[name] = version(name)
        except PackageNotFoundError: out[name] = None
    return out

def environment_manifest() -> dict:
    env = {
        "python": sys.version,
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "packages": package_versions(),
    }
    try:
        import torch
        env["torch_cuda_available"] = bool(torch.cuda.is_available())
        env["torch_cuda_version"] = getattr(torch.version, "cuda", None)
        env["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except Exception:
        env["torch_cuda_available"] = False
        env["torch_cuda_version"] = None
        env["gpu"] = None
    try:
        env["git_commit"] = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=project_root(), text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        env["git_commit"] = None
    return env
