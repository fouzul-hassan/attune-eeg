"""One entry point for Karpathy recipe steps 1-2 on KUL.

  1. (once) download the TRUST-TSE OSF release of KUL into <repo>/data/KUL (skips files already there)
  2. (Colab) copy the data to fast local disk, since random reads from Drive are slow
  3. run the steps:
       1   recipe/01_inspect_data.py     become one with the data
       2a  recipe/02_linear_baseline.py  linear decoder + shifted/zero-EEG controls
       2b  recipe/03_stage1_sanity.py    loss@init, batch-mixing test, overfit one batch
       3   recipe/04_margin_vs_error.py  go/no-go: confidence vs errors + listener-level risk control

Outputs go to <repo>/runs/recipe/<step>/ (inside Drive on Colab, so they persist).

Usage (from the repo root):
    python recipe/run_recipe.py                       # download if needed, run all steps
    python recipe/run_recipe.py --steps 1             # only step 1
    python recipe/run_recipe.py --local /content/data # copy data to VM disk first (Colab)
"""
import argparse
import json
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
OSF_NODE, OSF_VIEW = "8h3x5", "3e2dbf215eb547f7b2799e1c87588091"
API = f"https://api.osf.io/v2/nodes/{OSF_NODE}/files/osfstorage"


def osf_ls(path):
    with urllib.request.urlopen(f"{API}{path}?view_only={OSF_VIEW}&page%5Bsize%5D=100") as r:
        return json.load(r)["data"]


def download_kul(root: Path):
    """root = <repo>/data ; files land in root/KUL/{audio,EEG,metadata}/."""
    kul = next(x for x in osf_ls("/") if x["attributes"]["name"] == "KUL")
    files = [(f["attributes"]["materialized_path"], f["attributes"]["size"], f["links"]["download"])
             for sub in osf_ls(kul["attributes"]["path"])
             for f in osf_ls(sub["attributes"]["path"])]
    for mpath, size, url in files:
        dst = root / mpath.lstrip("/")
        if dst.exists() and dst.stat().st_size == size:
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        print(f"  downloading {mpath} ({size / 1e6:.0f} MB)", flush=True)
        tmp = dst.with_suffix(dst.suffix + ".part")
        for attempt in range(3):
            try:
                urllib.request.urlretrieve(url, tmp)
                break
            except Exception as e:  # network hiccup: retry
                print(f"    retry {attempt + 1}: {e}")
                time.sleep(5)
        tmp.replace(dst)
    bad = [m for m, s, _ in files if (root / m.lstrip("/")).stat().st_size != s]
    if bad:
        sys.exit(f"size mismatch after download: {bad}")
    print(f"  KUL ok: {len(files)} files")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(REPO / "data"), help="folder that holds KUL/")
    ap.add_argument("--runs", default=str(REPO / "runs" / "recipe"))
    ap.add_argument("--local", default=None, help="copy data here before running (e.g. /content/data)")
    ap.add_argument("--steps", default="1,2a,2b")
    ap.add_argument("--fold", default="cross_trial_4-1_5s.csv")
    ap.add_argument("--linear_fold", default="all", help="'all' = the 4 KUL folds")
    ap.add_argument("--overfit_steps", type=int, default=300)
    ap.add_argument("--no_download", action="store_true")
    a = ap.parse_args()

    data_root = Path(a.data)
    if not a.no_download:
        print("[data] checking KUL download")
        download_kul(data_root)
    kul = data_root / "KUL"
    if a.local:
        local = Path(a.local) / "KUL"
        # fast local SSD copy for random reads; skip files already copied this session
        n_copied = 0
        for src in kul.rglob("*"):
            if src.is_file():
                dst = local / src.relative_to(kul)
                if dst.exists() and dst.stat().st_size == src.stat().st_size:
                    continue
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
                n_copied += 1
        print(f"[data] local copy {local}: {n_copied} file(s) copied, rest already present")
        kul = local

    runs = Path(a.runs)
    py = sys.executable
    plan = {
        "1": [py, "recipe/01_inspect_data.py", "--data", str(kul), "--out", str(runs / "01_data")],
        "2a": [py, "recipe/02_linear_baseline.py", "--data", str(kul), "--fold", a.linear_fold,
               "--out", str(runs / "02_linear")],
        "2b": [py, "recipe/03_stage1_sanity.py", "--data", str(kul), "--fold", a.fold,
               "--out", str(runs / "03_stage1"), "--steps", str(a.overfit_steps)],
        "3": [py, "recipe/04_margin_vs_error.py", "--data", str(kul), "--out", str(runs / "04_gate")],
    }
    for step in [s.strip() for s in a.steps.split(",") if s.strip()]:
        print(f"\n{'=' * 70}\n[step {step}] {' '.join(plan[step][1:2])}\n{'=' * 70}", flush=True)
        t0 = time.time()
        r = subprocess.run(plan[step], cwd=REPO)
        print(f"[step {step}] exit {r.returncode} in {time.time() - t0:.0f}s", flush=True)
        if r.returncode != 0:
            sys.exit(r.returncode)
    print(f"\nall done. outputs in {runs}")


if __name__ == "__main__":
    main()
