"""Karpathy recipe, step 2: evaluation skeleton + dumb baselines.

Linear backward model (ridge, EEG lags 0-250 ms -> attended envelope), one decoder
per subject (known-subject setting, same as TRUST-TSE), trained on the train trials of
one fold, ridge penalty picked on the val trial, scored on the exact test windows of the
metadata CSV: correct if corr(env_hat, env_att) > corr(env_hat, env_ign).

Controls (must sit near 50%):
  shift  - EEG circularly shifted by >= 30 s at test time (breaks time-locking, keeps trial)
  zeros  - input-independent: EEG set to zero -> env_hat constant -> ties count as 0.5

Usage:
    python recipe/02_linear_baseline.py --data ../data/KUL --fold cross_trial_4-1_5s.csv
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import h5py
import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfiltfilt, hilbert, resample_poly
import sys as _sys
_sys.path.insert(0, str(Path(__file__).resolve().parent))
import tblog  # noqa: E402

FS = 64          # analysis rate (Hz)
LAGS = np.arange(0, int(0.25 * FS) + 1)  # 0..250 ms, EEG after audio
LAMBDAS = [10.0 ** k for k in range(-2, 5)]


def bandpass(x, fs, lo=1.0, hi=8.0):
    return sosfiltfilt(butter(4, [lo, hi], btype="band", fs=fs, output="sos"), x, axis=0)


def envelope(wav, cache):
    if wav not in cache:
        y, sr = sf.read(wav, dtype="float32")
        e = np.abs(hilbert(y)) ** 0.6
        e = resample_poly(e, FS, sr)
        e = bandpass(e, FS)
        cache[wav] = (e - e.mean()) / e.std()
    return cache[wav]


def eeg_trial(h5, s, t, eeg_sr, cache):
    k = (s, t)
    if k not in cache:
        x = h5[f"S{s}"][f"Tra{t}"][()].astype(np.float64)
        x = resample_poly(x, FS, eeg_sr, axis=0)
        x = bandpass(x, FS)
        cache[k] = (x - x.mean(0)) / (x.std(0) + 1e-9)
    return cache[k]


def lagged(x):
    """x: (T, C) -> (T, C*len(LAGS)); row t holds EEG at t+lag (EEG follows audio)."""
    T, C = x.shape
    out = np.zeros((T, C * len(LAGS)))
    for i, L in enumerate(LAGS):
        out[: T - L, i * C:(i + 1) * C] = x[L:]
    return out


def corr(a, b):
    a = a - a.mean(); b = b - b.mean()
    return float((a * b).sum() / (np.sqrt((a * a).sum() * (b * b).sum()) + 1e-12))


def main():
    import sys
    if "--fold" in sys.argv and sys.argv[sys.argv.index("--fold") + 1] == "all":
        i = sys.argv.index("--fold") + 1
        data = Path(sys.argv[sys.argv.index("--data") + 1]) if "--data" in sys.argv else Path("../data/KUL")
        folds = sorted(f.name for f in (data / "metadata").glob("*.csv"))
        accs = []
        for f in folds:
            sys.argv[i] = f
            print(f"\n##### {f}")
            accs.append(run())
        print("\nALL FOLDS test acc:", [round(x, 1) for x in accs], f"mean {np.mean(accs):.1f} std {np.std(accs):.1f}")
        return
    run()


def run():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="../data/KUL")
    ap.add_argument("--fold", default="cross_trial_4-1_5s.csv")
    ap.add_argument("--eeg_sr", type=int, default=128)
    ap.add_argument("--out", default="runs/recipe/02_linear")
    ap.add_argument("--seed", type=int, default=777)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    data, out = Path(a.data), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tb = tblog.writer(out, Path(a.fold).stem)

    rows = [l.split(",") for l in (data / "metadata" / a.fold).read_text().splitlines()]
    # trial table and window lists per (partition, subject)
    trials = {}
    wins = defaultdict(list)
    for r in rows:
        part, s, t, att, ast, _, ign, ist, snr, L = r
        trials[(s, t)] = (part, att, ign)
        wins[(part, s)].append((t, float(ast), float(ist), float(L)))

    h5 = h5py.File(data / "EEG" / "eeg.h5", "r")
    ecache, acache = {}, {}
    subjects = sorted({s for (_, s) in wins}, key=int)
    results = {}

    def score(w, part, s, mode="real"):
        correct = []
        for t, ast, ist, L in wins[(part, s)]:
            _, att, ign = trials[(s, t)]
            x = eeg_trial(h5, s, t, a.eeg_sr, ecache)
            if mode == "shift":
                x = np.roll(x, int(rng.integers(30 * FS, len(x) - 30 * FS)), axis=0)
            if mode == "zeros":
                x = np.zeros_like(x)
            i0, n = int(ast * FS), int(L * FS)
            xh = lagged(x[i0:i0 + n + LAGS[-1]])[:n]
            ehat = xh @ w
            ea = envelope(data / "audio" / att, acache)[int(ast * FS):int(ast * FS) + n]
            ei = envelope(data / "audio" / ign, acache)[int(ist * FS):int(ist * FS) + n]
            ra, ri = corr(ehat, ea), corr(ehat, ei)
            correct.append(0.5 if np.isclose(ra, ri) else float(ra > ri))
        return float(np.mean(correct)) * 100 if correct else float("nan")

    for s in subjects:
        # covariance accumulation over this subject's train trials (whole trials)
        XtX, Xty = 0, 0
        for (ss, t), (part, att, ign) in trials.items():
            if ss != s or part != "train":
                continue
            x = eeg_trial(h5, s, t, a.eeg_sr, ecache)
            e = envelope(data / "audio" / att, acache)
            n = min(len(x), len(e))
            X = lagged(x[:n])
            XtX = XtX + X.T @ X
            Xty = Xty + X.T @ e[:n]
        D = XtX.shape[0]
        sc = np.trace(XtX) / D
        best = None
        for lam in LAMBDAS:
            w = np.linalg.solve(XtX + lam * sc * np.eye(D), Xty)
            v = score(w, "val", s)
            if best is None or v > best[1]:
                best = (lam, v, w)
        lam, vacc, w = best
        res = dict(lam=lam, val=vacc, test=score(w, "test", s),
                   test_shift=score(w, "test", s, "shift"),
                   test_zeros=score(w, "test", s, "zeros"))
        results[s] = res
        for k in ("val", "test", "test_shift", "test_zeros"):
            tb.add_scalar(f"linear/{k}_by_subject", res[k], int(s))
        tb.add_scalar("linear/log10_lambda_by_subject", float(np.log10(lam)), int(s))
        print(f"S{s:>2}: lam {lam:g} val {vacc:5.1f}  test {res['test']:5.1f}  "
              f"shift {res['test_shift']:5.1f}  zeros {res['test_zeros']:5.1f}", flush=True)

    keys = ["val", "test", "test_shift", "test_zeros"]
    summ = {k: (float(np.mean([r[k] for r in results.values()])),
                float(np.std([r[k] for r in results.values()]))) for k in keys}
    print("\nMEAN over subjects (std):")
    for k, (m, sd) in summ.items():
        print(f"  {k:11s} {m:5.1f} ({sd:.1f})")
    json.dump(dict(fold=a.fold, per_subject=results, summary=summ), open(out / f"{a.fold}.json", "w"), indent=1)
    for k, (m, sd) in summ.items():
        tb.add_scalar(f"linear/mean_{k}", m); tb.add_scalar(f"linear/std_{k}", sd)
    tb.add_hparams({"fold": a.fold, "fs": FS, "max_lag_ms": int(LAGS[-1] * 1000 / FS)},
                   {f"hparam/{k}": m for k, (m, _) in summ.items()}, run_name=".")
    tb.close()
    return summ["test"][0]


if __name__ == "__main__":
    main()
