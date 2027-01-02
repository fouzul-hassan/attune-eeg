"""Stop 3, go/no-go gate: does decoder confidence predict its errors, and can a
listener-level risk control act often enough at a useful bound?

Uses the linear backward decoder of step 2a (same features, same per-subject ridge
fit on train trials, penalty picked on the val trial), on all 4 KUL folds.

  A. Accuracy vs confidence: margin m = r(env_hat, att) - r(env_hat, ign) on sliding
     test windows (W = 1, 2, 5, 10 s, hop 1 s). Accuracy per |m| decile, and AUROC of
     |m| for "decision is correct". GO needs accuracy to rise with |m| (AUROC > 0.5).
  B. Evidence accumulation: 1-s margins summed with forgetting, S(t) = g*S(t-1) + m(t).
     Same analysis on |S| for g in {0.8, 0.9, 0.95}.
  C. Conformal risk control (CRC), listener = unit. Act when |score| >= lam; a
     listener's loss = fraction of time acting on the wrong talker (monotone in lam).
     lam* = inf{lam : n/(n+1) * R_n(lam) + 1/(n+1) <= alpha}. Random splits of the 16
     listeners into n calibration / rest test, 1000 repeats; compared with a naive
     threshold (empirical risk <= alpha, no correction). Reports test risk, how often
     the test risk exceeds alpha, coverage (fraction of time acting), infeasible rate.

Expected (written before running):
  A: accuracy rises with |m| (AUROC about 0.55-0.65 at 5 s).
  B: accumulation gives higher accuracy at equal coverage than single windows.
  C: alpha = 0.10 is infeasible or near-zero coverage for n <= 10; the naive threshold
     exceeds alpha on test more often than CRC.

Usage:
    python recipe/04_margin_vs_error.py --data ../data/KUL --out runs/recipe/04_gate
"""
import argparse
import importlib.util
import json
import sys
from collections import defaultdict
from pathlib import Path

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import tblog  # noqa: E402

_spec = importlib.util.spec_from_file_location("lin", HERE / "02_linear_baseline.py")
lin = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lin)
FS = lin.FS

WINDOWS = [1, 2, 5, 10]
GAMMAS = [0.8, 0.9, 0.95]
ALPHAS = [0.10, 0.15, 0.20]
N_CAL = [8, 10, 12, 15]


def auroc(score, label):
    """P(score of a correct item > score of a wrong item), ties = 0.5 (Mann-Whitney)."""
    score, label = np.asarray(score), np.asarray(label).astype(bool)
    pos, neg = score[label], score[~label]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    order = np.argsort(np.concatenate([pos, neg]), kind="mergesort")
    ranks = np.empty(len(order)); ranks[order] = np.arange(1, len(order) + 1)
    allv = np.concatenate([pos, neg])
    for v in np.unique(allv):  # average ranks for ties
        idx = allv == v
        if idx.sum() > 1:
            ranks[idx] = ranks[idx].mean()
    return float((ranks[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def deciles(conf, correct, nb=10):
    q = np.quantile(conf, np.linspace(0, 1, nb + 1))
    b = np.clip(np.searchsorted(q, conf, side="right") - 1, 0, nb - 1)
    return [float(np.mean(correct[b == i])) * 100 if np.any(b == i) else float("nan") for i in range(nb)]


def fit_subject(h5, s, trials, data, a, ecache, acache, score_val):
    XtX, Xty = 0, 0
    for (ss, t), (part, att, ign) in trials.items():
        if ss != s or part != "train":
            continue
        x = lin.eeg_trial(h5, s, t, a.eeg_sr, ecache)
        e = lin.envelope(data / "audio" / att, acache)
        n = min(len(x), len(e))
        X = lin.lagged(x[:n])
        XtX = XtX + X.T @ X
        Xty = Xty + X.T @ e[:n]
    D = XtX.shape[0]
    sc = np.trace(XtX) / D
    best = None
    for lam in lin.LAMBDAS:
        w = np.linalg.solve(XtX + lam * sc * np.eye(D), Xty)
        v = score_val(w)
        if best is None or v > best[0]:
            best = (v, w)
    return best[1]


def trial_margins(h5, s, t, att, ign, w, data, a, ecache, acache):
    """Per-window margins for one test trial: {W: (starts, m)} and the 1-s margin series."""
    x = lin.eeg_trial(h5, s, t, a.eeg_sr, ecache)
    ea = lin.envelope(data / "audio" / att, acache)
    ei = lin.envelope(data / "audio" / ign, acache)
    n = min(len(x), len(ea), len(ei))
    ehat = lin.lagged(x[:n]) @ w
    out = {}
    for W in WINDOWS:
        L = W * FS
        st = np.arange(0, n - L - lin.LAGS[-1], FS)
        m = np.array([lin.corr(ehat[i:i + L], ea[i:i + L]) - lin.corr(ehat[i:i + L], ei[i:i + L]) for i in st])
        out[W] = m
    return out


def accumulate(m1, g):
    S = np.zeros_like(m1)
    acc = 0.0
    for i, v in enumerate(m1):
        acc = g * acc + v
        S[i] = acc
    return S


def crc_threshold(losses_by_lam, lams, n, alpha):
    """losses_by_lam: (n_cal, n_lam) per-listener loss. Smallest lam with corrected risk <= alpha."""
    R = losses_by_lam.mean(0)
    ok = (n / (n + 1)) * R + 1 / (n + 1) <= alpha
    return lams[np.argmax(ok)] if ok.any() else np.inf


def naive_threshold(losses_by_lam, lams, alpha):
    ok = losses_by_lam.mean(0) <= alpha
    return lams[np.argmax(ok)] if ok.any() else np.inf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="../data/KUL")
    ap.add_argument("--eeg_sr", type=int, default=128)
    ap.add_argument("--out", default="runs/recipe/04_gate")
    ap.add_argument("--repeats", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=777)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    data, out = Path(a.data), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tb = tblog.writer(out)
    h5 = h5py.File(data / "EEG" / "eeg.h5", "r")
    acache = {}

    # ---------- collect per-window margins on every fold's test trial ----------
    margins = defaultdict(list)       # W -> list of arrays (per test trial)
    per_listener = defaultdict(lambda: defaultdict(list))  # subject -> W/"S_g" -> arrays
    folds = sorted((data / "metadata").glob("*.csv"))
    for f in folds:
        rows = [l.split(",") for l in f.read_text().splitlines()]
        trials, wins = {}, defaultdict(list)
        for r in rows:
            part, s, t, att, ast, _, ign, ist, snr, L = r
            trials[(s, t)] = (part, att, ign)
            wins[(part, s)].append((t, float(ast), float(ist), float(L)))
        ecache = {}
        for s in sorted({s for (_, s) in wins}, key=int):
            def score_val(w, s=s):
                c = []
                for t, ast, ist, L in wins[("val", s)]:
                    _, att, ign = trials[(s, t)]
                    x = lin.eeg_trial(h5, s, t, a.eeg_sr, ecache)
                    i0, n = int(ast * FS), int(L * FS)
                    eh = lin.lagged(x[i0:i0 + n + lin.LAGS[-1]])[:n] @ w
                    ea = lin.envelope(data / "audio" / att, acache)[i0:i0 + n]
                    ei = lin.envelope(data / "audio" / ign, acache)[int(ist * FS):int(ist * FS) + n]
                    c.append(lin.corr(eh, ea) > lin.corr(eh, ei))
                return np.mean(c)
            w = fit_subject(h5, s, trials, data, a, ecache, acache, score_val)
            for (ss, t), (part, att, ign) in trials.items():
                if ss == s and part == "test":
                    mm = trial_margins(h5, s, t, att, ign, w, data, a, ecache, acache)
                    for W, m in mm.items():
                        margins[W].append(m)
                        per_listener[s][W].append(m)
                    for g in GAMMAS:
                        per_listener[s][f"S{g}"].append(accumulate(mm[1], g))
        print(f"{f.name}: done", flush=True)
    np.savez(out / "margins.npz", **{f"W{W}": np.concatenate(margins[W]) for W in WINDOWS})

    report, res = [], {}
    P = lambda *x: (print(*x), report.append(" ".join(str(v) for v in x)))

    # ---------- A + B: accuracy vs confidence ----------
    P("=== A/B. ACCURACY VS CONFIDENCE (pooled over 16 listeners x 4 folds) ===")
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    scores = {f"W{W}": np.concatenate(margins[W]) for W in WINDOWS}
    for g in GAMMAS:
        scores[f"S{g}"] = np.concatenate([np.concatenate(per_listener[s][f"S{g}"]) for s in per_listener])
    for name, m in scores.items():
        correct = (m > 0).astype(float)
        dec = deciles(np.abs(m), correct)
        au = auroc(np.abs(m), correct)
        res[name] = dict(acc=float(correct.mean() * 100), auroc=au, deciles=dec)
        P(f"{name:6s} acc {correct.mean()*100:5.1f}%  AUROC(|score| -> correct) {au:.3f}  "
          f"decile acc low->high {[round(d) for d in dec]}")
        tb.add_scalar(f"gate/acc/{name}", correct.mean() * 100)
        tb.add_scalar(f"gate/auroc/{name}", au)
        for i, d in enumerate(dec):
            tb.add_scalar(f"gate/decile_acc/{name}", d, i + 1)
        (ax[0] if name.startswith("W") else ax[1]).plot(range(1, 11), dec, marker="o", label=name)
    for k, t in enumerate(("single windows", "accumulated 1-s evidence")):
        ax[k].axhline(50, c="gray", ls=":"); ax[k].set_xlabel("confidence decile (low -> high)")
        ax[k].set_ylabel("accuracy (%)"); ax[k].set_title(t); ax[k].legend()
    fig.tight_layout(); fig.savefig(out / "accuracy_vs_confidence.png", dpi=120)
    tblog.fig(tb, "gate/accuracy_vs_confidence", fig); plt.close(fig)

    # ---------- C: CRC simulation, listener = unit ----------
    P("\n=== C. LISTENER-LEVEL RISK CONTROL (loss = fraction of time acting on the wrong talker) ===")
    subjects = sorted(per_listener, key=int)
    crc_res = {}
    for name in ["W5", "S0.9", "S0.95"]:
        # per-listener pooled score series
        series = {s: np.concatenate(per_listener[s][name if name.startswith("S") else int(name[1:])])
                  for s in subjects}
        allabs = np.abs(np.concatenate(list(series.values())))
        lams = np.unique(np.quantile(allabs, np.linspace(0, 1, 201)))
        L = np.array([[np.mean((np.abs(series[s]) >= l) & (series[s] < 0)) for l in lams] for s in subjects])
        C = np.array([[np.mean(np.abs(series[s]) >= l) for l in lams] for s in subjects])
        for alpha in ALPHAS:
            for n in N_CAL:
                stats = defaultdict(list)
                for _ in range(a.repeats):
                    perm = rng.permutation(len(subjects))
                    cal, te = perm[:n], perm[n:]
                    for kind, lam in (("crc", crc_threshold(L[cal], lams, n, alpha)),
                                      ("naive", naive_threshold(L[cal], lams, alpha))):
                        if np.isinf(lam):
                            stats[f"{kind}_infeasible"].append(1); stats[f"{kind}_risk"].append(0.0)
                            stats[f"{kind}_cov"].append(0.0); stats[f"{kind}_viol"].append(0)
                            continue
                        j = np.searchsorted(lams, lam)
                        r, c = L[te, j].mean(), C[te, j].mean()
                        stats[f"{kind}_infeasible"].append(0); stats[f"{kind}_risk"].append(r)
                        stats[f"{kind}_cov"].append(c); stats[f"{kind}_viol"].append(int(r > alpha))
                summ = {k: float(np.mean(v)) for k, v in stats.items()}
                crc_res[f"{name}|a{alpha}|n{n}"] = summ
                P(f"{name:6s} alpha {alpha:.2f} n_cal {n:2d} | CRC: risk {summ['crc_risk']*100:5.2f}% "
                  f"cov {summ['crc_cov']*100:5.1f}% viol {summ['crc_viol']*100:5.1f}% infeas {summ['crc_infeasible']*100:5.1f}% "
                  f"| naive: risk {summ['naive_risk']*100:5.2f}% cov {summ['naive_cov']*100:5.1f}% viol {summ['naive_viol']*100:5.1f}%")
                for k, v in summ.items():
                    tb.add_scalar(f"crc/{name}/alpha{alpha}/{k}", v * 100, n)
        # risk-coverage curve (all listeners, no calibration): the device trade-off
        fig, ax = plt.subplots(figsize=(5.5, 4))
        ax.plot(C.mean(0) * 100, L.mean(0) * 100)
        for alpha in ALPHAS:
            ax.axhline(alpha * 100, ls=":", c="gray")
        ax.set_xlabel("coverage: time acting (%)"); ax.set_ylabel("wrong-talker time (%)")
        ax.set_title(f"risk vs coverage, score {name}")
        fig.tight_layout(); fig.savefig(out / f"risk_coverage_{name}.png", dpi=120)
        tblog.fig(tb, f"crc/risk_coverage_{name}", fig); plt.close(fig)

    # ---------- verdict ----------
    au5 = res["W5"]["auroc"]
    best_acc = max(res, key=lambda k: res[k]["auroc"])
    P("\n=== VERDICT ===")
    P(f"AUROC at 5 s = {au5:.3f}; best score by AUROC = {best_acc} ({res[best_acc]['auroc']:.3f}).")
    P("GO (G1): confidence predicts errors." if au5 > 0.55 else
      "WEAK: confidence barely predicts errors; consider G2 or a better scorer before building G1.")
    json.dump(dict(confidence=res, crc=crc_res), open(out / "gate.json", "w"), indent=1)
    (out / "report.txt").write_text("\n".join(report))
    tblog.text(tb, "gate/report", report)
    tb.close()
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
