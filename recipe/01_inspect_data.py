"""Karpathy recipe, step 1: become one with the data (KUL, TRUST-TSE OSF release).

No model code. Reads the metadata CSVs, eeg.h5, mel.h5 and the wav files and
writes a text report plus figures to runs/recipe/01_data/.

Usage:
    python recipe/01_inspect_data.py --data ../data/KUL
"""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
from scipy.signal import welch, hilbert, butter, sosfiltfilt, resample_poly
import sys as _sys
_sys.path.insert(0, str(Path(__file__).resolve().parent))
import tblog  # noqa: E402

COLS = ["part", "subject", "trial", "att_wav", "att_start", "c5",
        "ign_wav", "ign_start", "snr", "length"]


def read_meta(path):
    rows = []
    for line in Path(path).read_text().splitlines():
        m = line.split(",")
        rows.append(dict(zip(COLS, m)))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="../data/KUL")
    ap.add_argument("--out", default="runs/recipe/01_data")
    ap.add_argument("--eeg_sr", type=int, default=128)
    a = ap.parse_args()
    data, out = Path(a.data), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tb = tblog.writer(out)
    rep = []
    P = lambda *s: (print(*s), rep.append(" ".join(str(x) for x in s)))

    # ---------- 1. metadata: splits, balance, leakage ----------
    P("=== 1. METADATA ===")
    folds = sorted((data / "metadata").glob("*.csv"))
    fold_summary = {}
    for f in folds:
        rows = read_meta(f)
        parts = Counter(r["part"] for r in rows)
        trials = defaultdict(set)      # partition -> {(trial, att, ign)}
        subj = defaultdict(set)
        for r in rows:
            trials[r["part"]].add((int(r["trial"]), r["att_wav"], r["ign_wav"]))
            subj[r["part"]].add(int(r["subject"]))
        tr_ids = {p: {t for t, _, _ in v} for p, v in trials.items()}
        audio = {p: {w for _, x, y in v for w in (x, y)} for p, v in trials.items()}
        overlap_trials = tr_ids["train"] & (tr_ids["val"] | tr_ids["test"])
        overlap_audio = audio["train"] & (audio["val"] | audio["test"])
        P(f"\n{f.name}: windows {dict(parts)}")
        for p in ("train", "val", "test"):
            P(f"  {p:5s} trials {sorted(tr_ids[p])}  subjects {len(subj[p])}")
            for t, x, y in sorted(trials[p]):
                P(f"        T{t}: attend {x}  ignore {y}")
        P(f"  LEAK CHECK trial-id overlap train vs val/test: {sorted(overlap_trials) or 'none'}")
        P(f"  LEAK CHECK audio overlap train vs val/test: {sorted(overlap_audio) or 'none'}")
        P(f"  same subjects in all partitions (known-subject setting): "
          f"{subj['train'] == subj['val'] == subj['test']}")
        P(f"  unique snr {sorted(set(r['snr'] for r in rows))}  c5 {sorted(set(r['c5'] for r in rows))}"
          f"  length {sorted(set(r['length'] for r in rows))}")
        # windows: hop between consecutive starts in a trial
        st = defaultdict(list)
        for r in rows:
            st[(r["subject"], r["trial"])].append(float(r["att_start"]))
        hops = Counter(np.round(np.diff(sorted(v)), 3)[0] for v in st.values() if len(v) > 1)
        P(f"  hop between windows (s): {dict(hops)}  -> windows overlap by {5 - min(hops)} s")
        # balance: which track (ear/side?) is attended in test
        for p in ("train", "val", "test"):
            att_tracks = Counter(r["att_wav"].split("_")[1] for r in rows if r["part"] == p)
            P(f"  {p:5s} attended-track balance: {dict(att_tracks)}")
        fold_summary[f.name] = dict(parts)

    # ---------- 2. EEG ----------
    P("\n=== 2. EEG (eeg.h5) ===")
    eeg = h5py.File(data / "EEG" / "eeg.h5", "r")
    subjects = sorted(eeg.keys(), key=lambda s: int(s[1:]))
    P(f"subjects: {subjects}")
    first = eeg[subjects[0]]
    P(f"{subjects[0]} trials: {list(first.keys())}  attrs: {dict(first.attrs)}")
    stats = []
    for s in subjects:
        for t in sorted(eeg[s].keys(), key=lambda k: int(k[3:])):
            x = eeg[s][t][()]
            ch_std = x.std(0)
            stats.append(dict(subject=s, trial=t, shape=list(x.shape),
                              dur_s=x.shape[0] / a.eeg_sr,
                              mean=float(x.mean()), std=float(x.std()),
                              max_abs=float(np.abs(x).max()),
                              nan=int(np.isnan(x).sum()),
                              flat_ch=int((ch_std < 1e-6 * max(ch_std.max(), 1e-12)).sum()),
                              ch_std_ratio=float(ch_std.max() / max(ch_std.min(), 1e-12))))
    shapes = Counter(tuple(r["shape"][1:]) for r in stats)
    durs = np.array([r["dur_s"] for r in stats])
    P(f"trials: {len(stats)}  channel counts: {dict(shapes)}")
    P(f"duration s: min {durs.min():.1f} median {np.median(durs):.1f} max {durs.max():.1f}")
    P(f"NaNs total: {sum(r['nan'] for r in stats)}  flat channels total: {sum(r['flat_ch'] for r in stats)}")
    sd = np.array([r["std"] for r in stats])
    P(f"global std per trial: min {sd.min():.3g} median {np.median(sd):.3g} max {sd.max():.3g}")
    P(f"overall mean |mean|: {np.mean([abs(r['mean']) for r in stats]):.3g}  "
      f"-> normalised already? {'likely z-scored' if 0.5 < np.median(sd) < 2 else 'NOT unit scale'}")
    outl = sorted(stats, key=lambda r: -r["std"] / np.median(sd))[:5]
    P("highest-variance trials (outlier candidates):")
    for r in outl:
        P(f"  {r['subject']}/{r['trial']} std {r['std']:.3g} ({r['std']/np.median(sd):.1f}x median) "
          f"max|x| {r['max_abs']:.3g} ch-std ratio {r['ch_std_ratio']:.1f}")
    json.dump(stats, open(out / "eeg_trial_stats.json", "w"), indent=1)

    # figure: std per subject x trial
    subj_ids = [r["subject"] for r in stats]
    fig, ax = plt.subplots(figsize=(10, 3.5))
    ax.scatter([int(s[1:]) for s in subj_ids], sd, c=[int(r["trial"][3:]) for r in stats], cmap="viridis")
    ax.set_xlabel("subject"); ax.set_ylabel("EEG std (all channels)"); ax.set_title("Per-trial EEG scale (colour = trial)")
    fig.tight_layout(); fig.savefig(out / "eeg_std_by_trial.png", dpi=120); tblog.fig(tb, "data/eeg_std_by_trial", fig); plt.close(fig)

    # figure: 10 s raw snippet + PSD for one trial
    x = eeg[subjects[0]]["Tra1"][()] if "Tra1" in eeg[subjects[0]] else first[list(first.keys())[0]][()]
    seg = x[30 * a.eeg_sr: 40 * a.eeg_sr, :16]
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    off = 4 * seg.std()
    tt = np.arange(seg.shape[0]) / a.eeg_sr
    for c in range(seg.shape[1]):
        ax[0].plot(tt, seg[:, c] + c * off, lw=0.6)
    ax[0].set_title(f"{subjects[0]} trial 1, 30-40 s, first 16 channels"); ax[0].set_xlabel("s"); ax[0].set_yticks([])
    f, pxx = welch(x, fs=a.eeg_sr, nperseg=4 * a.eeg_sr, axis=0)
    ax[1].semilogy(f, pxx.mean(1)); ax[1].set_xlabel("Hz"); ax[1].set_title("Mean PSD (Welch)")
    for b in (1, 4, 8, 13, 30):
        ax[1].axvline(b, color="gray", lw=0.5, ls=":")
    fig.tight_layout(); fig.savefig(out / "eeg_snippet_psd.png", dpi=120); tblog.fig(tb, "data/eeg_snippet_psd", fig); plt.close(fig)
    P(f"PSD: power at 1-8 Hz vs 20-40 Hz ratio {pxx[(f>=1)&(f<=8)].mean()/pxx[(f>=20)&(f<=40)].mean():.1f}; "
      f"highest freq {f.max():.0f} Hz (Nyquist)")

    # ---------- 3. AUDIO ----------
    P("\n=== 3. AUDIO ===")
    wavs = sorted((data / "audio").glob("*.wav"))
    for w in wavs:
        info = sf.info(w)
        y, sr = sf.read(w, dtype="float32")
        P(f"{w.name}: sr {sr} dur {len(y)/sr:.1f}s rms {np.sqrt((y**2).mean()):.4f} peak {np.abs(y).max():.3f}")
    mel = h5py.File(data / "audio" / "mel.h5", "r")
    for k in list(mel.keys())[:2]:
        g = mel[k]
        P(f"mel[{k}]: shape {g['mel'].shape} attrs {dict(g.attrs)} range [{g['mel'][()].min():.1f}, {g['mel'][()].max():.1f}]")

    # ---------- 4. sanity: does trial length match audio length? ----------
    P("\n=== 4. EEG vs AUDIO DURATION (fold 1) ===")
    rows = read_meta(folds[0])
    seen = {}
    for r in rows:
        seen[(r["subject"], r["trial"])] = r["att_wav"]
    mism = []
    for (s, t), w in sorted(seen.items(), key=lambda k: (int(k[0][0]), int(k[0][1]))):
        de = eeg[f"S{s}"][f"Tra{t}"].shape[0] / a.eeg_sr
        da = sf.info(data / "audio" / w).duration
        if de > da + 0.5:  # EEG must not outlast its audio; audio beyond the EEG is just unused
            mism.append((s, t, round(de, 1), round(da, 1)))
    P(f"trials where EEG is longer than its audio: {mism[:10] or 'none'} ({len(mism)} total); "
      f"EEG lengths {sorted({eeg[f'S{s}'][f'Tra{t}'].shape[0] / a.eeg_sr for (s, t) in seen})} s (audio after that is unused)")

    # ---------- 5. the signal we hope to find: envelope tracking ----------
    P("\n=== 5. DOES EEG TRACK THE ATTENDED ENVELOPE? (crude, no learning) ===")
    # cross-correlate broadband envelope with each EEG channel, average |r| over channels,
    # for attended vs ignored, lags -0.5..+0.5 s. Peak at positive lag (EEG after audio) expected.
    sos = butter(4, [1, 8], btype="band", fs=a.eeg_sr, output="sos")
    lags = np.arange(-a.eeg_sr // 2, a.eeg_sr // 2 + 1)
    res = {"att": [], "ign": []}
    for (s, t), _ in list(sorted(seen.items()))[:40]:
        r0 = next(r for r in rows if r["subject"] == s and r["trial"] == t)
        x = sosfiltfilt(sos, eeg[f"S{s}"][f"Tra{t}"][()], axis=0)
        x = (x - x.mean(0)) / (x.std(0) + 1e-9)
        for key, wav in (("att", r0["att_wav"]), ("ign", r0["ign_wav"])):
            y, sr = sf.read(data / "audio" / wav, dtype="float32")
            env = np.abs(hilbert(y)) ** 0.6
            env = resample_poly(env, a.eeg_sr, sr)
            n = min(len(env), len(x))
            e = sosfiltfilt(sos, env[:n]); e = (e - e.mean()) / e.std()
            xc = np.array([np.mean(np.abs([np.corrcoef(np.roll(e, L)[a.eeg_sr:-a.eeg_sr],
                                                       x[a.eeg_sr:n - a.eeg_sr, c])[0, 1]
                                           for c in range(0, x.shape[1], 4)])) for L in lags[::4]])
            res[key].append(xc)
    att, ign = np.mean(res["att"], 0), np.mean(res["ign"], 0)
    lg = lags[::4] / a.eeg_sr
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(lg, att, label="attended"); ax.plot(lg, ign, label="ignored")
    ax.axvline(0, color="k", lw=0.5); ax.set_xlabel("lag (s), positive = EEG after audio")
    ax.set_ylabel("mean |r| over channels"); ax.legend(); ax.set_title("Envelope-EEG cross-correlation (1-8 Hz)")
    fig.tight_layout(); fig.savefig(out / "envelope_xcorr.png", dpi=120); tblog.fig(tb, "data/envelope_xcorr", fig); plt.close(fig)
    for i, L in enumerate(lg):
        tb.add_scalars("data/envelope_xcorr_by_lag_ms", {"attended": att[i], "ignored": ign[i]}, int(round(L * 1000)))
    tb.add_scalar("data/xcorr_peak_attended", att.max()); tb.add_scalar("data/xcorr_peak_ignored", ign.max())
    P(f"peak |r| attended {att.max():.4f} at lag {lg[att.argmax()]:+.2f}s; "
      f"ignored {ign.max():.4f} at lag {lg[ign.argmax()]:+.2f}s; baseline (|lag|>0.4s) {att[np.abs(lg)>0.4].mean():.4f}")

    (out / "report.txt").write_text("\n".join(rep))
    tblog.text(tb, "data/report", rep)
    for i, r in enumerate(stats):
        tb.add_scalar("data/eeg_trial_std", r["std"], i)
    tb.close()
    print(f"\nwrote {out}/report.txt and figures")


if __name__ == "__main__":
    main()
