"""Karpathy recipe, step 2 (model side): sanity checks on TRUST-TSE Stage 1, before any real training.

  a) visualise exactly what enters the net (one batch from the real dataloader)
  b) loss @ init: InfoNCE over K windows of one trial -> expect ~ln(K)
  c) backprop dependency test: d(sum of output i)/d(input j) must be 0 for j != i
     (eval mode and train mode; BatchNorm in train mode mixes the batch)
  d) overfit one batch: loss -> ~0, within-batch accuracy -> 100%

Usage:
    python recipe/03_stage1_sanity.py --data ../data/KUL
"""
import argparse
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from omegaconf import OmegaConf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from datasets import build_dataloader  # noqa: E402
from loss import loss_nce              # noqa: E402
from models import EEGEncoder, AudioEncoder  # noqa: E402
from train import set_seed             # noqa: E402
import sys as _sys
_sys.path.insert(0, str(Path(__file__).resolve().parent))
import tblog  # noqa: E402


def interp(eeg_emb, aud_emb):
    if aud_emb.size(1) != eeg_emb.size(1):
        aud_emb = torch.nn.functional.interpolate(aud_emb.transpose(1, 2), size=eeg_emb.size(1),
                                                  mode="linear", align_corners=False).transpose(1, 2)
    return aud_emb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="../data/KUL")
    ap.add_argument("--fold", default="cross_trial_4-1_5s.csv")
    ap.add_argument("--out", default="runs/recipe/03_stage1")
    ap.add_argument("--steps", type=int, default=300)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    tb = tblog.writer(out)
    data = Path(a.data)

    args = OmegaConf.load(Path(__file__).resolve().parents[1] / "config" / "config_KUL.yaml")
    OmegaConf.set_struct(args, False)
    args.metadata_path = data / "metadata" / a.fold
    args.audio_dir, args.eeg_dir = data / "audio", data / "EEG"
    args.device = dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {dev}")
    set_seed(args.seed)
    P, K = args.stage1.trials_per_batch, args.stage1.windows_per_trial

    loader = build_dataloader(args, stage=1, partition="train")
    it = iter(loader)
    eeg, mel_att, mel_ign = [t.to(dev) for t in next(it)]
    print(f"batch: eeg {tuple(eeg.shape)} mel_att {tuple(mel_att.shape)} mel_ign {tuple(mel_ign.shape)}")
    print(f"eeg mean {eeg.mean():.3g} std {eeg.std():.3g} | mel mean {mel_att.mean():.2f} std {mel_att.std():.2f} "
          f"min {mel_att.min():.1f} max {mel_att.max():.1f}")

    # a) visualise just before the net
    fig, ax = plt.subplots(3, 1, figsize=(10, 8))
    x0 = eeg[0].cpu().numpy()
    for c in range(0, 64, 8):
        ax[0].plot(np.arange(len(x0)) / args.eeg_sr, x0[:, c] + c * 0.5 * x0.std() * 2, lw=0.6)
    ax[0].set_title("EEG window 0 (every 8th channel) exactly as fed to the encoder")
    ax[1].imshow(mel_att[0, 0].cpu().numpy(), aspect="auto", origin="lower"); ax[1].set_title("attended mel, window 0")
    ax[2].imshow(mel_ign[0, 0].cpu().numpy(), aspect="auto", origin="lower"); ax[2].set_title("ignored mel, window 0")
    fig.tight_layout(); fig.savefig(out / "batch_before_net.png", dpi=110); tblog.fig(tb, "stage1/batch_before_net", fig); plt.close(fig)

    enc_e, enc_a = EEGEncoder().to(dev), AudioEncoder().to(dev)
    n_e = sum(p.numel() for p in enc_e.parameters()); n_a = sum(p.numel() for p in enc_a.parameters())
    print(f"params: EEG encoder {n_e:,}  audio encoder {n_a:,}")

    # b) loss @ init (eval mode, 5 batches)
    enc_e.eval(); enc_a.eval()
    with torch.no_grad():
        ls = []
        for i in range(5):
            e, ma, _ = (eeg, mel_att, mel_ign) if i == 0 else [t.to(dev) for t in next(it)]
            ze, za = enc_e(e), interp(enc_e(e), enc_a(ma))
            ls.append(loss_nce(ze, za, trials_per_batch=P, windows_per_trial=K).item())
            cos = (ze * za).sum(-1).mean(-1)
    tb.add_scalar("stage1/loss_at_init", float(np.mean(ls))); tb.add_scalar("stage1/loss_at_init_expected", math.log(K))
    print(f"[b] loss@init {np.mean(ls):.4f} +- {np.std(ls):.4f}   expected ln(K)=ln({K})={math.log(K):.4f}"
          f"   mean cos(att) at init {cos.mean():.3f}")

    # c) dependency test
    for mode in ("eval", "train"):
        for name, enc, inp in (("EEG", enc_e, eeg.clone()), ("audio", enc_a, mel_att.clone())):
            getattr(enc, mode)()
            torch.manual_seed(0)
            inp = inp.requires_grad_(True)
            enc(inp)[3].sum().backward()
            g = inp.grad.flatten(1).abs().sum(1)
            leak = (g > 0).nonzero().flatten().tolist()
            ok = leak == [3]
            tb.add_text(f"stage1/dependency_{mode}_{name}", f"nonzero-grad inputs for output 3: {leak}; {'OK' if ok else 'BATCH MIXING'}")
            print(f"[c] {mode:5s} {name:5s} encoder: inputs with nonzero grad for output 3 -> "
                  f"{leak if len(leak) < 8 else f'{len(leak)} of {len(g)}'}  {'OK' if ok else 'BATCH MIXING'}")

    # d) overfit one batch
    set_seed(args.seed)
    enc_e, enc_a = EEGEncoder().to(dev), AudioEncoder().to(dev)
    for m in (enc_e, enc_a):
        m.train()
        for mod in m.modules():
            if isinstance(mod, torch.nn.Dropout):
                mod.p = 0.0
    opt = torch.optim.AdamW(list(enc_e.parameters()) + list(enc_a.parameters()), lr=args.stage1.init_lr)
    hist = []
    for step in range(a.steps + 1):
        ze = enc_e(eeg); za = interp(ze, enc_a(mel_att))
        loss = loss_nce(ze, za, trials_per_batch=P, windows_per_trial=K)
        if step % 25 == 0:
            with torch.no_grad():
                zi = interp(ze, enc_a(mel_ign))
                acc = ((ze * za).sum(-1).mean(-1) > (ze * zi).sum(-1).mean(-1)).float().mean().item()
                # within-trial retrieval accuracy (the task the loss optimises)
                E = torch.nn.functional.normalize(ze, dim=-1).reshape(P, K, -1)
                A = torch.nn.functional.normalize(za, dim=-1).reshape(P, K, -1)
                ret = (torch.matmul(E, A.transpose(1, 2)).argmax(-1) == torch.arange(K, device=dev)).float().mean().item()
            hist.append((step, loss.item(), acc, ret))
            tb.add_scalar("stage1/overfit_loss", loss.item(), step)
            tb.add_scalar("stage1/overfit_att_gt_ign", acc * 100, step)
            tb.add_scalar("stage1/overfit_retrieval", ret * 100, step)
            print(f"[d] step {step:4d} loss {loss.item():.4f}  att>ign {acc*100:5.1f}%  within-trial retrieval {ret*100:5.1f}%",
                  flush=True)
        opt.zero_grad(); loss.backward(); opt.step()
    h = np.array(hist)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
    ax[0].plot(h[:, 0], h[:, 1]); ax[0].axhline(math.log(K), ls=":", c="gray"); ax[0].set_title("overfit one batch: loss")
    ax[1].plot(h[:, 0], h[:, 2] * 100, label="att>ign"); ax[1].plot(h[:, 0], h[:, 3] * 100, label="retrieval")
    ax[1].legend(); ax[1].set_title("accuracy (%)")
    fig.tight_layout(); fig.savefig(out / "overfit_one_batch.png", dpi=110); tblog.fig(tb, "stage1/overfit_one_batch", fig); plt.close(fig)
    tb.close()


if __name__ == "__main__":
    main()
