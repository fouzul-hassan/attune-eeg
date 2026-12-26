"""TensorBoard logging shared by every recipe script.

Each script writes to <out>/tb, so one `tensorboard --logdir runs` (or
`%tensorboard --logdir runs` in Colab) shows every step side by side.
"""
from pathlib import Path

from torch.utils.tensorboard import SummaryWriter


def writer(out, run=None):
    """SummaryWriter at <out>/tb[/<run>]."""
    d = Path(out) / "tb"
    if run:
        d = d / run
    return SummaryWriter(log_dir=str(d))


def fig(w, tag, figure, step=0):
    """Log a matplotlib figure (do this before plt.close)."""
    w.add_figure(tag, figure, global_step=step, close=False)


def text(w, tag, lines, step=0):
    """Log a block of text (a list of lines or one string) as markdown code."""
    body = lines if isinstance(lines, str) else "\n".join(lines)
    w.add_text(tag, "```\n" + body + "\n```", global_step=step)
