"""Destination for manuscript figure panels."""

from pathlib import Path
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]


def save(fig, panel):
    out = ROOT / "results" / "figures"
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"fig{panel}.pdf", bbox_inches="tight")
    plt.close(fig)
