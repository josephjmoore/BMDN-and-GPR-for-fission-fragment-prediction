"""Plot the held-out Th-227 prediction, the model's worst case.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from baseline_score import MASSES, load_curves, copy_nearest
from BMDN import honest_bands

HERE = Path(__file__).resolve().parent
TARGET = 90227  # 1000 * Z + A

if __name__ == "__main__":
    X, P, nuclide = load_curves(HERE / "yield_curves.npz")
    saved = np.load(HERE / "held_out.npz")
    mean, spread = saved["mean"], saved["spread"]

    # the band uses a leftover error found from the other 29 nuclides
    sd = honest_bands(P, mean, spread, nuclide)

    i = np.flatnonzero(nuclide == TARGET)[0]  # Th-227 only has one curve

    counted = 200 * P[i] > 0.1
    inside = np.abs(mean[i] - P[i]) < 1.96 * sd[i]
    print(f"ENDF points inside the band: {(inside & counted).sum()} of {counted.sum()}")

    fig, ax = plt.subplots(figsize=(6.4, 3.8), layout="constrained")
    low = 200 * np.clip(mean[i] - 1.96 * sd[i], 0, None)
    high = 200 * (mean[i] + 1.96 * sd[i])
    ax.fill_between(MASSES, low, high, color="#1F5FA8", alpha=0.18, lw=0, label="BMDN 95% band")
    ax.plot(MASSES, 200 * mean[i], color="#1F5FA8", lw=2, label="BMDN prediction")
    ax.plot(MASSES, 200 * P[i], "o", ms=4, color="#111111", label="ENDF/B-VIII.1")
    ax.set_title("Th-227, thermal (left out of training)", loc="left")
    ax.set_xlabel("Fragment mass number $A_f$")
    ax.set_ylabel("Yield (%)")
    ax.set_xlim(74, 172)
    ax.set_ylim(-0.2, 13)
    train = nuclide != TARGET
    copied = copy_nearest(X[train], P[train], X[[i]])[0]
    ax.plot(MASSES, 200 * copied, color="#A65A00", lw=1.3, ls="--", label="Nearest nuclide in ENDF")
    ax.legend(loc="upper center", bbox_to_anchor=(0.39, 1.0), frameon=False, fontsize=9)
    fig.savefig(HERE / "th227_held_out.png", dpi=300)
    plt.close(fig)
    print("Saved th227_held_out.png")