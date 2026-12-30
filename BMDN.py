from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from baseline_score import MASSES, copy_nearest, leave_one_nuclide_out, load_curves, score_by_nuclide
from BNN import draw_curves, train_bnn
from GPR import ResidualGPR
from read_data import excitation_energy, load_mass_excess

HERE = Path(__file__).resolve().parent


class BMDN:
    """Several BNNs, each with its own GPR correction, averaged together."""

    def __init__(self, networks=3):
        self.networks = networks

    def fit(self, X, P):
        self.members = []
        for seed in range(self.networks):
            model = train_bnn(X, P, seed=seed)
            train_curves = draw_curves(model, X).mean(axis=0)
            gpr = ResidualGPR().fit(X, P, train_curves)
            self.members.append((model, gpr))
        return self

    def predict(self, X):
        """Returns the average curve and the spread of the draws."""
        draws = [gpr.correct(X, draw_curves(model, X)) for model, gpr in self.members]
        draws = np.concatenate(draws)
        return draws.mean(axis=0), draws.std(axis=0)
    

def held_out_predictions(X, P, nuclide):
    """Predict every curve with a model that never saw its nuclide."""
    mean, spread = np.zeros_like(P), np.zeros_like(P)
    for label in np.unique(nuclide):
        test = nuclide == label
        model = BMDN().fit(X[~test], P[~test])
        mean[test], spread[test] = model.predict(X[test])
        print("done", label)
    return mean, spread


def total_sd(mean, spread, k):
    """Combine the network's spread with the leftover error."""
    return np.sqrt(spread**2 + k**2 * mean)


def coverage(P, mean, sd):
    """Fraction of points inside the 95% band, ignoring yields below 0.1%."""
    inside = np.abs(P - mean) < 1.96 * sd
    return inside[200 * P > 0.1].mean()


def find_k(P, mean, spread, target=0.95):
    """Smallest k that puts the target fraction of points inside the band."""
    for k in np.arange(0, 0.1, 0.0001):
        if coverage(P, mean, total_sd(mean, spread, k)) >= target:
            return k
    raise ValueError("No k below 0.1 reaches the target coverage.")


def honest_bands(P, mean, spread, nuclide):
    """Band for each nuclide, using a k found from the other nuclides only."""
    sd = np.zeros_like(P)
    for label in np.unique(nuclide):
        test = nuclide == label
        k = find_k(P[~test], mean[~test], spread[~test])
        sd[test] = total_sd(mean[test], spread[test], k)
    return sd


def plot_curve(mean, sd, title, filename, true=None):
    plt.figure(figsize=(7, 4))
    low = 200 * np.clip(mean - 1.96 * sd, 0, None)
    high = 200 * (mean + 1.96 * sd)
    plt.fill_between(MASSES, low, high, alpha=0.25, label="95% band")
    plt.plot(MASSES, 200 * mean, label="BMDN")
    if true is not None:
        plt.plot(MASSES, 200 * true, "k.", markersize=4, label="ENDF/B-VIII.1")
    plt.xlabel("Fragment mass number A")
    plt.ylabel("Yield (%)")
    plt.title(title)
    plt.legend()
    plt.savefig(HERE / filename, dpi=200, bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    X, P, nuclide = load_curves(HERE / "yield_curves.npz")

    saved = HERE / "held_out.npz"
    if saved.exists():
        data = np.load(saved)
        mean, spread = data["mean"], data["spread"]
    else:
        mean, spread = held_out_predictions(X, P, nuclide)
        np.savez(saved, mean=mean, spread=spread)

    copy_scores = score_by_nuclide(leave_one_nuclide_out(X, P, nuclide, copy_nearest), P, nuclide)
    scores = score_by_nuclide(mean, P, nuclide)
    print(f"Copy nearest: {copy_scores.mean():.3f}")
    print(f"BMDN:         {scores.mean():.3f}, wins on {(scores < copy_scores).sum()} of {len(scores)}")

    sd = honest_bands(P, mean, spread, nuclide)
    print(f"Coverage of the 95% band: {coverage(P, mean, spread):.2f} before, {coverage(P, mean, sd):.2f} after")
    k = find_k(P, mean, spread)
    print(f"k for new predictions: {k:.4f}")
        # score and coverage for each nuclide
    print("\nnuclide   copy   BMDN   before   after")
    for label, copy, score in zip(np.unique(nuclide), copy_scores, scores):
        rows = nuclide == label
        before = coverage(P[rows], mean[rows], spread[rows])
        after = coverage(P[rows], mean[rows], sd[rows])
        print(f"{label:7d}   {copy:.2f}   {score:.2f}     {before:.2f}    {after:.2f}")

    i = np.flatnonzero(nuclide == 92235)[0]
    plot_curve(mean[i], sd[i], "U-235, thermal (left out)", "u235_thermal.png", true=P[i])

    Z, A, neutron_MeV = 92, 235, 5.0
    energy = excitation_energy(Z, A, neutron_MeV * 1e6, load_mass_excess(HERE / "mass_1.mas20.txt"))
    final = BMDN().fit(X, P)
    new_mean, new_spread = final.predict(np.array([[Z, A, energy]]))
    plot_curve(new_mean[0], total_sd(new_mean, new_spread, k)[0], "U-235, 5 MeV (prediction)", "u235_5MeV.png")