
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from baseline_score import MASSES, copy_nearest, load_curves
from BMDN import BMDN, total_sd
from read_data import excitation_energy, load_mass_excess

HERE = Path(__file__).resolve().parent
C = 0.0163  # leftover error, printed by bmdn.py as "k for new predictions"

EXPERIMENTS = {
    "Np-236 (Lindner 1990)": ("experiment_np236.csv", 0.0),
    "Am-242m (Wolfsberg 1971)": ("experiment_am242m_wolfsberg.csv", 0.049),
}


def rms(values):
    return np.sqrt(np.mean(values**2))


def compare(name, filename, isomer_MeV, model, X, P, mass_excess):
    """Print the prediction beside each measurement. Returns the summary numbers and the curves."""
    data = np.genfromtxt(HERE / filename, delimiter=",", names=True)

    # 1. the inputs (Z, A, E*) for each measured point
    energy = [excitation_energy(int(Z), int(A), E * 1e6, mass_excess) + isomer_MeV
              for Z, A, E in zip(data["Z"], data["A"], data["neutron_MeV"])]
    X_new = np.column_stack([data["Z"], data["A"], energy])

    # 2. predict whole curves, then pick out the one mass measured in each row
    mean, spread = model.predict(X_new)
    sd = total_sd(mean, spread, C)
    rows = np.arange(len(data))
    columns = data["mass"].astype(int) - MASSES[0]
    predicted = 200 * mean[rows, columns]
    predicted_sd = 200 * sd[rows, columns]
    copied_curve = copy_nearest(X, P, X_new)
    copied = 200 * copied_curve[rows, columns]

    # 3. compare with the measurements
    measured, error = data["yield_percent"], data["error_percent"]
    difference = predicted - measured
    z = difference / np.sqrt(predicted_sd**2 + error**2)

    print(f"\n{name}, E* = {energy[0]:.2f} MeV")
    print("mass  predicted      measured       copied     z")
    for i in rows:
        print(f"{data['mass'][i]:4.0f}  {predicted[i]:5.2f} +/- {predicted_sd[i]:.2f}"
              f"  {measured[i]:5.2f} +/- {error[i]:.2f}  {copied[i]:5.2f}  {z[i]:+5.1f}")

    summary = (len(data), rms(difference), rms(copied - measured), rms(error), np.sum(np.abs(z) < 1.96))
    curves = (mean[0], sd[0], copied_curve[0], data)  # every row is the same nuclide and energy
    return summary, curves


def plot_all(results, filename):
    """One panel per nuclide: prediction, 95% band, copied curve and measurements."""
    fig, axes = plt.subplots(len(results), 1, figsize=(6.4, 3.8 * len(results)),
                             sharex=True, squeeze=False, layout="constrained")
    for ax, (name, (summary, curves)) in zip(axes[:, 0], results.items()):
        mean, sd, copied_curve, data = curves
        low = 200 * np.clip(mean - 1.96 * sd, 0, None)
        high = 200 * (mean + 1.96 * sd)
        ax.fill_between(MASSES, low, high, color="#1F5FA8", alpha=0.18, lw=0, label="BMDN 95% band")
        ax.plot(MASSES, 200 * mean, color="#1F5FA8", lw=2, label="BMDN prediction")
        ax.plot(MASSES, 200 * copied_curve, color="#A65A00", lw=1.3, ls="--", label="Nearest nuclide in ENDF")
        ax.errorbar(data["mass"], data["yield_percent"], yerr=data["error_percent"],
                    fmt="o", ms=4, lw=1, color="#111111", label="Measured")
        ax.set_title(name, loc="left")
        ax.set_ylabel("Yield (%)")
        ax.set_xlim(74, 172)
        ax.set_ylim(-0.2, 13)
        ax.legend(loc="upper left", frameon=False, fontsize=9)
    axes[-1, 0].set_xlabel("Fragment mass number $A_f$")
    fig.savefig(HERE / filename, dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    X, P, nuclide = load_curves(HERE / "yield_curves.npz")
    mass_excess = load_mass_excess(HERE / "mass_1.mas20.txt")

    # train once on every ENDF curve, then use the same model for each nuclide
    model = BMDN().fit(X, P)
    results = {name: compare(name, filename, isomer_MeV, model, X, P, mass_excess)
               for name, (filename, isomer_MeV) in EXPERIMENTS.items()}

    print("\nRMSE in yield-%")
    print(f"{'':26}{'BMDN':>7}{'copy':>7}{'exp. error':>12}{'in 95% band':>13}")
    for name, ((n, bmdn, copy, error, inside), curves) in results.items():
        print(f"{name:26}{bmdn:7.3f}{copy:7.3f}{error:12.3f}{f'{inside} of {n}':>13}")

    plot_all(results, "experiment_comparison.png")
    print("\nSaved experiment_comparison.png")