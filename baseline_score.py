from pathlib import Path

import numpy as np

MASSES = np.arange(65, 173)


def load_curves(path):
    """Returns X (Z, A, E*), P (yield curves that sum to 1) and nuclide labels."""
    data = np.load(path)
    offsets = data["offsets"]
    n_curves = len(data["target_Z"])

    P = np.zeros((n_curves, len(MASSES)))
    for i in range(n_curves):
        start, end = offsets[i], offsets[i + 1]
        masses = data["fragment_A"][start:end].astype(int)
        P[i, masses - MASSES[0]] = data["yields"][start:end]
    P = P / P.sum(axis=1, keepdims=True)

    X = np.column_stack([data["target_Z"], data["target_A"], data["excitation_energy_MeV"]])
    nuclide = data["target_Z"] * 1000 + data["target_A"]
    return X, P, nuclide


def rmse(predicted, true):
    """Error of each curve in yield-%."""
    return 200 * np.sqrt(np.mean((predicted - true) ** 2, axis=1))


def copy_nearest(X_train, P_train, X_test):
    """Predict each test curve by copying the most similar training curve."""
    predictions = []
    for Z, A, energy in X_test:
        dZ = np.abs(X_train[:, 0] - Z)
        dA = np.abs(X_train[:, 1] - A)
        dE = np.abs(X_train[:, 2] - energy)
        distance = dZ + dA + 0.1 * dE + 10 * (dE > 5)
        predictions.append(P_train[np.argmin(distance)])
    return np.array(predictions)


def leave_one_nuclide_out(X, P, nuclide, predict):
    """Predict every curve using only the other nuclides."""
    predictions = np.zeros_like(P)
    for label in np.unique(nuclide):
        test = nuclide == label
        train = ~test
        predictions[test] = predict(X[train], P[train], X[test])
    return predictions


def score_by_nuclide(predictions, P, nuclide):
    """Average the error over each nuclide's energies. One score per nuclide."""
    errors = rmse(predictions, P)
    return np.array([errors[nuclide == label].mean() for label in np.unique(nuclide)])


if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    X, P, nuclide = load_curves(here / "yield_curves.npz")
    print("X:", X.shape, " P:", P.shape, " nuclides:", len(np.unique(nuclide)))

    predictions = leave_one_nuclide_out(X, P, nuclide, copy_nearest)
    scores = score_by_nuclide(predictions, P, nuclide)

    for label, score in zip(np.unique(nuclide), scores):
        print(label, round(score, 2))
    print(f"Copy-nearest baseline: {scores.mean():.3f}")