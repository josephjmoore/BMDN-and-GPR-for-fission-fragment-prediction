from pathlib import Path

import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel

from baseline_score import leave_one_nuclide_out, load_curves, score_by_nuclide
from BNN import draw_curves, train_bnn


class ResidualGPR:
    """Learns what the network gets wrong, and corrects new predictions."""

    def fit(self, X, P, P_network):
        self.x_mean = X.mean(axis=0)
        self.x_std = X.std(axis=0)

        residual = np.sqrt(P) - np.sqrt(P_network)
        self.scale = residual.std()

        kernel = (ConstantKernel(1.0) * RBF([2.0, 2.0, 2.0], (0.1, 50))
                  + WhiteKernel(0.05, (1e-5, 1)))
        self.gp = GaussianProcessRegressor(kernel, n_restarts_optimizer=1, random_state=0)
        self.gp.fit((X - self.x_mean) / self.x_std, residual / self.scale)
        return self

    def correct(self, X, P_network):
        residual = self.gp.predict((X - self.x_mean) / self.x_std) * self.scale
        root = np.clip(np.sqrt(P_network) + residual, 0, None)
        P_new = root**2
        return P_new / P_new.sum(axis=-1, keepdims=True)
    

def predict_bnn_gpr(X_train, P_train, X_test):
    """Train the BNN, train the GPR on its mistakes, then predict and correct."""
    model = train_bnn(X_train, P_train)
    test_draws = draw_curves(model, X_test)
    train_curves = draw_curves(model, X_train).mean(axis=0)

    gpr = ResidualGPR().fit(X_train, P_train, train_curves)
    return gpr.correct(X_test, test_draws).mean(axis=0)


if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    X, P, nuclide = load_curves(here / "yield_curves.npz")

    # one example: U-235 left out of training
    test = nuclide == 92235
    model = train_bnn(X[~test], P[~test])
    before = draw_curves(model, X[test]).mean(axis=0)
    gpr = ResidualGPR().fit(X[~test], P[~test], draw_curves(model, X[~test]).mean(axis=0))
    after = gpr.correct(X[test], before)
    print("Learned kernel:", gpr.gp.kernel_)
    for i in range(3):
        print(f"E* = {X[test][i, 2]:5.2f} MeV: A=134 yield {200 * before[i, 69]:.2f} -> {200 * after[i, 69]:.2f}"
              f" (true {200 * P[test][i, 69]:.2f})")

    # the full test
    scores = score_by_nuclide(leave_one_nuclide_out(X, P, nuclide, predict_bnn_gpr), P, nuclide)
    print(f"BNN + GPR: {scores.mean():.3f}")