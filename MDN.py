from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from baseline_score import MASSES, copy_nearest, leave_one_nuclide_out, load_curves, score_by_nuclide

class MDN(nn.Module):

    def __init__(self, x_mean, x_std, hidden=32, layer=nn.Linear):
        super().__init__()
        self.register_buffer("x_mean", torch.tensor(x_mean, dtype=torch.float32))
        self.register_buffer("x_std", torch.tensor(x_std, dtype=torch.float32))
        self.register_buffer("masses", torch.tensor(MASSES, dtype=torch.float32))
        self.register_buffer("heavy_start", torch.tensor([134.0, 140.0, 146.0]))

        self.layer1 = layer(3, hidden)
        self.layer2 = layer(hidden, hidden)
        self.output = layer(hidden, 12)

    def mixture(self, X):
        """Turn the inputs into log-weights, centres and widths, each of shape (n, 7)."""
        h = (X - self.x_mean) / self.x_std
        h = torch.tanh(self.layer1(h))
        h = torch.tanh(self.layer2(h))
        raw = self.output(h)

        # 4 weights: one symmetric Gaussian, then three light/heavy pairs
        log_w = torch.log_softmax(raw[:, 0:4], dim=1)
        log_w_sym = log_w[:, 0:1]
        log_w_pair = log_w[:, 1:4] - np.log(2)

        # 3 heavy centres and nu (number of neutrons after fission); the light centres follow from mass conservation
        heavy = self.heavy_start + 8 * torch.tanh(raw[:, 4:7])
        nu = 8 * torch.sigmoid(raw[:, 7:8])
        total = X[:, 1:2] + 1 - nu
        light = total - heavy

        # 4 widths
        width_sym = 4 + 16 * torch.sigmoid(raw[:, 8:9])
        width_pair = 1.5 + 10.5 * torch.sigmoid(raw[:, 9:12])

        log_weights = torch.cat([log_w_sym, log_w_pair, log_w_pair], dim=1)
        centres = torch.cat([total / 2, heavy, light], dim=1)
        widths = torch.cat([width_sym, width_pair, width_pair], dim=1)
        return log_weights, centres, widths

    def forward(self, X):
        """Log-probability of every mass, shape (n, 108)."""
        log_weights, centres, widths = self.mixture(X)
        z = (self.masses[None, :, None] - centres[:, None, :]) / widths[:, None, :]
        log_gauss = -0.5 * z**2 - torch.log(widths[:, None, :]) - 0.5 * np.log(2 * np.pi)
        log_p = torch.logsumexp(log_weights[:, None, :] + log_gauss, dim=2)
        return torch.log_softmax(log_p, dim=1)

def mdn_loss(log_p, P):
        """Yield-weighted negative log-likelihood, averaged over the curves."""
        return -(P * log_p).sum(dim=1).mean()

def train_mdn(X, P, steps=1500, lr=5e-3, seed=0):
    torch.manual_seed(seed)
    model = MDN(X.mean(axis=0), X.std(axis=0))
    X = torch.tensor(X, dtype=torch.float32)
    P = torch.tensor(P, dtype=torch.float32)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps)
    for step in range(steps):
        loss = mdn_loss(model(X), P)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()
    return model

def predict_mdn(X_train, P_train, X_test):
    """Train on the training curves, then predict the test curves."""
    model = train_mdn(X_train, P_train)
    with torch.no_grad():
        log_p = model(torch.tensor(X_test, dtype=torch.float32))
    return log_p.exp().numpy()

if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    X, P, nuclide = load_curves(here / "yield_curves.npz")

    copy_scores = score_by_nuclide(leave_one_nuclide_out(X, P, nuclide, copy_nearest), P, nuclide)
    mdn_scores = score_by_nuclide(leave_one_nuclide_out(X, P, nuclide, predict_mdn), P, nuclide)

    print(f"Copy nearest: {copy_scores.mean():.3f}")
    print(f"MDN:          {mdn_scores.mean():.3f}")
    print(f"MDN wins on {(mdn_scores < copy_scores).sum()} of {len(mdn_scores)} nuclides")
