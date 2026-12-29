from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from baseline_score import leave_one_nuclide_out, load_curves, score_by_nuclide
from MDN import MDN, mdn_loss


class BayesLinear(nn.Module):
    """Every weight and bias is a Gaussian instead of one number - variational inference."""

    def __init__(self, n_in, n_out):
        super().__init__()
        limit = 1 / n_in**0.5
        self.weight_mean = nn.Parameter(torch.empty(n_out, n_in).uniform_(-limit, limit))
        self.bias_mean = nn.Parameter(torch.empty(n_out).uniform_(-limit, limit))
        self.weight_rho = nn.Parameter(torch.full((n_out, n_in), -4.0))
        self.bias_rho = nn.Parameter(torch.full((n_out,), -4.0))

    def forward(self, x):
        weight_sd = F.softplus(self.weight_rho)
        bias_sd = F.softplus(self.bias_rho)
        weight = self.weight_mean + weight_sd * torch.randn_like(weight_sd)
        bias = self.bias_mean + bias_sd * torch.randn_like(bias_sd)
        return F.linear(x, weight, bias)

    def kl(self):
        """Kullback-Liebler divergence - how far this layer's weights have moved from the prior."""
        return (gaussian_kl(self.weight_mean, F.softplus(self.weight_rho))
                + gaussian_kl(self.bias_mean, F.softplus(self.bias_rho)))
    

def gaussian_kl(mean, sd, prior_sd=1.0):
    """KL divergence from N(mean, sd^2) to the prior N(0, prior_sd^2), summed over all weights."""
    prior_sd = torch.tensor(prior_sd)
    return (torch.log(prior_sd / sd) + (sd**2 + mean**2) / (2 * prior_sd**2) - 0.5).sum()


def total_kl(model):
    return model.layer1.kl() + model.layer2.kl() + model.output.kl()


def train_bnn(X, P, steps=1500, lr=5e-3, n_eff=3000, seed=0):
    torch.manual_seed(seed)
    model = MDN(X.mean(axis=0), X.std(axis=0), layer=BayesLinear)
    X = torch.tensor(X, dtype=torch.float32)
    P = torch.tensor(P, dtype=torch.float32)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps)
    for step in range(steps):
        warmup = min(1.0, step / (0.3 * steps))
        loss = mdn_loss(model(X), P) + warmup * total_kl(model) / (n_eff * len(X))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        scheduler.step()
    return model


def draw_curves(model, X, draws=100):
    """Run the network many times. Returns shape (draws, n, 108)."""
    X = torch.tensor(X, dtype=torch.float32)
    with torch.no_grad():
        return torch.stack([model(X).exp() for _ in range(draws)]).numpy()


def predict_bnn(X_train, P_train, X_test):
    """Train on the training curves, then return the average of 100 predictions."""
    model = train_bnn(X_train, P_train)
    return draw_curves(model, X_test).mean(axis=0)


if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    X, P, nuclide = load_curves(here / "yield_curves.npz")

    # one example with its spread: U-235 left out of training
    test = nuclide == 92235
    model = train_bnn(X[~test], P[~test])
    curves = 200 * draw_curves(model, X[test])
    for i in range(3):
        at_134 = curves[:, i, 134 - 65]
        print(f"E* = {X[test][i, 2]:5.2f} MeV: A=134 yield {at_134.mean():.2f} +/- {at_134.std():.2f}"
              f" (true {200 * P[test][i, 134 - 65]:.2f})")

    # the full test
    scores = score_by_nuclide(leave_one_nuclide_out(X, P, nuclide, predict_bnn), P, nuclide)
    print(f"BNN: {scores.mean():.3f}")