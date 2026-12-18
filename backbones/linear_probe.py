"""Linear probe on visual tokens: a class-weighted, L2-regularised logistic regression fitted with L-BFGS.

`Probe.fit` standardises the token features with the statistics of the fitting set and labels a token positive
when it holds at least one pixel of the target. `Probe.scores` returns one score per token. `Probe.pointing`
tests whether the highest-scoring token of a slice lies on the target, scored over all tokens of the slice.
"""
import numpy as np
import torch


def fit_logreg(X, y, epochs=400, lr=0.1, l2=1e-3, seed=0):
    torch.manual_seed(seed)
    Xt = torch.tensor(X, dtype=torch.float32); yt = torch.tensor(y, dtype=torch.float32)
    w = torch.zeros(X.shape[1], requires_grad=True); b = torch.zeros(1, requires_grad=True)
    pos = float(yt.sum()); neg = float((1 - yt).sum())
    wt = torch.where(yt > 0, neg / max(pos, 1.0), 1.0)
    opt = torch.optim.LBFGS([w, b], max_iter=epochs, history_size=20, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        z = Xt @ w + b
        loss = torch.nn.functional.binary_cross_entropy_with_logits(z, yt, weight=wt) + l2 * (w ** 2).sum()
        loss.backward()
        return loss
    opt.step(closure)
    return w.detach().numpy(), float(b.detach())


class Probe:
    def fit(self, X, y):
        """X [n, T, d], y [n, T] target pixel counts per token. Standardised with the statistics of X."""
        Xf = X.reshape(-1, X.shape[-1]).astype(np.float32)
        self.mu, self.sd = Xf.mean(0), Xf.std(0) + 1e-6
        self.w, self.b = fit_logreg((Xf - self.mu) / self.sd, (y.reshape(-1) > 0).astype(np.float32))
        return self

    def scores(self, X):
        return ((X.astype(np.float32) - self.mu) / self.sd) @ self.w + self.b      # [n, T]

    def pointing(self, X, y):
        """Per-slice hit (argmax token on the target); slices with no target token are excluded."""
        s = self.scores(X)
        has = y.sum(1) > 0
        hits = y[np.arange(len(y)), s.argmax(1)] > 0
        return hits[has], has
