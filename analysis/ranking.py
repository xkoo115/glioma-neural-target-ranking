"""Shared, candidate-order-equivariant learning to rank with interval-censored observations."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from scipy.spatial.distance import pdist


class PairRanker:
    """Fit one score per context–candidate descriptor; pair reversal reverses the log odds."""

    def __init__(self, kernel=False, penalty=0.05):
        self.kernel = kernel
        self.penalty = penalty

    def transform(self, values):
        base = (np.asarray(values, float) - self.mean) / self.scale
        if not self.kernel:
            return base
        projected = base @ self.frequency + self.phase
        return np.column_stack([base, np.sqrt(2 / len(self.phase)) * np.cos(projected)])

    def fit(self, values, better, worse, weights):
        better = np.asarray(better, int)
        worse = np.asarray(worse, int)
        if not len(better):
            raise ValueError("No measured training preference")
        training = values[np.unique(np.r_[better, worse])]
        self.mean = training.mean(axis=0)
        self.scale = training.std(axis=0)
        self.scale[self.scale < 1e-9] = 1
        if self.kernel:
            z = np.unique(np.round((training - self.mean) / self.scale, 8), axis=0)
            rng = np.random.default_rng(61125)
            if len(z) > 512:
                z = z[rng.choice(len(z), 512, replace=False)]
            distances = pdist(z)
            positive = distances[distances > 1e-8]
            bandwidth = float(np.median(positive)) if len(positive) else 1.0
            self.frequency = rng.normal(size=(len(self.mean), 48)) / bandwidth
            self.phase = rng.uniform(0, 2 * np.pi, 48)
        # Transform only training rows here so even nuisance properties of held-out rows cannot affect fitting.
        diff = self.transform(values[better]) - self.transform(values[worse])
        wt = np.asarray(weights, float) / np.sum(weights)

        def loss(beta):
            m = diff @ beta
            return (
                wt @ np.logaddexp(0.0, -m) + 0.5 * self.penalty * (beta @ beta),
                -(diff.T @ (wt * expit(-m))) + self.penalty * beta,
            )

        opt = minimize(
            loss,
            np.zeros(diff.shape[1]),
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": 300, "ftol": 1e-12, "gtol": 1e-7},
        )
        if not opt.success:
            raise RuntimeError(opt.message)
        self.coef = opt.x
        return self

    def score(self, values):
        return self.transform(values) @ self.coef

    def snapshot(self):
        d = {
            "kernel": self.kernel,
            "penalty": self.penalty,
            "mean": self.mean.tolist(),
            "scale": self.scale.tolist(),
            "coef": self.coef.tolist(),
        }
        if self.kernel:
            d.update(frequency=self.frequency.tolist(), phase=self.phase.tolist())
        return d

    @classmethod
    def restore(cls, d):
        model = cls(d["kernel"], d["penalty"])
        for k in ["mean", "scale", "coef", "frequency", "phase"]:
            if k in d:
                setattr(model, k, np.array(d[k]))
        return model
