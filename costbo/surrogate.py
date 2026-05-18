"""
costbo-tune.costbo.surrogate
============================

Gaussian Process surrogate over the knob space. We use scikit-learn's
GaussianProcessRegressor with a Matern(5/2) kernel for portability across
environments that may not have GPyTorch / BoTorch installed.

When BoTorch is available, the `BoTorchGP` adapter below provides a
gpytorch-backed alternative with full auto-diff. The optimiser picks
between them via the `engine=` config flag.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, ConstantKernel, WhiteKernel


# ====================================================================== #
# sklearn-backed GP (default; cheap, CPU-only, no torch needed)
# ====================================================================== #
class SklearnGP:
    """Thin wrapper over sklearn GaussianProcessRegressor.

    Kernel: ConstantKernel * Matern(nu=5/2) + WhiteKernel for noise.
    Hyperparameters re-optimised on every `fit` call via marginal-likelihood
    maximisation (sklearn default).
    """

    def __init__(self, length_scale: float = 1.0,
                 noise_level: float = 1e-4,
                 n_restarts_optimizer: int = 5,
                 random_state: int = 0) -> None:
        kernel = (ConstantKernel(1.0, (1e-3, 1e3))
                  * Matern(length_scale=length_scale, nu=2.5)
                  + WhiteKernel(noise_level=noise_level,
                                noise_level_bounds=(1e-6, 1e-1)))
        self.gp = GaussianProcessRegressor(
            kernel=kernel,
            normalize_y=True,
            n_restarts_optimizer=n_restarts_optimizer,
            random_state=random_state,
        )
        self._is_fitted = False

    def fit(self, X: np.ndarray, y: np.ndarray) -> "SklearnGP":
        if X.ndim != 2:
            raise ValueError(f"X must be 2-D; got shape {X.shape}")
        self.gp.fit(X, y)
        self._is_fitted = True
        return self

    def predict(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if not self._is_fitted:
            raise RuntimeError("SklearnGP.predict called before fit().")
        mu, sigma = self.gp.predict(X, return_std=True)
        return mu, sigma


# ====================================================================== #
# BoTorch-backed GP (optional, for gradient-based acquisition)
# ====================================================================== #
try:
    import torch
    from botorch.models import SingleTaskGP
    from botorch.fit import fit_gpytorch_mll
    from gpytorch.mlls import ExactMarginalLogLikelihood

    class BoTorchGP:
        """SingleTaskGP wrapper with auto-fit on each `fit` call."""

        def __init__(self) -> None:
            self.model: Optional["SingleTaskGP"] = None

        def fit(self, X: np.ndarray, y: np.ndarray) -> "BoTorchGP":
            X_t = torch.as_tensor(X, dtype=torch.double)
            y_t = torch.as_tensor(y, dtype=torch.double).unsqueeze(-1)
            self.model = SingleTaskGP(X_t, y_t)
            mll = ExactMarginalLogLikelihood(
                self.model.likelihood, self.model
            )
            fit_gpytorch_mll(mll)
            return self

        def predict(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            if self.model is None:
                raise RuntimeError("BoTorchGP.predict called before fit().")
            X_t = torch.as_tensor(X, dtype=torch.double)
            self.model.eval()
            with torch.no_grad():
                posterior = self.model.posterior(X_t)
                mu = posterior.mean.squeeze(-1).cpu().numpy()
                sigma = posterior.variance.sqrt().squeeze(-1).cpu().numpy()
            return mu, sigma

except ImportError:  # pragma: no cover
    BoTorchGP = None  # type: ignore


__all__ = ["SklearnGP", "BoTorchGP"]
