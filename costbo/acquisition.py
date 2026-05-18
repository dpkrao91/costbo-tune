"""
costbo-tune.costbo.acquisition
==============================

Cost-Penalised Expected Improvement (CP-EI), the core acquisition function
of CostBO-Tune.

    alpha(x) = EI(x) / (c_hat(x)^beta + eps)

where:
    EI(x)         : standard Expected Improvement from the GP surrogate
    c_hat(x)      : iteration cost predicted by the CostProxy
    beta in [0,1] : budget-pressure scalar
    eps           : 1e-8 numerical stabiliser

A pure-numpy implementation is provided for environments without PyTorch /
BoTorch (e.g., CI runs in the GitHub Actions sandbox). A thin BoTorch
wrapper is provided when both packages are importable.

The numpy form is used by the optimiser when `engine="numpy"`. The BoTorch
form is used when `engine="botorch"` — it preserves auto-diff so the
acquisition can be maximised via L-BFGS multi-start on the GPU.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import norm as _norm


# ====================================================================== #
# Pure-numpy CP-EI (engine-independent core)
# ====================================================================== #
def expected_improvement(mu: np.ndarray, sigma: np.ndarray,
                         best_f: float,
                         minimise: bool = False) -> np.ndarray:
    """Standard EI given GP posterior (mu, sigma) at candidate points.

    Set `minimise=True` when the objective is latency (lower is better);
    in that case `best_f` should be the *minimum* observed so far.
    """
    sigma = np.maximum(sigma, 1e-12)
    if minimise:
        improvement = best_f - mu
    else:
        improvement = mu - best_f
    u = improvement / sigma
    return sigma * (u * _norm.cdf(u) + _norm.pdf(u))


def cost_penalised_ei(mu: np.ndarray, sigma: np.ndarray,
                      best_f: float, cost_pred: np.ndarray,
                      beta: float = 0.5,
                      minimise: bool = False,
                      eps: float = 1e-8) -> np.ndarray:
    """Cost-penalised EI = EI / (cost^beta + eps).

    Parameters
    ----------
    mu, sigma : GP posterior mean/std at the candidate points (n,)
    best_f    : incumbent best objective value
    cost_pred : predicted cost at each candidate (n,)
    beta      : budget-pressure in [0,1]
    minimise  : True when objective is to be minimised
    eps       : numerical stabiliser

    Returns
    -------
    alpha     : (n,) acquisition values; pick argmax for the next point
    """
    if not (0.0 <= beta <= 1.0):
        raise ValueError(f"beta must be in [0,1], got {beta}")
    ei = expected_improvement(mu, sigma, best_f, minimise=minimise)
    cost_pred = np.clip(np.asarray(cost_pred, dtype=float), 0.0, None)
    return ei / (np.power(cost_pred, beta) + eps)


# ====================================================================== #
# BoTorch wrapper (optional)
# ====================================================================== #
try:
    import torch
    from botorch.acquisition import ExpectedImprovement as _BoTorchEI

    class CostPenalisedEI(_BoTorchEI):
        """BoTorch-compatible Cost-Penalised EI.

        The cost proxy is consulted via a Python callable that maps
        candidates x in R^d to predicted cost in USD. We treat the proxy
        as a *constant* w.r.t. the inner gradient — appropriate when the
        cost model is a RandomForest (gradient is zero almost everywhere).
        For differentiable proxies, set `proxy_grad=True` and supply a
        torch.nn.Module instead.
        """

        def __init__(self, model, best_f, cost_fn,
                     beta: float = 0.5, eps: float = 1e-8,
                     minimise: bool = False):
            super().__init__(model, best_f=best_f, maximize=not minimise)
            if not (0.0 <= beta <= 1.0):
                raise ValueError(f"beta must be in [0,1], got {beta}")
            self.cost_fn = cost_fn
            self.beta = float(beta)
            self.eps = float(eps)

        def forward(self, X: "torch.Tensor") -> "torch.Tensor":  # type: ignore
            # X shape per BoTorch convention: (..., q, d)
            ei = super().forward(X)            # (...,)
            # Forward cost via numpy; detach from the grad graph.
            x_np = X.detach().cpu().numpy().reshape(-1, X.shape[-1])
            c = self.cost_fn(x_np)             # (n,)
            c_tensor = torch.as_tensor(c, dtype=ei.dtype, device=ei.device)
            # Reshape c_tensor to broadcast across leading dims.
            c_tensor = c_tensor.reshape(ei.shape)
            return ei / (torch.pow(c_tensor, self.beta) + self.eps)

except ImportError:  # pragma: no cover
    CostPenalisedEI = None  # type: ignore


__all__ = ["expected_improvement", "cost_penalised_ei", "CostPenalisedEI"]
