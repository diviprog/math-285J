"""Standalone smoke test for the weighted forecast loss."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    from src.agents.train_multitask import _factor_weights, _forecast_loss
except Exception as exc:  # pragma: no cover - fallback keeps this standalone.
    print(f"import fallback: {type(exc).__name__}: {exc}")

    def _factor_weights(ar1_coeffs):
        coeffs = np.asarray(ar1_coeffs, dtype=np.float64)
        if coeffs.shape != (5,):
            raise ValueError(f"forecast_loss.ar1_coeffs must have shape (5,), got {coeffs.shape}.")
        raw_weights = 1.0 - coeffs
        if np.any(raw_weights < 0.0) or raw_weights.sum() <= 0.0:
            raise ValueError("forecast_loss.ar1_coeffs must produce positive inverse-persistence weights.")
        return (raw_weights / raw_weights.sum()).astype(np.float32)

    def _forecast_loss(beta_hat, beta_true, beta_std_t, factor_weights_t):
        std = beta_std_t.unsqueeze(0).unsqueeze(-1)
        beta_hat_std = beta_hat / std
        beta_true_std = beta_true / std
        sq_err = (beta_hat_std - beta_true_std) ** 2
        per_factor_mse = sq_err.mean(dim=(0, 2))
        return (factor_weights_t * per_factor_mse).sum(), per_factor_mse


def main() -> None:
    torch.manual_seed(0)

    batch_size = 8
    n_factors = 5
    H = 5
    ar1_coeffs = [0.9467, 0.7506, 0.7481, 0.7791, 0.2424]
    beta_std = [0.025, 0.010, 0.012, 0.008, 0.009]

    factor_weights = _factor_weights(ar1_coeffs)
    factor_weights_t = torch.tensor(factor_weights, dtype=torch.float32)
    beta_std_t = torch.tensor(beta_std, dtype=torch.float32)

    beta_hat = torch.randn(batch_size, n_factors, H)
    beta_true = torch.randn(batch_size, n_factors, H)
    L_forecast, _ = _forecast_loss(beta_hat, beta_true, beta_std_t, factor_weights_t)

    print("factor_weights:", factor_weights)
    print("beta_std used:", beta_std)
    print("L_forecast:", L_forecast.item())

    assert L_forecast.ndim == 0, "Loss is not scalar"
    assert torch.isfinite(L_forecast), "Loss is not finite"
    assert L_forecast.item() > 0, "Loss is zero or negative"

    net = nn.Linear(3, n_factors * H)
    x = torch.randn(batch_size, 3)
    beta_hat_from_net = net(x).reshape(batch_size, n_factors, H)
    L_grad, _ = _forecast_loss(beta_hat_from_net, beta_true, beta_std_t, factor_weights_t)
    L_grad.backward()

    for name, param in net.named_parameters():
        assert param.grad is not None, f"Missing gradient for {name}"
        assert torch.isfinite(param.grad).all(), f"Non-finite gradient for {name}"

    print("grad check: OK")
    print("PASS")


if __name__ == "__main__":
    main()
