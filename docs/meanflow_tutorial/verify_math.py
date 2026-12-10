"""Independent numerical checks for the tutorial's worked mathematics.

Run on CPU in float64. This does not train or benchmark any published method.
"""

import json
import math
from pathlib import Path

import numpy as np
import torch


def main():
    torch.set_default_dtype(torch.float64)
    checks = {}

    # Example: data N(0, 4), independent prior N(0, 1).
    def variance(t):
        return 4 * (1 - t) ** 2 + t**2

    def velocity(z, t):
        return (5 * t - 4) / variance(t) * z

    def flow(z, r, t):
        return torch.sqrt(variance(r) / variance(t)) * z

    def average(z, r, t):
        return (z - flow(z, r, t)) / (t - r)

    z, r, t = (torch.tensor(x) for x in (1.3, 0.17, 0.91))
    u, du = torch.func.jvp(average, (z, r, t),
                         (velocity(z, t), torch.zeros_like(r), torch.ones_like(t)))
    residual = u + (t - r) * du - velocity(z, t)
    assert residual.abs() < 1e-12
    checks["gaussian_meanflow_identity_abs_error"] = residual.abs().item()

    z, r, t = (torch.tensor(x) for x in (1.0, 0.0, 1.0))
    u, du = torch.func.jvp(average, (z, r, t),
                         (velocity(z, t), torch.zeros_like(r), torch.ones_like(t)))
    assert torch.allclose(torch.stack([u, du, z - u]), torch.tensor([-1.0, 2.0, 2.0]))
    assert (z - velocity(z, t)).item() == 0
    A = torch.func.jacfwd(average, argnums=0)(z, r, t).item()
    b = torch.func.jacfwd(average, argnums=2)(z, r, t).item()
    assert math.isclose(A, -1.0) and math.isclose(b, 3.0)
    assert math.isclose((A - 1)**2 * 4, 16.0)
    checks["gaussian_one_step"] = {"average": u.item(), "total_derivative": du.item(),
                                   "meanflow_endpoint": (z - u).item(),
                                   "euler_endpoint": (z - velocity(z, t)).item(),
                                   "state_jacobian": A, "partial_time": b,
                                   "original_conditional_loss_at_exact_field": (A - 1)**2 * 4,
                                   "imf_conditional_loss_at_exact_field": 4.0}

    z, r, s, t = (torch.tensor(x) for x in (1.1, 0.11, 0.42, 0.93))
    direct = flow(z, r, t)
    composed = flow(flow(z, s, t), r, s)
    assert torch.allclose(direct, composed, atol=1e-12, rtol=0)
    checks["gaussian_composition_abs_error"] = (direct - composed).abs().item()

    # J is 2 x 4; the tutorial does not need to form it during model training.
    def vector_function(z, r, t):
        return torch.stack([z[0] ** 2 + t * z[1] + r, torch.sin(z[0]) + r * t])

    z, r, t = torch.tensor([2.0, 3.0]), torch.tensor(0.2), torch.tensor(0.7)
    tangent = (torch.tensor([1.0, -2.0]), torch.tensor(0.0), torch.tensor(1.0))
    _, jvp = torch.func.jvp(vector_function, (z, r, t), tangent)
    expected = torch.tensor([5.6, math.cos(2.0) + 0.2])
    assert torch.allclose(jvp, expected, atol=1e-12, rtol=0)
    delta = 1e-5
    plus = vector_function(z + delta * tangent[0], r, t + delta)
    minus = vector_function(z - delta * tangent[0], r, t - delta)
    finite_difference = (plus - minus) / (2 * delta)
    assert torch.allclose(jvp, finite_difference, atol=1e-9, rtol=0)
    checks["jvp"] = {"value": jvp.tolist(),
                     "central_difference_max_error": (jvp - finite_difference).abs().max().item()}

    theta = torch.tensor(0.3, requires_grad=True)
    z, r, t, vc = (torch.tensor(x) for x in (1.2, 0.1, 0.8, -0.7))
    prediction = theta * z + t**2 + r
    target = vc - (t - r) * (theta * vc + 2 * t)
    semi_loss = (prediction - target.detach()) ** 2
    full_loss = (prediction - target) ** 2
    semi_gradient = torch.autograd.grad(semi_loss, theta, retain_graph=True)[0]
    full_gradient = torch.autograd.grad(full_loss, theta)[0]
    assert torch.allclose(semi_gradient, 2 * (prediction - target) * z)
    assert not torch.allclose(semi_gradient, full_gradient)
    checks["stop_gradient"] = {"stopped": semi_gradient.item(), "unstopped": full_gradient.item()}

    # AlphaFlow's theoretical 1/alpha scaling gives a semi-gradient limit.
    theta = torch.tensor(0.6, requires_grad=True)
    z, r, t, vc = (torch.tensor(x) for x in (0.8, 0.15, 0.9, -0.4))

    def fn(z, r, t):
        return theta * (z**2 + 0.3 * r + 0.2 * t**2) + 0.1 * z * t

    pred, du = torch.func.jvp(fn, (z, r, t), (vc, torch.zeros_like(r), torch.ones_like(t)))
    mf_loss = (pred - (vc - (t - r) * du).detach()) ** 2
    mf_gradient = torch.autograd.grad(mf_loss, theta)[0].item()
    rows = []
    for alpha in [1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6]:
        s = alpha * r + (1 - alpha) * t
        zs = z - (t - s) * vc
        with torch.no_grad():
            target = alpha * vc + (1 - alpha) * fn(zs, r, s)
        loss = (fn(z, r, t) - target) ** 2 / alpha
        gradient = torch.autograd.grad(loss, theta)[0].item()
        rows.append({"alpha": alpha, "loss_value": loss.item(), "gradient": gradient,
                     "gradient_abs_error": abs(gradient - mf_gradient)})
    assert rows[-1]["gradient_abs_error"] < 2e-6
    assert rows[-1]["loss_value"] < rows[0]["loss_value"] / 1000
    checks["alphaflow_gradient_limit"] = {"meanflow_semi_gradient": mf_gradient, "rows": rows}

    # The alpha=1/2 formula becomes two-half-step composition only when its
    # shift velocity is the first teacher prediction, not the paired velocity.
    h = t - r
    s = (r + t) / 2
    with torch.no_grad():
        first = fn(z, s, t)
        zs = z - (h / 2) * first
        second = fn(zs, r, s)
        endpoint = zs - (h / 2) * second
        alpha_target = 0.5 * first + 0.5 * second
        assert torch.allclose(z - h * alpha_target, endpoint, atol=1e-12, rtol=0)
    checks["shortcut_half_step_endpoint_abs_error"] = (z - h * alpha_target - endpoint).abs().item()

    # Exact finite distribution with covariance Sigma, no Monte Carlo tolerance.
    v = np.array([0.4, -0.2])
    A = np.array([[0.3, -0.7], [0.2, 0.5]])
    b = np.array([0.8, -0.1])
    h = 0.6
    xi = np.array([[a, b_] for a in [-0.5, 0.5] for b_ in [-0.8, 0.8]])
    sigma = xi.T @ xi / len(xi)
    M = h * A - np.eye(2)
    residuals = b + (v + xi) @ M.T
    direct = np.mean(np.sum(residuals**2, axis=1))
    decomposed = np.sum((b + M @ v)**2) + np.trace(M @ sigma @ M.T)
    assert abs(direct - decomposed) < 1e-12
    checks["conditional_meanflow_covariance_identity_abs_error"] = abs(direct - decomposed)
    V = b + h * A @ np.array([0.35, -0.25])
    direct = np.mean(np.sum((V - v - xi)**2, axis=1))
    decomposed = np.sum((V - v)**2) + np.trace(sigma)
    assert abs(direct - decomposed) < 1e-12
    checks["imf_regression_decomposition_abs_error"] = abs(direct - decomposed)

    d, p, c, mse = 3072, 0.5, 1e-3, 2e-4
    summed_loss = d * mse / (d * mse + c)**p
    rescaled_mean_loss = d**(1 - p) * mse / (mse + c / d)**p
    assert math.isclose(summed_loss, rescaled_mean_loss, rel_tol=1e-12)
    checks["sum_mean_adaptive_weight_scaling_abs_error"] = abs(summed_loss - rescaled_mean_loss)

    # A zero field satisfies composition exactly, but fails the Gaussian FM anchor.
    assert velocity(torch.tensor(1.0), torch.tensor(1.0)).item() == 1.0
    checks["zero_field_counterexample"] = {"composition_defect": 0.0,
                                          "squared_velocity_error_at_z1_1": 1.0}
    path = Path(__file__).with_name("math_verification.json")
    path.write_text(json.dumps({"dtype": "float64", "device": "cpu", "checks": checks}, indent=2) + "\n")
    print(f"Passed {len(checks)} independent mathematical checks; wrote {path}")
    print(json.dumps(checks["alphaflow_gradient_limit"], indent=2))


if __name__ == "__main__":
    main()
