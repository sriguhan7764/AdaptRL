"""
Conjugate Gradient (CG) and Fisher-vector product utilities for natural-gradient
and TRPO-style meta-RL.

Background
──────────
MAML's outer update uses vanilla gradient descent (Adam), which treats all
parameter directions equally.  The natural gradient pre-conditions by the
inverse Fisher information matrix F⁻¹, giving a parameter update that is
invariant to reparameterisation:

    θ ← θ - α · F⁻¹ · ∇L(θ)

Computing F⁻¹ · g exactly costs O(|θ|²) in memory and O(|θ|³) to invert,
which is infeasible for neural networks.  Instead, we solve the linear system

    F · x = g

with the Conjugate Gradient method, which only requires matrix-vector products
F · v for arbitrary vectors v.

Fisher-vector products via Hessian-of-KL
─────────────────────────────────────────
For a stochastic policy π_θ, the Fisher matrix F is the Hessian of the
expected KL divergence:

    F(θ) = E_{s~d^π}[ ∇²_θ KL(π_θ_old(·|s) ‖ π_θ(·|s)) ]  (evaluated at θ=θ_old)

We compute F·v without materialising F using PyTorch's double-backward trick:

    1. Compute KL = mean_s[ KL(π_old(·|s) ‖ π(·|s)) ]
    2. kl_grad = torch.autograd.grad(KL, θ, create_graph=True)
    3. kl_v = dot(kl_grad, v)            # directional derivative of KL
    4. Fv = torch.autograd.grad(kl_v, θ)  # Hessian-vector product

This costs two backward passes — the same order as computing the gradient of
the surrogate objective.

Conjugate Gradient
──────────────────
We solve F·x = g via CG (Hestenes & Stiefel, 1952):

    x₀ = 0
    r₀ = g - F·x₀ = g
    p₀ = r₀
    for k = 0, 1, ..., K-1:
        α_k = rᵏᵀrᵏ / pᵏᵀFpᵏ
        x_{k+1} = x_k + α_k · p_k
        r_{k+1} = r_k - α_k · F·p_k
        β_k = r_{k+1}ᵀr_{k+1} / rᵏᵀrᵏ
        p_{k+1} = r_{k+1} + β_k · p_k

For neural networks the Fisher is not exactly PSD due to finite samples and
approximation errors; we add a damping term δ·I to ensure positive definiteness:
    F̃ = F + δ·I

The CG residual ‖r_k‖₂ / ‖r₀‖₂ is tracked for convergence monitoring.

References
──────────
- Hestenes & Stiefel (1952): "Methods of Conjugate Gradients for Solving Linear Systems"
- Schulman et al. (2015): "Trust Region Policy Optimization" (TRPO)
- Finn et al. (2017): "Model-Agnostic Meta-Learning" (MAML)
- Rajeswaran et al. (2019): "Meta-Learning with Implicit Gradients" (iMAML)
"""

import logging
from typing import Callable, Dict, List, Optional, Tuple

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Fisher-vector product
# ---------------------------------------------------------------------------

def fisher_vector_product(
    policy: nn.Module,
    obs: torch.Tensor,
    old_action_dists: List[torch.distributions.Distribution],
    vector: List[torch.Tensor],
    damping: float = 1e-3,
) -> List[torch.Tensor]:
    """
    Compute F·v where F is the empirical Fisher of KL(π_old ‖ π_θ) and v is
    a vector in the same shape as the policy parameters.

    Uses the double-backward trick to avoid materialising F.

    Args:
        policy: Current policy π_θ.
        obs: Observation batch ``(N, obs_dim)``.
        old_action_dists: Action distributions under the old policy π_old.
            Must be constructed *outside* the computation graph (detached).
        vector: List of tensors matching ``policy.parameters()`` in shape.
        damping: Tikhonov regularisation δ added to the diagonal of F.

    Returns:
        List of tensors F̃·v = (F + δI)·v, same shapes as ``vector``.
    """
    # Forward pass under current policy to get new distributions
    new_dist, _ = policy(obs)

    # Compute mean KL: KL(π_old(·|s) ‖ π_new(·|s)) averaged over the batch.
    # We compute KL of the new distribution FROM the old one (reversed KL used
    # in NPG/TRPO).  PyTorch distributions define kl_divergence as KL(p‖q).
    kl = torch.mean(
        torch.stack([
            torch.distributions.kl_divergence(old_d, new_dist)
            for old_d in old_action_dists
        ])
    )

    # First backward: gradient of KL w.r.t. policy parameters
    params = list(policy.parameters())
    kl_grads = torch.autograd.grad(
        kl, params, create_graph=True, retain_graph=True
    )

    # Directional derivative: ∂KL/∂θ · v (a scalar)
    kl_v = sum(
        (g * v).sum()
        for g, v in zip(kl_grads, vector)
        if g is not None
    )

    # Second backward: Hessian-vector product F·v = ∂²KL/∂θ² · v
    fvp = torch.autograd.grad(kl_v, params, retain_graph=False)

    # Add damping: F̃·v = F·v + δ·v
    damped = [
        fv + damping * v
        for fv, v in zip(fvp, vector)
    ]
    return damped


# ---------------------------------------------------------------------------
# Flat parameter utilities
# ---------------------------------------------------------------------------

def flatten_params(tensors: List[torch.Tensor]) -> torch.Tensor:
    """Concatenate a list of tensors into a single 1-D vector."""
    return torch.cat([t.reshape(-1) for t in tensors])


def unflatten_like(flat: torch.Tensor, reference: List[torch.Tensor]) -> List[torch.Tensor]:
    """Split a flat vector back into tensors matching ``reference`` shapes."""
    out, offset = [], 0
    for ref in reference:
        numel = ref.numel()
        out.append(flat[offset : offset + numel].reshape(ref.shape))
        offset += numel
    return out


# ---------------------------------------------------------------------------
# Conjugate Gradient solver
# ---------------------------------------------------------------------------

def conjugate_gradient(
    Av_fn: Callable[[List[torch.Tensor]], List[torch.Tensor]],
    b: List[torch.Tensor],
    x0: Optional[List[torch.Tensor]] = None,
    max_iter: int = 10,
    tol: float = 1e-10,
    verbose: bool = False,
) -> Tuple[List[torch.Tensor], Dict[str, float]]:
    """
    Solve the linear system Ax = b using the Conjugate Gradient method.

    ``Av_fn`` is a callable that computes the matrix-vector product A·v for
    any vector v (in the same list-of-tensors format as ``b``).  A is assumed
    to be symmetric positive definite (enforced via damping in Fisher-VP).

    Convergence criterion:  ‖r_k‖₂ / ‖r₀‖₂ < tol

    Args:
        Av_fn: Callable ``(v: List[Tensor]) -> List[Tensor]`` computing A·v.
        b: Right-hand side, list of tensors.
        x0: Initial guess; defaults to all-zeros.
        max_iter: Maximum CG iterations (typically 10–20 for TRPO/iMAML).
        tol: Relative residual tolerance for early termination.
        verbose: Log residual norm at each iteration.

    Returns:
        x: Solution list of tensors.
        info: Dict with ``residual_norm`` (final), ``num_iters``, ``converged``.
    """
    # Work with flat 1-D representations for arithmetic simplicity
    b_flat = flatten_params(b)
    x_flat = torch.zeros_like(b_flat) if x0 is None else flatten_params(x0).clone()

    def _Av_flat(v_flat: torch.Tensor) -> torch.Tensor:
        v_list = unflatten_like(v_flat, b)
        Av_list = Av_fn(v_list)
        return flatten_params(Av_list)

    # Initialise residual and search direction
    r = b_flat - _Av_flat(x_flat)
    p = r.clone()
    r_dot_r = torch.dot(r, r)
    r0_norm = r_dot_r.sqrt().item()

    if r0_norm < 1e-14:
        # Already at the solution
        return unflatten_like(x_flat, b), {"residual_norm": 0.0, "num_iters": 0, "converged": True}

    final_residual = r0_norm
    converged = False

    for k in range(max_iter):
        Ap = _Av_flat(p)
        pAp = torch.dot(p, Ap)

        if pAp.abs() < 1e-14:
            logger.warning("CG: pᵀAp ≈ 0 at iteration %d — stopping.", k)
            break

        alpha = r_dot_r / pAp
        x_flat = x_flat + alpha * p
        r = r - alpha * Ap
        r_dot_r_new = torch.dot(r, r)

        residual_rel = (r_dot_r_new.sqrt() / r0_norm).item()
        if verbose:
            logger.debug("CG iter %d: ‖r‖/‖r₀‖ = %.6f", k, residual_rel)

        if residual_rel < tol:
            final_residual = residual_rel
            converged = True
            break

        beta = r_dot_r_new / r_dot_r
        p = r + beta * p
        r_dot_r = r_dot_r_new
        final_residual = residual_rel

    info = {
        "residual_norm": final_residual,
        "num_iters": k + 1,
        "converged": converged,
    }
    return unflatten_like(x_flat, b), info


# ---------------------------------------------------------------------------
# Natural gradient MAML step
# ---------------------------------------------------------------------------

class NaturalGradientMAML:
    """
    MAML outer-loop update using the natural gradient (F⁻¹·g) instead of
    the vanilla gradient g.

    The natural gradient corresponds to the steepest ascent direction in the
    space of distributions (Fisher-Rao metric), making the update invariant
    to the parameterisation of the policy network.

    Algorithm:
      1. Compute meta-gradient g = ∇_θ Σ_T L_T(θ'_T)  (same as vanilla MAML)
      2. Solve F·x = g  using CG with Fisher-VP  (F = empirical Fisher of KL)
      3. θ ← θ - α · x

    Args:
        policy: The meta-policy.
        meta_lr: Step size for the natural gradient update.
        cg_iters: CG iterations (typically 10).
        cg_damping: Tikhonov damping δ to ensure F is PSD.
        max_kl: Maximum KL constraint (for TRPO-style line search).  If None,
            no line search is performed.
    """

    def __init__(
        self,
        policy: nn.Module,
        meta_lr: float = 0.01,
        cg_iters: int = 10,
        cg_damping: float = 1e-3,
        max_kl: Optional[float] = None,
    ) -> None:
        self.policy = policy
        self.meta_lr = meta_lr
        self.cg_iters = cg_iters
        self.cg_damping = cg_damping
        self.max_kl = max_kl

    def step(
        self,
        meta_grads: List[torch.Tensor],
        obs_batch: torch.Tensor,
        old_dists: List[torch.distributions.Distribution],
    ) -> Dict[str, float]:
        """
        Apply one natural gradient meta-update.

        Args:
            meta_grads: List of gradients matching ``policy.parameters()``.
            obs_batch: Observations for Fisher estimation, shape ``(N, obs_dim)``.
            old_dists: Old policy distributions (detached) for KL computation.

        Returns:
            Dict with CG convergence info and effective step size.
        """
        params = list(self.policy.parameters())

        def fvp(v: List[torch.Tensor]) -> List[torch.Tensor]:
            return fisher_vector_product(
                self.policy, obs_batch, old_dists, v, damping=self.cg_damping
            )

        # Solve F·x = g  (natural gradient direction)
        nat_grads, cg_info = conjugate_gradient(
            Av_fn=fvp,
            b=meta_grads,
            max_iter=self.cg_iters,
        )

        # Optional: compute the effective step size satisfying KL ≤ max_kl
        # by scaling: if xᵀFx = 2·max_kl, then scale = √(2·max_kl / xᵀFx)
        step_size = self.meta_lr
        if self.max_kl is not None:
            Fng = fvp(nat_grads)
            ng_flat = flatten_params(nat_grads)
            Fng_flat = flatten_params(Fng)
            ng_Fng = torch.dot(ng_flat, Fng_flat).item()
            if ng_Fng > 1e-14:
                step_size = min(self.meta_lr, (2.0 * self.max_kl / ng_Fng) ** 0.5)
                logger.debug(
                    "TRPO step size: %.6f  (xᵀFx=%.6f, max_kl=%.6f)",
                    step_size, ng_Fng, self.max_kl,
                )

        # Apply parameter update: θ ← θ - step_size · x
        with torch.no_grad():
            for p, ng in zip(params, nat_grads):
                p.data.sub_(step_size * ng)

        cg_info["step_size"] = step_size
        return cg_info
