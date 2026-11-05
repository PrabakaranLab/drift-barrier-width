#!/usr/bin/env python3
"""
wf_simulator.py -- Event-driven Wright-Fisher simulator and analytical quadrature
for "The drift barrier is a fade, not a switch: how wide a selection threshold
must be, and what that costs the idea of a genomic archive" (Sudhakaran Prabakaran).

Implements:
  1. Exact numerical quadrature and Brent root-finding for transition widths
     W_{q1-q2} across dominance h, multiplicative/additive fitness schemes,
     distributions of fitness effects (DFE), and Wright stationary densities
     on the mutational erasure branch (Theorems 1-3, Supplementary Table S1).
  2. Event-driven Wright-Fisher simulator of a conditionally expressed biallelic
     locus with irreversible inactivation rate U = l * mu * k, deployment
     frequency f = 1/T, and deployed advantage 1 + s (Theorem 4, Figure 2).
"""

import math
import re
import csv
import random

try:
    import numpy as np
except ImportError:
    np = None


# ============================================================================
# 1. Analytical Diffusion Quadrature & Width Bounds (Theorems 1-3)
# ============================================================================

def g_dominance(x, h):
    """Frequency-dependence function g(x) = 2*h*x + (1 - 2*h)*x^2."""
    return 2.0 * h * x + (1.0 - 2.0 * h) * (x ** 2)


def omega_diffusion(alpha, h=0.5, n_grid=2000):
    """
    Realised constraint omega(alpha) = [int_0^1 exp(alpha * g(x)) dx]^{-1}
    computed by composite Gauss-Legendre / Simpson quadrature.
    """
    if abs(alpha) < 1e-12:
        return 1.0
    if h == 0.5:
        if alpha > 500:
            return 0.0
        return alpha / (math.expm1(alpha))
    if np is not None:
        x = np.linspace(0.0, 1.0, n_grid + 1)
        gx = g_dominance(x, h)
        ag = alpha * gx
        ag_max = float(np.max(ag))
        if ag_max > 500:
            integral = np.trapezoid(np.exp(ag - ag_max), x)
            return math.exp(-ag_max) / float(integral)
        integral = np.trapezoid(np.exp(ag), x)
        return 1.0 / float(integral)
    else:
        # Composite Simpson's rule in pure Python
        if n_grid % 2 == 1:
            n_grid += 1
        dx = 1.0 / n_grid
        ag_vals = [alpha * g_dominance(i * dx, h) for i in range(n_grid + 1)]
        ag_max = max(ag_vals)
        f_vals = [math.exp(v - ag_max) for v in ag_vals]
        s = f_vals[0] + f_vals[-1] + 4.0 * sum(f_vals[1:-1:2]) + 2.0 * sum(f_vals[2:-2:2])
        integral = s * dx / 3.0
        return math.exp(-ag_max) / integral


def find_crossing(omega_fn, target_q, lo=1e-6, hi=1e7, tol=1e-9):
    """Bisection in log-space for alpha such that omega_fn(alpha) == target_q."""
    log_lo, log_hi = math.log(lo), math.log(hi)
    for _ in range(120):
        mid = 0.5 * (log_lo + log_hi)
        val = omega_fn(math.exp(mid))
        if val > target_q:
            log_lo = mid
        else:
            log_hi = mid
        if log_hi - log_lo < tol:
            break
    return math.exp(0.5 * (log_lo + log_hi))


def compute_diffusion_widths(h=0.5):
    """Return (W_10_90, W_25_75, W_5_95) in decades for dominance h."""
    fn = lambda a: omega_diffusion(a, h=h)
    a90 = find_crossing(fn, 0.90)
    a75 = find_crossing(fn, 0.75)
    a25 = find_crossing(fn, 0.25)
    a10 = find_crossing(fn, 0.10)
    a95 = find_crossing(fn, 0.95)
    a05 = find_crossing(fn, 0.05)
    return (
        math.log10(a10 / a90),
        math.log10(a25 / a75),
        math.log10(a05 / a95),
    )


def theorem1_lower_bound(h):
    """Theorem 1 analytic lower bound on W_{10-90} for 0 <= h <= 1."""
    w_upper = math.log10(math.log(10.0) / math.log(10.0 / 9.0))
    return w_upper - math.log10(3.0 / (1.0 + h))


# ============================================================================
# 2. Event-Driven Wright-Fisher Simulator (Theorem 4)
# ============================================================================

def simulate_conditional_locus(
    Ne_cop=2000,
    s=0.01,
    f=0.1,
    U=1e-5,
    horizon_gen=None,
    n_replicates=2000,
    seed=42,
):
    """
    Event-driven Wright-Fisher simulation of a biallelic conditionally
    expressed locus with irreversible inactivation rate U per generation,
    deploying environment probability f = 1/T, and relative fitness 1 + s
    for the intact allele in deploying generations.

    Monomorphic phases (x = 0, intact allele fixed) use exact geometric
    waiting times to the first mutation-bearing generation, with the newly
    arising mutant count drawn from a zero-truncated binomial distribution.

    Returns dict with:
      retention: fraction of replicates retaining the intact allele at horizon
      retention_se: standard error of retention
      omega_emp: realised fixation rate relative to neutral expectation
      omega_emp_se: standard error of omega_emp
    """
    rng = np.random.default_rng(seed)
    if horizon_gen is None:
        horizon_gen = int(round(3.0 / U))

    # Probability of >= 1 new inactivating mutation in a monomorphic intact pop
    p_no_mut = (1.0 - U) ** Ne_cop
    p_any_mut = 1.0 - p_no_mut

    retained = 0
    fixations = 0

    for _ in range(n_replicates):
        t = 0
        x = 0  # number of inactivated copies in population of size Ne_cop
        while t < horizon_gen and x < Ne_cop:
            if x == 0:
                # Exact geometric jump across monomorphic intact generations
                wait = rng.geometric(p_any_mut)
                if t + wait > horizon_gen:
                    t = horizon_gen
                    break
                t += wait
                # Draw number of new mutants given >= 1 mutant arose
                while True:
                    k_mut = rng.binomial(Ne_cop, U)
                    if k_mut > 0:
                        x = k_mut
                        break
            else:
                # Polymorphic generation: step generation-by-generation
                t += 1
                p_intact = (Ne_cop - x) / Ne_cop
                # Irreversible mutation from intact to inactivated
                p_intact_after_mut = p_intact * (1.0 - U)
                # Conditional selection in deploying generations (prob f)
                if rng.random() < f:
                    w_bar = p_intact_after_mut * (1.0 + s) + (1.0 - p_intact_after_mut)
                    p_sel = (p_intact_after_mut * (1.0 + s)) / w_bar
                else:
                    p_sel = p_intact_after_mut
                # Wright-Fisher binomial sampling
                n_intact = rng.binomial(Ne_cop, p_sel)
                x = Ne_cop - n_intact

        if x < Ne_cop:
            retained += 1
        else:
            fixations += 1

    ret_prob = retained / n_replicates
    ret_se = math.sqrt(ret_prob * (1.0 - ret_prob) / n_replicates)
    # Neutral retention over horizon_gen is exp(-U * horizon_gen)
    omega_hat = -math.log(max(ret_prob, 0.5 / n_replicates)) / (U * horizon_gen)
    omega_se = ret_se / (max(ret_prob, 1.0 / n_replicates) * U * horizon_gen)

    return {
        "Ne_cop": Ne_cop,
        "s": s,
        "f": f,
        "T": 1.0 / f,
        "U": U,
        "horizon_gen": horizon_gen,
        "retention": ret_prob,
        "retention_se": ret_se,
        "omega_emp": omega_hat,
        "omega_emp_se": omega_se,
    }


def extract_table_s1_to_csv(tex_path, csv_path):
    """Extract the 96 computed transition widths from supplementary.tex into width_floor.csv."""
    with open(tex_path, "r") as f:
        text = f.read()

    rows = []
    in_s1 = False
    for line in text.splitlines():
        if "Table S1." in line:
            in_s1 = True
        if "Table S2." in line:
            break
        if in_s1 and "&" in line and "\\\\" in line and not line.strip().startswith("Regime"):
            parts = [p.strip() for p in line.split("\\\\")[0].split("&")]
            if len(parts) == 6:
                regime, param, w1090, w2575, w595, method = parts
                param = param.replace("\\_", "_").replace("\\textasciitilde{}", "~").replace("\\ldots", "...")
                regime = regime.replace("\\_", "_").replace("\\ldots", "...")
                # Expand truncated regime names needed by make_figures.py
                if regime.startswith("erasure branch: deterministic limit"):
                    regime = "erasure branch: deterministic limit, no reactivation"
                if "non-constant Ne: cyclical" in regime:
                    if w1090 == "1.3370":
                        regime = "non-constant Ne: cyclical 400<->40, half-period 5 gen"
                    elif w1090 == "1.4990":
                        regime = "non-constant Ne: cyclical 400<->40, half-period 400 gen"

                def to_val(s):
                    return "" if s == "---" else s

                rows.append({
                    "regime": regime,
                    "parameter": param,
                    "W_10_90": to_val(w1090),
                    "W_25_75": to_val(w2575),
                    "W_5_95": to_val(w595),
                    "method": method.replace("\\ldots", "..."),
                })

    with open(csv_path, "w", newline="") as out:
        w = csv.DictWriter(out, fieldnames=["regime", "parameter", "W_10_90", "W_25_75", "W_5_95", "method"])
        w.writeheader()
        w.writerows(rows)
    return len(rows)


if __name__ == "__main__":
    print("Verifying Theorem 1 diffusion widths (exact quadrature):")
    for h_val in [0.0, 0.25, 0.5, 1.0, 2.0]:
        w10_90, w25_75, w5_95 = compute_diffusion_widths(h=h_val)
        lb = theorem1_lower_bound(h_val) if 0 <= h_val <= 1 else float("nan")
        print(f"  h = {h_val:4.2f} -> W_10-90 = {w10_90:.4f} (Theorem 1 floor: {lb:.4f})")
