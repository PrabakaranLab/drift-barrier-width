# The drift barrier is a fade, not a switch: how wide a selection threshold must be, and what that costs the idea of a genomic archive

**Author:** Sudhakaran Prabakaran (NonExomics, Inc. & Northeastern University)  
**Correspondence:** `s.prabakaran@northeastern.edu`

---

## Overview

Across evolutionary biology and comparative genomics, Ohta's nearly-neutral condition ($2N_e s > 1$) is routinely invoked as a dividing line separating functional sequences maintained by natural selection from neutrally decaying DNA. This repository contains the theoretical quadrature scripts, event-driven Wright–Fisher simulator, figure-generation scripts, and computed transition-width tables accompanying the manuscript:

> **The drift barrier is a fade, not a switch: how wide a selection threshold must be, and what that costs the idea of a genomic archive**

### Key Theoretical & Empirical Results

1. **Theorem 1 (Universal Two-Sided Width Bound):** For any one-locus diffusion governed by a single scalar selection parameter $\alpha = 2N_e \sigma$ with frequency-dependence function $g(x)$ satisfying $\bar{g} = \int_0^1 g(x)\,dx > 0$ and $g_{\max} = \operatorname*{ess\,sup} g < \infty$, convexity confines the $10\text{--}90\%$ transition in realised constraint $\omega(\alpha)$ to:
   $$1.3395 - \log_{10}\!\left(\frac{g_{\max}}{\bar{g}}\right) \;\le\; W_{10\text{--}90} \;\le\; 1.3395\text{ decades}$$
   Across the biologically standard class ($0 \le h \le 1$, haploid or diploid, multiplicative or additive fitness, conservative population structure, and linked background selection), $W_{10\text{--}90}$ is confined to **$0.862\text{--}1.340$ decades** ($1.2418$ decades, or a $17.5$-fold window, for semidominance $h = 1/2$).

2. **Theorem 2 (Heterogeneity Broadening):** Because $u \mapsto -\mathrm{d}\omega(e^u)/\mathrm{d}u$ is log-concave, any independent multiplicative heterogeneity $C$ in $\alpha$ (across the distribution of fitness effects, $N_e$, background selection, or proxy error) strictly widens every interquantile range of $\omega_C(\alpha) = \mathbb{E}[\omega(C\alpha)]$ in the dispersive order.

3. **Theorem 3 (Mutational Erasure Saddle-Node Fold):** In unidirectional mutation–selection balance with inactivation rate $U$ and $r = \bar{s}/U$, the equilibrium functional frequency $\hat{p}$ undergoes a saddle-node fold for dominant inactivating alleles ($h > 2/3$) at $r_{\mathrm{fold}} = 4(2h-1)/h^2$, smoothed by finite-$N_e$ drift and reversion to $\sim 0.355$ decades as $\theta_U = 4N_e U \to \infty$.

4. **Theorem 4 (Deployment-Interval Ceiling):** For a conditionally expressed element of length $\ell$ deployed in a fraction $f = 1/T$ of generations with deployed advantage $1+s$ and inactivation rate $U = \ell \mu k$, evolutionary maintenance requires:
   $$T \;<\; T_{\max} \;=\; \min\bigl\{\,2N_e\ln(1+s),\ \ln(1+s)/(2\ell\mu k)\,\bigr\}$$
   calibrated by event-driven Wright–Fisher simulation to $0.400 \pm 0.004$ of its analytic value ($\sim 77$ generations, or $\sim 2{,}100$ years, in humans at $s = 1\%$).

---

## Repository Structure

* [`wf_simulator.py`](wf_simulator.py) — Numerical quadrature and root-finding for diffusion transition widths $W_{q_1-q_2}$ (Theorems 1–3) and the event-driven Wright–Fisher simulator for conditionally expressed biallelic loci with exact geometric waiting times across monomorphic phases (Theorem 4).
* [`make_figures.py`](make_figures.py) — Reconstructs all five main manuscript figures (`fig1_width_regimes.png` through `fig5_law_by_clade.png`) at exact publication geometry ($6.175\text{ in}$ width, $300\text{ dpi}$).
* [`data/width_floor.csv`](data/width_floor.csv) — Machine-readable Table S1 containing the $96$ computed transition widths ($W_{10\text{--}90}$, $W_{25\text{--}75}$, $W_{5\text{--}95}$) across dominance, fitness scheme, DFE, mutational erasure, fluctuating $N_e$, population structure, background selection, and sweepstakes reproduction regimes.
* `fig1_width_regimes.png` .. `fig5_law_by_clade.png` — Main text figures.

---

## Quick Start

### 1. Verify exact diffusion transition widths (Theorem 1)
```bash
python3 wf_simulator.py
```
Outputs the exact $10\text{--}90\%$ transition widths $W_{10\text{--}90}$ across dominance $h \in \{0, 0.25, 0.5, 1.0, 2.0\}$ alongside the Theorem 1 lower bound.

### 2. Regenerate figures
```bash
python3 make_figures.py
```
*(Requires `numpy`, `pandas`, and `matplotlib`).*

---

## License

MIT License.
