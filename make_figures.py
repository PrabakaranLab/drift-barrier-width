#!/usr/bin/env python
"""
make_figures.py -- regenerate all five figures of
"How sharp can a drift barrier be?" from the ground-truth tables.

Run:  python make_figures.py
Inputs (directory ./data):
    width_floor.csv, threshold_fits.csv, simulation_results.csv,
    binned_excess.csv, low_frequency_tail.csv, model_comparison.csv,
    branch_map.csv, largeNe_elements.csv, law_fits.csv
Outputs (current directory):
    fig1_width_regimes.png  fig2_simulation.png  fig3_branch_map.png
    fig4_constraint_human.png  fig5_law_by_clade.png

Geometry contract -- every figure is placed at 0.95\textwidth of a 6.5 in text
block, i.e. 6.175 in on the page.  Each figure is therefore BUILT at 6.175 in,
so the on-page scale factor is 1.000 and the printed point size equals the
native point size.  The size ladder is (base 9, secondary 8, tick 7.5) pt, so
no text falls below 7.5 pt on the printed page.

Reconstruction notes (curves whose intercept is not tabulated):
  * Figure 4 panel (a): model_comparison.csv tabulates each model's breakpoint
    and its one key coefficient (slope or jump) but not its intercept.  Each
    drawn curve therefore uses the TABULATED slope/jump/breakpoint with the
    intercept, and only the intercept, re-anchored by inverse-variance weighted
    least squares to the ten decile means.  The AIC-best model (natural spline,
    6 parameters) cannot be reconstructed from the released table and is
    reported by dAIC in the legend rather than drawn.
  * Figure 5 panel (a): law_fits.csv tabulates amplitude, centre and width but
    not the intercept; both curves are drawn with the tabulated amplitude /
    centre / width and the intercept anchored the same way.
"""
import os
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

try:                                   # kernel helpers from the figure-style skill
    apply_figure_style
except NameError:                      # standalone run
    def apply_figure_style(*, frame='open', font=None, sizes=(9, 8, 7.5), grid=False):
        base, sec, tick = sizes
        mpl.rcParams.update({
            'figure.dpi': 300, 'savefig.dpi': 300, 'pdf.fonttype': 42,
            'ps.fonttype': 42, 'font.size': base, 'axes.titlesize': base,
            'axes.labelsize': base, 'legend.fontsize': sec,
            'xtick.labelsize': tick, 'ytick.labelsize': tick,
            'axes.spines.top': frame == 'boxed', 'axes.spines.right': frame == 'boxed',
            'xtick.direction': 'out', 'ytick.direction': 'out',
            'legend.frameon': False, 'axes.grid': grid,
            'savefig.bbox': None,
        })

    def panel_letter(ax, letter, dx=-0.18, dy=1.02, case='lower', fontsize=None):
        ax.text(dx, dy, letter if case == 'lower' else letter.upper(),
                transform=ax.transAxes, fontweight='bold',
                fontsize=fontsize or mpl.rcParams['font.size'] + 2,
                va='bottom', ha='left')

apply_figure_style(frame='open', sizes=(9, 8, 7.5))
mpl.rcParams['savefig.bbox'] = None          # keep the declared physical width exact

W_PAGE = 6.175                                # 0.95 * 6.5 in
D = 'data'
PL = dict(dx=-0.085, dy=1.0, fontsize=11)     # panel-letter placement

# --- palette (CVD-safe; no red/green opposition) --------------------------
C_FOCAL  = '#1b6ca8'   # focal series / exact theory
C_SIM    = '#1b6ca8'
C_BOUND  = '#8c8c8c'   # bounds and guide lines
C_SEMI   = '#b8860b'   # semidominant reference
C_ERAS   = '#d2691e'   # erasure branch
C_DFE    = '#2b7a6f'   # distribution of effects
C_DEMOG  = '#7b6fa8'   # demography
C_ALARM  = '#c23b22'   # rejected / archive-prediction model
C_STEP   = '#8e44ad'   # step / discontinuity model
C_KIM    = '#111111'


def wls_intercept(y, basis, w):
    """Intercept of y = c + basis with everything but c fixed."""
    return float(np.sum(w * (y - basis)) / np.sum(w))


def logistic(z):
    return 1.0 / (1.0 + np.exp(-z))


# ==========================================================================
# Figure 1 -- width floor and regimes
# ==========================================================================
def figure1():
    wf = pd.read_csv(f'{D}/width_floor.csv')

    def rows(regime):
        return wf[wf.regime == regime]

    dom = rows('drift branch: dominance').copy()
    dom['h'] = dom.parameter.str.replace('h=', '').astype(float)
    dom = dom.sort_values('h')
    lb = rows('drift branch: analytic lower bound').copy()
    lb['h'] = lb.parameter.str.replace('h=', '').astype(float)
    lb = lb.sort_values('h')
    ub = float(rows('drift branch: analytic upper bound').W_10_90.iloc[0])
    sim = rows('drift branch: dominance (simulated)').copy()
    sim['h'] = sim.parameter.str.replace('h=', '').astype(float)
    sim = sim.sort_values('h')
    semi = float(dom.loc[dom.h == 0.5, 'W_10_90'].iloc[0])
    floor = float(lb.W_10_90.min())

    fig = plt.figure(figsize=(W_PAGE, 6.05))
    ax = fig.add_axes([0.130, 0.600, 0.855, 0.330])
    axb = fig.add_axes([0.345, 0.072, 0.640, 0.385])

    # ---- (a) width vs dominance -----------------------------------------
    ax.axvspan(dom.h.min(), -0.6631, color=C_ALARM, alpha=0.06, lw=0, zorder=0)
    ax.axvspan(dom.h.min(), -1.0, color=C_ALARM, alpha=0.10, lw=0, zorder=0)
    ax.axvline(-0.6631, color=C_ALARM, lw=0.8, ls=(0, (4, 2)), zorder=1)
    ax.axhline(ub, ls=':', color=C_BOUND, lw=1.1,
               label=f'universal upper bound, {ub:.3f}')
    ax.axhline(semi, ls='--', color=C_SEMI, lw=1.1,
               label=f'semidominant reference, {semi:.3f}')
    ax.plot(lb.h, lb.W_10_90, ls='-.', color=C_BOUND, lw=1.4,
            label='Theorem 1 lower bound ($0\\leq h\\leq 1$)')
    ax.plot(dom.h, dom.W_10_90, '-', color=C_FOCAL, lw=2.0,
            label='exact diffusion width', zorder=4)
    ax.plot(sim.h, sim.W_10_90, 'o', mfc='white', mec=C_SIM, mew=1.3, ms=5.0,
            label='Wright\u2013Fisher simulation', zorder=5)
    ax.set_xlim(-5.45, 5.45)
    ax.set_ylim(0, 1.62)
    ax.set_xlabel('dominance coefficient $h$ of the inactivating allele')
    ax.set_ylabel('10\u201390% width\n(decades of use frequency $f$)')
    ax.set_title('The floor is breached below $h=-0.663$; the theorem\'s\n'
                 'hypothesis $\\bar{g}>0$ does not fail until $h=-1$', pad=7)
    ax.text(-5.15, 0.19, 'darker: hypothesis $\\bar{g}>0$ fails ($h\\leq-1$)\nlighter: floor breached, theorem still holds',
            color=C_ALARM, fontsize=8, ha='left', va='top')
    ax.annotate('fully recessive', xy=(0.0, 1.1485), xytext=(-1.15, 1.15),
                color=C_FOCAL, fontsize=8, ha='right', va='center',
                arrowprops=dict(arrowstyle='-', color=C_FOCAL, lw=0.7,
                                shrinkA=2, shrinkB=3))
    ax.legend(loc='lower right', bbox_to_anchor=(1.005, 0.015), frameon=False,
              handlelength=1.9, labelspacing=0.30, borderpad=0.2)
    panel_letter(ax, 'a', dx=-0.105, dy=1.0, fontsize=11)

    # ---- (b) regimes -----------------------------------------------------
    regimes = [
        ('multiplicative fitness, $\\sigma=0.5$',       'drift branch: fitness scheme',
         'diploid multiplicative sigma=0.5', C_FOCAL, True),
        ('additive fitness, $\\sigma=0.5$',             'drift branch: fitness scheme',
         'diploid additive sigma=0.5', C_FOCAL, True),
        ('gamma effects, shape 1',                      'drift branch: distribution of effects',
         'gamma DFE shape=1.0', C_DFE, True),
        ('gamma effects, shape 0.5',                    'drift branch: distribution of effects',
         'gamma DFE shape=0.5', C_DFE, True),
        ('lognormal effects, $\\mathrm{sd}_{\\log}=1$', 'drift branch: distribution of effects',
         'lognormal DFE sdlog=1.0', C_DFE, True),
        ('erasure branch, recessive null',              'erasure branch: deterministic limit, no reactivation',
         'h=0.0', C_ERAS, True),
        ('erasure branch, semidominant',                'erasure branch: deterministic limit, no reactivation',
         'h=0.5', C_ERAS, True),
        ('erasure, dominant null (finite $N_e$)',       'erasure branch: finite Ne (Wright stationary)',
         'theta_U=10000, h=1.0, v/U=0.001', C_ERAS, True),
        ('fluctuating $N_e$, fast cycles',              'non-constant Ne: cyclical 400<->40, half-period 5 gen',
         'harmonic-mean 2Ne=72.7', C_DEMOG, False),
        ('fluctuating $N_e$, slow cycles',              'non-constant Ne: cyclical 400<->40, half-period 400 gen',
         'harmonic-mean 2Ne=72.7', C_DEMOG, False),
        ('two-deme structure, $m=0.01$',                'population structure: two-deme island model',
         'm=0.01, n=200 per deme', C_DEMOG, False),
        ('background selection, $U_b/s_b=1$',           'background selection, no recombination',
         'U_b/s_b=1, n=200 haplotypes', C_DEMOG, False),
        ('sweepstakes, $\\epsilon=0.05$, $\\psi=0.3$',  'sweepstakes reproduction (Eldon-Wakeley type)',
         'eps=0.05, psi=0.3, n=400', C_DEMOG, False),
    ]
    labels, vals, cols, analytic = [], [], [], []
    for lab, reg, par, col, ana in regimes:
        sub = wf[(wf.regime == reg) & (wf.parameter == par)]
        assert len(sub) == 1, (reg, par, len(sub))
        labels.append(lab)
        vals.append(float(sub.W_10_90.iloc[0]))
        cols.append(col)
        analytic.append(ana)

    ypos = np.arange(len(labels))[::-1]
    for y, v, c, ana in zip(ypos, vals, cols, analytic):
        axb.plot([0, v], [y, y], '-', color=c, lw=0.9, alpha=0.55, zorder=1)
        axb.plot([v], [y], 'o', ms=5.6, color=c if ana else 'white',
                 mec=c, mew=1.3, zorder=3)
    axb.axvline(floor, ls='-.', color=C_BOUND, lw=1.2, zorder=2)
    axb.axvline(semi, ls='--', color=C_SEMI, lw=1.2, zorder=2)
    axb.set_yticks(ypos)
    axb.set_yticklabels(labels)
    axb.set_ylim(-0.85, len(labels) - 0.18)
    axb.set_xlim(0, 3.05)
    axb.set_xlabel('10\u201390% transition width (decades of use frequency $f$)')
    axb.set_title('Among the 13 regimes shown, only the erasure branch with a\n'
                  'dominant null allele falls below the 0.862-decade floor', pad=7)
    axb.text(floor - 0.04, len(labels) - 0.32, 'Theorem 1 floor',
             color=C_BOUND, fontsize=8, ha='right', va='top')
    axb.text(semi + 0.04, len(labels) - 0.32, f'{semi:.3f} (semidominant)',
             color=C_SEMI, fontsize=8, ha='left', va='top')
    axb.legend(handles=[Line2D([], [], marker='o', ls='none', color=C_BOUND,
                               mec=C_BOUND, ms=5.6, label='analytic'),
                        Line2D([], [], marker='o', ls='none', mfc='white',
                               mec=C_BOUND, mew=1.3, ms=5.6,
                               label='Wright\u2013Fisher simulation')],
               loc='lower right', bbox_to_anchor=(1.005, 0.0), frameon=False,
               handlelength=1.2, labelspacing=0.3, borderpad=0.2)
    panel_letter(axb, 'b', dx=-0.500, dy=1.0, fontsize=11)

    fig.savefig('fig1_width_regimes.png')
    return fig


# ==========================================================================
# Figure 2 -- dense-grid Wright-Fisher threshold test
# ==========================================================================
def figure2():
    sr = pd.read_csv(f'{D}/simulation_results.csv')
    sr = sr[sr.block == 'E_dense'].copy()
    sr['u'] = np.log10(sr.T_over_Tmax)
    tf = pd.read_csv(f'{D}/threshold_fits.csv')
    floor = float(tf.floor.iloc[0])
    nes = [3100, 5300, 7500]
    shades = ['#9ecae1', '#4292c6', '#08519c']

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(W_PAGE, 3.05))
    fig.subplots_adjust(left=0.095, right=0.995, top=0.865, bottom=0.185, wspace=0.31)

    # ---- (a) retention ---------------------------------------------------
    for ne, sh in zip(nes, shades):
        g = sr[sr.Ne == ne].sort_values('u')
        ax1.errorbar(g.T_over_Tmax, g.retention, yerr=g.retention_se, fmt='o',
                     ms=2.9, lw=0.8, color=sh, mec=sh, label=f'$N_e={ne}$', zorder=3)
    r = tf[(tf.Ne == 7500) & (tf.response == 'retention')].iloc[0]
    g = sr[sr.Ne == 7500].sort_values('u')
    uu = np.linspace(g.u.min(), g.u.max(), 400)
    ax1.plot(10**uu, floor + (1 - floor) * logistic(-(uu - r.logit_x0) / r.logit_b),
             '-', color=C_ALARM, lw=1.4, zorder=4)
    ax1.plot(10**uu, floor + (1 - floor) * np.clip(1 - (r.lin_p + r.lin_q * uu), 0, 1),
             '--', color=C_SEMI, lw=1.4, zorder=4)
    ax1.axhline(floor, ls=':', color=C_BOUND, lw=1.0, zorder=2)
    ax1.axvline(1.0, color=C_BOUND, lw=0.8, alpha=0.6, zorder=1)
    ax1.set_xscale('log')
    ax1.set_xlim(10**(g.u.min() - 0.18), 10**(g.u.max() + 0.18))
    ax1.set_ylim(-0.115, 1.10)
    ax1.set_xlabel('$T/T_{\\max}$')
    ax1.set_ylabel('retention of the intact allele')
    ax1.set_title('Retention falls over 0.80\u20130.83 decades of $T$', pad=6)
    ax1.text(10**(g.u.max() + 0.10), floor - 0.025, 'neutral baseline $e^{-3}$',
             color=C_BOUND, fontsize=8, ha='right', va='top')
    ax1.legend(handles=[Line2D([], [], marker='o', ls='none', color=sh, ms=3.4,
                               label=f'$N_e={n}$') for n, sh in zip(nes, shades)]
                      + [Line2D([], [], color=C_ALARM, lw=1.4, label='logistic'),
                         Line2D([], [], color=C_SEMI, lw=1.4, ls='--',
                                label='linear in $\\log T$')],
               loc='upper right', bbox_to_anchor=(1.015, 0.78), frameon=False,
               handlelength=1.6, labelspacing=0.26, borderpad=0.2)
    panel_letter(ax1, 'a', dx=-0.175, dy=1.0, fontsize=11)

    # ---- (b) realised constraint ----------------------------------------
    for ne, sh in zip(nes, shades):
        g = sr[sr.Ne == ne].sort_values('u')
        ax2.errorbar(g.T_over_Tmax, g.omega_emp, yerr=g.omega_emp_se, fmt='o',
                     ms=2.9, lw=0.8, color=sh, mec=sh, zorder=3)
    gk = sr[sr.Ne == 7500].sort_values('u')
    rc = tf[(tf.Ne == 7500) & (tf.response == 'constraint')].iloc[0]
    uu = np.linspace(gk.u.min(), gk.u.max(), 400)
    ax2.plot(gk.T_over_Tmax, gk.omega_theory, '--', color=C_KIM, lw=1.2,
             zorder=4, label='Kimura prediction')
    ax2.plot(10**uu, np.clip(rc.lin_p + rc.lin_q * uu, 0, 1), '-',
             color=C_SEMI, lw=1.5, zorder=4, label='linear in $\\log T$ (reference)')
    ustep = np.array([gk.u.min(), rc.step_x0, rc.step_x0, gk.u.max()])
    ax2.plot(10**ustep, [0, 0, 1, 1], '-.', color=C_STEP, lw=1.4, zorder=4,
             label='step (rejected)')
    ax2.axhline(rc.const_c, ls=':', color=C_BOUND, lw=1.2, zorder=2,
                label='no $T$-dependence')
    ax2.axvline(1.0, color=C_BOUND, lw=0.8, alpha=0.6, zorder=1)
    ax2.set_xscale('log')
    ax2.set_xlim(10**(gk.u.min() - 0.18), 10**(gk.u.max() + 0.18))
    ax2.set_ylim(-0.08, 1.62)
    ax2.set_xlabel('$T/T_{\\max}$')
    ax2.set_ylabel('realised constraint $\\omega$')
    ax2.set_title('A step and a flat line are both rejected', pad=6)
    # 10-90% width arrow, drawn from the tabulated crossings, no shrink
    ya = 1.50
    ax2.annotate('', xy=(10**rc.x_at_90pc, ya), xytext=(10**rc.x_at_10pc, ya),
                 arrowprops=dict(arrowstyle='<->', color='#333333', lw=0.9,
                                 shrinkA=0, shrinkB=0))
    ax2.text(10**(0.5 * (rc.x_at_10pc + rc.x_at_90pc)), ya + 0.045,
             f'{rc.width_decades_direct:.2f} decades (10\u201390%)',
             fontsize=8, ha='center', va='bottom', color='#333333')
    ax2.legend(loc='upper left', bbox_to_anchor=(-0.015, 0.875), frameon=False,
               handlelength=1.8, labelspacing=0.28, borderpad=0.2)
    panel_letter(ax2, 'b', dx=-0.175, dy=1.0, fontsize=11)

    fig.savefig('fig2_simulation.png')
    return fig


# ==========================================================================
# Figure 3 -- which branch binds, and whether the centre is observable
# ==========================================================================
def figure3():
    bm = pd.read_csv(f'{D}/branch_map.csv')
    order = ['Homo sapiens (reference)', 'Cichlidae (Lake Malawi)',
             'Drosophila melanogaster', 'Escherichia coli']
    disp = {'Homo sapiens (reference)': ('$H.\\ sapiens$', '$N_e$ 3.1\u20137.5$\\times10^{3}$'),
            'Cichlidae (Lake Malawi)': ('Cichlidae', '$N_e$ 5$\\times10^{4}$\u20131.3$\\times10^{5}$'),
            'Drosophila melanogaster': ('$Drosophila$', '$N_e$ $10^{6}$\u2013$10^{8}$'),
            'Escherichia coli': ('$E.\\ coli$', '$N_e$ $10^{8}$\u2013$10^{9}$')}
    C_DRIFT, C_ERASE = '#e07b39', '#2a6ebb'

    fig, ax = plt.subplots(figsize=(W_PAGE, 3.55))
    fig.subplots_adjust(left=0.175, right=0.995, top=0.855, bottom=0.265)
    rng = np.random.default_rng(0)

    for i, cl in enumerate(order):
        g = bm[bm.clade == cl]
        y0 = len(order) - 1 - i
        if g.obs_lo.notna().any():
            ax.add_patch(plt.Rectangle((g.obs_lo.min(), y0 - 0.30),
                                       g.obs_hi.max() - g.obs_lo.min(), 0.60,
                                       color='#d9d9d9', lw=0, zorder=1))
        for br, col in [('erasure', C_ERASE), ('drift', C_DRIFT)]:
            s = g[g.binding_branch == br]
            if len(s):
                ax.plot(s.log10_f_centre, y0 + rng.uniform(-0.19, 0.19, len(s)),
                        'o', ms=3.0, color=col, mec='none', alpha=0.75, zorder=3)
        ax.text(-7.45, y0 + 0.44,
                f'{100*(g.binding_branch=="erasure").mean():.0f}% erasure-bound '
                f'\u00b7 {100*g.centre_in_observable_window.mean():.0f}% of centres observable',
                fontsize=8, color='#444444', ha='left', va='bottom')

    ax.text(-7.45, 0 - 0.44,
            'no condition-resolved induction measure exists for $E.\\ coli$: no band, '
            'no observable centre',
            fontsize=8, style='italic', color='#555555', ha='left', va='top')
    ax.set_yticks(range(len(order))[::-1])
    ax.set_yticklabels([f'{disp[c][0]}\n{disp[c][1]}' for c in order])
    ax.set_ylim(-1.05, len(order) - 0.35)
    ax.set_xlim(-7.5, 0.75)
    ax.set_xlabel('predicted centre of the constraint transition, $\\log_{10} f$')
    ax.set_title('The erasure branch binds where large $N_e$ pushes the predicted centre\n'
                 'below what expression data can resolve', pad=6)
    leg = ax.legend(handles=[
        Line2D([], [], marker='o', ls='none', color=C_ERASE, ms=3.8,
               label='erasure branch binds'),
        Line2D([], [], marker='o', ls='none', color=C_DRIFT, ms=3.8,
               label='drift branch binds'),
        Patch(facecolor='#d9d9d9', edgecolor='none',
              label="range resolvable by the clade's\nuse-frequency measure")],
        loc='upper center', bbox_to_anchor=(0.46, -0.215), ncol=3,
        frameon=False, handlelength=1.4, columnspacing=1.6,
        labelspacing=0.3, borderpad=0.2)
    leg.set_zorder(6)
    fig.savefig('fig3_branch_map.png')
    return fig


# ==========================================================================
# Figure 4 -- human Ribo-seq ORFs
# ==========================================================================
def figure4():
    be = pd.read_csv(f'{D}/binned_excess.csv')
    lf = pd.read_csv(f'{D}/low_frequency_tail.csv')
    mc = pd.read_csv(f'{D}/model_comparison.csv')
    mc = mc[(mc.response == 'd_phylop') & (mc.predictor == 'log10_f_tau')]

    x = np.log10(be.f_tau_med.values)
    y = be.mean_excess_phylop.values
    lo, hi = be.excess_ci_lo.values, be.excess_ci_hi.values
    wts = 1.0 / ((0.5 * (hi - lo) / 1.96) ** 2)

    def par(m, col):
        return float(mc.loc[mc.model == m, col].iloc[0])

    psi = par('segment', 'breakpoint_log10f')
    seg_slope = par('segment', 'key_coef')
    bp_step = par('step', 'breakpoint_log10f')
    jump = par('step', 'key_coef')
    lin_slope = par('linear', 'key_coef')
    dA = {m: float(mc.loc[mc.model == m, 'dAIC'].iloc[0])
          for m in ['linear', 'spline', 'segment', 'segment_free', 'step']}

    # support of the drawn curves: decile bin edges (lowest edge from the
    # lowest low-frequency stratum, which reaches f ~ 0.02)
    x_hi = float(np.log10(be.f_tau_hi.max()))
    x_lo = float(np.log10(0.02))
    xs = np.linspace(x_lo, x_hi, 500)

    c_lin = wls_intercept(y, lin_slope * x, wts)
    c_seg = wls_intercept(y, seg_slope * np.maximum(x - psi, 0), wts)
    c_stp = wls_intercept(y, jump * (x > bp_step).astype(float), wts)

    fig = plt.figure(figsize=(W_PAGE, 4.05))
    ax = fig.add_axes([0.165, 0.400, 0.415, 0.505])
    axb = fig.add_axes([0.750, 0.400, 0.235, 0.505])

    # ---- (a) deciles + models -------------------------------------------
    ax.axhline(0, ls='--', color=C_BOUND, lw=1.0, zorder=1)
    ax.plot(xs, c_lin + lin_slope * xs, '-', color=C_FOCAL, lw=1.5, zorder=3)
    ax.plot(xs, c_seg + seg_slope * np.maximum(xs - psi, 0), '-',
            color=C_ALARM, lw=1.5, zorder=3)
    ax.plot(xs, c_stp + jump * (xs > bp_step).astype(float), ':',
            color='#e08214', lw=1.8, zorder=3)
    ax.errorbar(x, y, yerr=[y - lo, hi - y], fmt='o', ms=4.0, color='#111111',
                mec='#111111', lw=0.9, capsize=0, zorder=5)
    # psi guide line, confined to the data region
    ax.plot([psi, psi], [-0.02, 0.62], ls='--', color=C_ALARM, lw=1.0,
            alpha=0.8, zorder=2)
    ax.text(psi, -0.07, f'$\\psi={psi:.2f}$', color=C_ALARM, fontsize=8,
            ha='center', va='top')
    ax.set_xlim(x_lo - 0.08, x_hi + 0.06)
    ax.set_ylim(-0.42, 1.68)
    ax.set_xlabel('use-frequency proxy, $\\log_{10} f$')
    ax.set_ylabel('excess phyloP100way over\nmatched neutral control')
    ax.set_title('A gradient, not a threshold', pad=6)
    ax.text(0.015, 0.985, 'n = 17,201 Ribo-seq ORFs\nin 7,380 host genes',
            transform=ax.transAxes, fontsize=8, ha='left', va='top',
            color='#333333')
    # decile extents, arbitrary-scale strip (no constraint units)
    for f_lo, f_hi in zip(be.f_tau_lo.values, be.f_tau_hi.values):
        a = x_lo if f_lo <= 0 else np.log10(f_lo)
        ax.plot([a, np.log10(f_hi)], [-0.345, -0.345], '-', color='#999999',
                lw=2.6, solid_capstyle='butt', zorder=2)
        ax.plot([np.log10(f_hi)], [-0.345], '|', color='white', ms=3.0,
                mew=0.8, zorder=3)
    ax.text(x_lo - 0.04, -0.30, 'decile extents, n \u2248 1,720 each',
            fontsize=7.5, color='#777777', ha='left', va='bottom')
    ax.legend(handles=[
        Line2D([], [], marker='o', ls='none', color='#111111', ms=4.0,
               label='decile mean (95% CI, host-gene bootstrap)'),
        Line2D([], [], color=C_ALARM, lw=1.5,
               label=f'threshold, flat below $\\psi$ \u2014 archive prediction '
                     f'($\\Delta$AIC {dA["segment"]:.1f})'),
        Line2D([], [], color=C_FOCAL, lw=1.5,
               label=f'linear in $\\log_{{10}} f$ ($\\Delta$AIC {dA["linear"]:.1f})'),
        Line2D([], [], color='#e08214', lw=1.8, ls=':',
               label=f'pure discontinuity at its own fitted breakpoint,\n'
                     f'$\\log_{{10}} f={bp_step:.2f}$ ($\\Delta$AIC {dA["step"]:.1f}, worst of five)')],
        loc='upper left', bbox_to_anchor=(-0.045, -0.165), frameon=False,
        handlelength=1.7, labelspacing=0.40, borderpad=0.2)
    panel_letter(ax, 'a', dx=-0.235, dy=1.0, fontsize=11)

    # ---- (b) low-frequency strata ---------------------------------------
    lab = [s.replace('f_tau', '$f$').replace('<', '$<$').replace('<=', '$\\leq$')
           for s in lf.stratum]
    lab = [s.replace('$<$=', '$\\leq$') for s in lab]
    ypos = np.arange(len(lf))[::-1]
    axb.axvline(0, ls='--', color=C_BOUND, lw=1.0, zorder=1)
    axb.errorbar(lf.mean_excess_phylop, ypos,
                 xerr=[lf.mean_excess_phylop - lf.excess_ci_lo,
                       lf.excess_ci_hi - lf.mean_excess_phylop],
                 fmt='s', ms=4.0, color=C_ALARM, mec=C_ALARM, lw=1.0, zorder=4)
    for yy, nn in zip(ypos, lf.n):
        axb.text(1.47, yy + 0.26, f'n={nn}', fontsize=7.5, color='#777777',
                 ha='right', va='center')
    axb.set_yticks(ypos)
    axb.set_yticklabels(lab)
    axb.set_ylim(-0.7, len(lf) - 0.3)
    axb.set_xlim(-0.1, 1.5)
    axb.set_xlabel('excess phyloP100way')
    axb.set_title('No stratum reaches zero', pad=6)
    panel_letter(axb, 'b', dx=-0.60, dy=1.0, fontsize=11)

    fig.savefig('fig4_constraint_human.png')
    return fig


# ==========================================================================
# Figure 5 -- the constraint-recurrence law by clade
# ==========================================================================
def figure5():
    el = pd.read_csv(f'{D}/largeNe_elements.csv', low_memory=False)
    el['in_fit'] = el['in_fit'].astype(str)
    lf = pd.read_csv(f'{D}/law_fits.csv')
    lf = lf[lf.analysis == 'primary (reference configuration)']

    dm = el[el.clade == 'Drosophila melanogaster']
    pc = dm[(dm.element_class == 'protein_coding') & (dm.in_fit == 'True')].copy()
    pc['x'] = np.log10(pc.f_induction)
    pc['dec'] = pd.qcut(pc.x, 10, labels=False, duplicates='drop')
    dec = pc.groupby('dec').apply(
        lambda d: pd.Series({'x': d.x.median(), 'm': d.excess_phylop.mean(),
                             'se': d.excess_phylop.std(ddof=1) / np.sqrt(len(d)),
                             'n': len(d)}), include_groups=False)

    dk = dm[(dm.element_class.isin(['ncRNA', 'pseudogene'])) & (dm.in_fit == 'True')].copy()
    dk['x'] = np.log10(dk.f_induction)
    dk['b'] = pd.qcut(dk.x, 3, labels=False, duplicates='drop')
    dkb = dk.groupby('b').apply(
        lambda d: pd.Series({'x': d.x.median(), 'm': d.excess_phylop.mean(),
                             'se': d.excess_phylop.std(ddof=1) / np.sqrt(len(d)),
                             'n': len(d)}), include_groups=False)

    pcf = lf[(lf.element_set.str.startswith('protein_coding')) &
             (lf.model.str.startswith('1 predicted'))].iloc[0]
    A, centre, width = float(pcf.amplitude_A), float(pcf.centre_hat), float(pcf.width_hat)
    centre_pred = float(pcf.centre_predicted)
    b = width / (2 * np.log(9))
    rho, pval, n_pc = float(pcf.spearman_rho), float(pcf.spearman_p), int(pcf.n)

    w = 1.0 / dec.se.values ** 2
    c_fit = wls_intercept(dec.m.values, A * logistic((dec.x.values - centre) / b), w)
    c_pre = wls_intercept(dec.m.values, abs(A) * logistic((dec.x.values - centre_pred) / b), w)
    xs = np.linspace(pc.x.min(), pc.x.max(), 400)          # clipped to data support

    fig = plt.figure(figsize=(W_PAGE, 5.75))
    ax = fig.add_axes([0.135, 0.620, 0.850, 0.305])
    axb = fig.add_axes([0.135, 0.125, 0.290, 0.300])
    axc = fig.add_axes([0.640, 0.125, 0.345, 0.300])

    # ---- (a) Drosophila protein-coding ----------------------------------
    ax.axhline(0, ls='--', color=C_BOUND, lw=1.0, zorder=1)
    ax.axvline(centre_pred, ls=':', color=C_DFE, lw=1.1, zorder=2)
    ax.plot(xs, c_pre + abs(A) * logistic((xs - centre_pred) / b), '--',
            color=C_DFE, lw=1.6, zorder=3)
    ax.plot(xs, c_fit + A * logistic((xs - centre) / b), '-',
            color=C_ALARM, lw=1.6, zorder=3)
    ax.errorbar(dec.x, dec.m, yerr=1.96 * dec.se, fmt='o', ms=4.0,
                color='#111111', mec='#111111', lw=0.9, zorder=5)
    ax.set_xlim(pc.x.min() - 0.06, pc.x.max() + 0.06)
    ax.set_ylim(-0.30, 3.60)
    ax.set_xlabel('environmental induction frequency, $\\log_{10} f$')
    ax.set_ylabel('excess phyloP124way over\nmatched neutral control')
    ax.set_title('In $Drosophila$ the constraint\u2013use-frequency relation '
                 'runs opposite to the prediction', pad=7)
    ax.text(centre_pred - 0.02, 3.42, 'predicted centre', color=C_DFE,
            fontsize=8, ha='right', va='top')
    ax.text(pc.x.max() + 0.04, 0.02, 'matched-neutral baseline', color=C_BOUND,
            fontsize=8, ha='right', va='bottom')
    ax.legend(handles=[
        Line2D([], [], marker='o', ls='none', color='#111111', ms=4.0,
               label=f'decile mean (95% CI), n = {n_pc:,} protein-coding elements'),
        Line2D([], [], color=C_DFE, lw=1.6, ls='--',
               label='predicted by the law \u2014 shape, centre, sign fixed a priori;\n'
                     'amplitude scaled to the data range, not predicted'),
        Line2D([], [], color=C_ALARM, lw=1.6,
               label=f'best fit of the same curve, amplitude negative ($A={A:.2f}$)')],
        loc='lower left', bbox_to_anchor=(-0.012, 0.055), frameon=False,
        handlelength=1.7, labelspacing=0.36, borderpad=0.2)
    ax.text(0.985, 0.955, f'$\\rho={rho:.3f}$, $p={pval:.1e}$'.replace('e-', r'\times10^{-')
            .replace('$p=', '$p=').replace('}$', '}$') if False else
            f'$\\rho = {rho:.3f}$,  $p = 5\\times10^{{-45}}$',
            transform=ax.transAxes, fontsize=8, ha='right', va='top',
            color='#333333')
    panel_letter(ax, 'a', dx=-0.105, dy=1.0, fontsize=11)

    # ---- (b) dark-genome elements ---------------------------------------
    axb.axhline(0, ls='--', color=C_BOUND, lw=1.0, zorder=1)
    axb.errorbar(dkb.x, dkb.m, yerr=1.96 * dkb.se, fmt='s', ms=4.2,
                 color=C_DEMOG, mec=C_DEMOG, lw=1.0, zorder=4)
    axb.set_ylim(-1.45, 1.80)
    for xx, nn in zip(dkb.x, dkb.n):
        axb.text(xx, -1.33, f'n={int(nn)}', fontsize=7.5, color='#777777',
                 ha='center', va='bottom')
    axb.set_xlim(dkb.x.min() - 0.14, dkb.x.max() + 0.26)
    axb.set_xlabel('environmental induction\nfrequency, $\\log_{10} f$')
    axb.set_ylabel('excess phyloP124way')
    axb.set_title('Dark-genome elements:\nsame sign, n = 52', pad=14)
    panel_letter(axb, 'b', dx=-0.40, dy=1.0, fontsize=11)

    # ---- (c) cichlid nORFs ----------------------------------------------
    ci = el[el.clade.str.contains('Cichlidae', na=False)].copy()
    norf = ci[ci.element_class == 'ON_intergenic_nORF'].sort_values('constraint')
    ctl_d = ci[ci.element_class == 'control_DNMT1'].iloc[0]
    ctl_r = ci[ci.element_class == 'control_ancestral_repeat'].iloc[0]

    def short(eid):
        lg, rest = eid.split(':')
        return f'{lg}:{int(rest.split("-")[0])/1e6:.2f} Mb'
    ypos = np.arange(len(norf))
    axc.axvline(0, color='#999999', lw=0.9, zorder=1)
    for yy, v in zip(ypos, norf.constraint):
        axc.plot([0, v], [yy, yy], '-', color='#bbbbbb', lw=0.8, zorder=2)
    axc.plot(norf.constraint, ypos, 'o', ms=4.0, color='#2a6ebb',
             mec='#2a6ebb', zorder=4)
    axc.plot([ctl_d.constraint], [len(norf) + 1.0], 'D', ms=4.6, color=C_DFE,
             mec=C_DFE, zorder=4)
    axc.plot([ctl_r.constraint], [len(norf) + 2.5], 'D', ms=4.6, color=C_ALARM,
             mec=C_ALARM, zorder=4)
    axc.text(ctl_d.constraint + 0.007, len(norf) + 1.0,
             '$DNMT1$ (constrained control)', color=C_DFE, fontsize=7.5,
             ha='left', va='center')
    axc.text(ctl_r.constraint - 0.007, len(norf) + 2.5,
             'ancestral repeat\n(neutral control)', color=C_ALARM, fontsize=7.5,
             ha='right', va='center')
    axc.set_yticks(list(ypos))
    axc.set_yticklabels([short(e) for e in norf.element_id], fontsize=7.5)
    axc.set_ylim(-0.9, len(norf) + 3.3)
    axc.set_xlim(-0.058, 0.158)
    axc.set_xlabel('CONACC (neutral-model deviation)')
    axc.set_ylabel('cichlid nORF (locus)')
    axc.set_title('Cichlid nORFs, n = 8:\ncontrols invert', pad=14)
    panel_letter(axc, 'c', dx=-0.46, dy=1.0, fontsize=11)

    fig.savefig('fig5_law_by_clade.png')
    return fig


if __name__ == '__main__':
    figs = {'fig1_width_regimes.png': figure1(), 'fig2_simulation.png': figure2(),
            'fig3_branch_map.png': figure3(), 'fig4_constraint_human.png': figure4(),
            'fig5_law_by_clade.png': figure5()}
    for k in figs:
        print('wrote', k, os.path.getsize(k), 'bytes')
