# %% [markdown]
# # Cluster-mass ensemble: publication spread figure (two Sigma rows x four diagrams)
#
# Standalone, cache-only paper figure. Run this from the SAME working directory
# as the original cluster-mass ensemble analysis. It reads the existing
# cluster_mass_comparison_all_seeds_outputs/spread_ensemble_statistics.csv;
# it does NOT rerun N-body snapshots, SPISEA interpolation, or spread fitting.
#
# Each series is the original equal-seed-weight mean of the per-realization
# quartile-tail spread metric. Shaded regions show +/- ONE SAMPLE STANDARD DEVIATION
# across seeds (ddof=1), NOT SEM or uncertainty on the mean. A mean with only
# one contributing seed is drawn without shading (SD undefined).
#
# Appearance matches the revised single-seed paper's combined 2x4 figure:
#  - Three mass colors: blue (300), orange (3000), green (30000 Msun)
#  - Two Sigma rows, four columns: H-R + three CMD filter combinations
#  - Same margins, Sigma-label spacing, font sizes, y-tick precision
#  - Translucent +/-1 sample SD bands replace bin-validity markers
#
# Saves PDF and 300-dpi PNG to the original ensemble output directory.

# %%
from pathlib import Path

import matplotlib
from matplotlib.patches import Patch
matplotlib.use('Agg')  # safe in Jupyter batch jobs and on headless Rivanna nodes
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter
import numpy as np
import pandas as pd


# -----------------------------------------------------------------------------
# Input / output paths (relative to the working directory of the analysis run)
# -----------------------------------------------------------------------------
ROOT = Path.cwd()
OUTPUT_DIR = ROOT / 'cluster_mass_comparison_all_seeds_outputs'
ENSEMBLE_CSV = OUTPUT_DIR / 'spread_ensemble_statistics.csv'
FIGURE_STEM = 'spread_evolution_ensemble_both_sigmas_2x4_paper'

SHOW_FIGURE = False
SAVE_PNG = True
SAVE_PDF = True

# Same translucent one-sample-standard-deviation bands as the M3000
# ensemble paper figures. Only snapshots with >=2 contributing seeds are shaded.
SD_SHADE_ALPHA = 0.13

# Exact colors from the revised single-seed cluster-mass paper figure.
MASS_COLORS = {
    300: '#3467A7',    # blue
    3000: '#D17B28',   # orange
    30000: '#328468',  # green
}
MASS_ORDER = (300, 3000, 30000)
SIGMA_ORDER = (0.1, 1.0)
EPSILON_FF = 0.03

# Effective point sizes match the former single-seed script's 1.60 scaling:
# axis 9 -> 14.4, ticks 8 -> 12.8, subplot titles 10 -> 16,
# figure title 14 -> 22.4, legend / Sigma labels 10 -> 16.
# Setting sizes directly avoids repeatedly scaling text on redraw.
FONT_AXIS = 14.4
FONT_TICKS = 12.8
FONT_PANEL_TITLE = 16.0
FONT_FIG_TITLE = 22.4
FONT_LEGEND = 16.0
FONT_SIGMA = 16.0

plt.rcParams.update({
    'font.size': FONT_AXIS,
    'axes.titlesize': FONT_PANEL_TITLE,
    'axes.labelsize': FONT_AXIS,
    'xtick.labelsize': FONT_TICKS,
    'ytick.labelsize': FONT_TICKS,
    'legend.fontsize': FONT_LEGEND,
    'figure.titlesize': FONT_FIG_TITLE,
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
    'savefig.facecolor': 'white',
})

DIAGRAMS = (
    ('hr', r'H-R: $\log_{10}(L/L_\odot)$ vs. $T_{\rm eff}$', 'dex'),
    ('f070w_f200w', 'JWST F070W - F200W', 'mag'),
    ('f182m_f200w', 'JWST F182M - F200W', 'mag'),
    ('hst_f555w_f814w', 'HST F555W - F814W', 'mag'),
)

REQUIRED_COLUMNS = {
    'sigma_cloud_g_cm2',
    'cluster_mass_msun',
    'diagram',
    'snapshot_time_myr',
    'mean',
    'std',
    'n_contributing',
}


def read_ensemble_statistics():
    if not ENSEMBLE_CSV.is_file():
        raise FileNotFoundError(
            f'Ensemble statistics not found: {ENSEMBLE_CSV}\n'
            'Run from the directory where the original ensemble analysis ran. '
            'This plotting script does not recompute the CSV.'
        )
    ensemble = pd.read_csv(ENSEMBLE_CSV)
    missing = REQUIRED_COLUMNS - set(ensemble.columns)
    if missing:
        raise ValueError(
            f'Missing required columns in {ENSEMBLE_CSV}: {sorted(missing)}'
        )
    for field in ('sigma_cloud_g_cm2', 'cluster_mass_msun',
                  'snapshot_time_myr', 'mean', 'std', 'n_contributing'):
        ensemble[field] = pd.to_numeric(ensemble[field], errors='coerce')
    return ensemble


def plot_spread_panel(ax, ensemble, sigma, diagram_key, title, unit):
    """Draw the equal-seed mean with a translucent +/-1 sample-SD band."""
    for mass in MASS_ORDER:
        sub = ensemble.loc[
            np.isclose(ensemble['sigma_cloud_g_cm2'], sigma)
            & ensemble['cluster_mass_msun'].eq(mass)
            & ensemble['diagram'].eq(diagram_key)
        ].sort_values('snapshot_time_myr')
        if sub.empty:
            print(f'WARNING: no ensemble data for Sigma={sigma:g}, '
                  f'M={mass}, diagram={diagram_key}')
            continue

        t = sub['snapshot_time_myr'].to_numpy(float)
        y = sub['mean'].to_numpy(float)
        sd = sub['std'].to_numpy(float)
        count = sub['n_contributing'].to_numpy(float)
        color = MASS_COLORS[mass]

        # Show all finite ensemble means, even where only one seed contributed.
        valid_mean = np.isfinite(t) & np.isfinite(y)
        ax.plot(t[valid_mean], y[valid_mean], color=color, lw=1.65,
                alpha=0.92, zorder=3)
        ax.scatter(t[valid_mean], y[valid_mean], color=color,
                   s=14, linewidths=0, zorder=4)

        # Sample SD (ddof=1) requires at least two contributing seed metrics.
        # The band is not a confidence interval or a standard error on the mean.
        # 'where' prevents shading across missing/undefined SD measurements.
        valid_sd = valid_mean & np.isfinite(sd) & (sd >= 0) & (count >= 2)
        if np.any(valid_sd):
            lower = np.maximum(0.0, y - sd)
            upper = y + sd
            ax.fill_between(
                t, lower, upper, where=valid_sd,
                color=color, alpha=SD_SHADE_ALPHA,
                linewidth=0, zorder=2,
            )

    ax.set_title(title, pad=7)
    ax.set_xlabel('Cluster time [Myr]')
    ax.set_ylabel(f'Spread [{unit}]')
    ax.yaxis.labelpad = 15
    ax.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))
    ax.set_xlim(1.0, 20.0)
    ax.set_ylim(bottom=0)
    ax.grid(alpha=0.20, lw=0.6)


def make_figure(ensemble):
    # Match the revised single-seed 2 rows x 4 columns paper layout.
    fig, axes = plt.subplots(2, 4, figsize=(20.0, 9.0), sharex=True)

    for r, sigma in enumerate(SIGMA_ORDER):
        for c, (diagram_key, title, unit) in enumerate(DIAGRAMS):
            plot_spread_panel(axes[r, c], ensemble, sigma,
                              diagram_key, title, unit)

        # Keep Sigma separate from 'Spread [dex]' using the same coordinates
        # and margin as the final single-seed paper figure.
        axes[r, 0].yaxis.set_label_coords(-0.26, 0.5)
        axes[r, 0].text(
            -0.45, 0.5,
            rf'$\Sigma_{{\rm cloud}}={sigma:g}$' + '\n'
            + r'$\mathrm{g\,cm^{-2}}$',
            transform=axes[r, 0].transAxes,
            ha='center', va='center', rotation=90,
            fontsize=FONT_SIGMA,
        )

    mass_handles = [
        Line2D([0], [0], color=MASS_COLORS[m], lw=2,
               label=rf'$M_{{\rm cl}}={m:,}\ M_\odot$')
        for m in MASS_ORDER
    ]
    sd_handle = Patch(
        facecolor='0.45', edgecolor='none', alpha=0.20,
        label=r'Shaded regions: $\pm 1$ sample SD',
    )

    # Center over the subplot grid rather than at the physical canvas midpoint:
    # (left + right) / 2 = (0.17 + 0.985) / 2 = 0.5775.
    grid_center = (0.17 + 0.985) / 2
    fig.suptitle(
        'Cluster-mass dependence of CMD and H-R spread\n'
        + rf'$\epsilon_{{\rm ff}}={EPSILON_FF:g}$; equal-seed ensemble mean',
        x=grid_center, y=1.025, fontsize=FONT_FIG_TITLE,
    )
    fig.legend(
        handles=mass_handles + [sd_handle],
        loc='upper center', bbox_to_anchor=(grid_center, 0.91),
        ncol=4, frameon=False, fontsize=FONT_LEGEND,
        borderpad=0.75, labelspacing=0.65,
        handletextpad=0.65, columnspacing=1.1,
        markerscale=1.3,
    )
    fig.subplots_adjust(
        left=0.17, right=0.985,
        bottom=0.08, top=0.77,
        wspace=0.40, hspace=0.33,
    )
    return fig


def main():
    ensemble = read_ensemble_statistics()
    print(f'Read {len(ensemble):,} ensemble rows from {ENSEMBLE_CSV}')
    for sigma in SIGMA_ORDER:
        for mass in MASS_ORDER:
            sub = ensemble.loc[
                np.isclose(ensemble['sigma_cloud_g_cm2'], sigma)
                & ensemble['cluster_mass_msun'].eq(mass)
            ]
            n = pd.to_numeric(sub['n_contributing'], errors='coerce')
            print(f'  Sigma={sigma:g}, M={mass:5d}: '
                  f'{len(sub)} diagram/snapshot rows, '
                  f'contributing seeds {n.min():g}–{n.max():g}'
                  if len(sub) else
                  f'  WARNING: no data for Sigma={sigma:g}, M={mass}')

    fig = make_figure(ensemble)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    if SAVE_PNG:
        png = OUTPUT_DIR / f'{FIGURE_STEM}.png'
        fig.savefig(png, dpi=300, bbox_inches='tight')
        print('Saved:', png.resolve())
    if SAVE_PDF:
        pdf = OUTPUT_DIR / f'{FIGURE_STEM}.pdf'
        fig.savefig(pdf, bbox_inches='tight')
        print('Saved:', pdf.resolve())
    if SHOW_FIGURE:
        plt.show()
    plt.close(fig)


if __name__ == '__main__':
    main()
