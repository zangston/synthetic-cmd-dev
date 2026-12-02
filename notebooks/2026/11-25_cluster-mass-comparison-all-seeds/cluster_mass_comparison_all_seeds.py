# %% [markdown]
# # Cluster-mass dependence of CMD / H-R spread: complete seed ensembles
#
# Three masses (300, 3000, 30000 Msun), two surface densities (0.1, 1.0
# g/cm^2), epsilon_ff=0.03, and ALL available numeric seed directories.
# Expected seeds per mass and Sigma: 200, 20, 2.
#
# IMPORTANT: Each realization's six-bin quartile-tail spread is measured
# independently. The plotted value is the EQUAL-SEED-WEIGHT mean of finite
# per-seed metrics, and shading is +/- one sample standard deviation (NOT SEM).
# Sources below 1 Myr retain the original prescription: model at 1 Myr.
#
# Output figures:
#  - Two Sigma-specific F182M-F200W ensemble-normalized CMD grids (mass x time)
#  - Two Sigma-specific four-panel spread evolution figures
#  - One combined two-Sigma x four-diagram spread evolution figure
#  - Coverage diagnostics, peak-spread and star-formation-duration diagnostics
# Each figure is saved as PDF and high-resolution PNG.
#
# This intentionally preserves the ORIGINAL non-resolution-aware finite-
# population treatment via converter.to_spicea_table(snapshot), for direct
# methodological comparison with the previous mass experiment. The physical
# H-R diagram is a separate intrinsic diagnostic; no angular resolution is
# assigned to it.
#
# Jupytext percent-format script; execute on the simulation cluster.

# %%
from __future__ import annotations

import contextlib
import io
import json
import math
import os
import sys
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from astropy.table import Column, Table
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D
from spisea import atmospheres, reddening, synthetic
from nbody6tools import Reader
from nbody62spisea import converter

# Publication figure typography (matches the other revised plot scripts).
# These settings change plots only, not the simulation/ensemble calculations.
FONT_AXIS_LABEL = 14
FONT_TICKS = 13
FONT_PANEL_TITLE = 15
FONT_FIGURE_TITLE = 16
FONT_LEGEND = 12
FONT_ANNOTATION = 13

plt.rcParams.update({
    'font.size': FONT_TICKS,
    'axes.labelsize': FONT_AXIS_LABEL,
    'axes.titlesize': FONT_PANEL_TITLE,
    'xtick.labelsize': FONT_TICKS,
    'ytick.labelsize': FONT_TICKS,
    'legend.fontsize': FONT_LEGEND,
    'figure.titlesize': FONT_FIGURE_TITLE,
})

sys.path.append('/home/wyz5rge/synthetic-cmd-dev/cmd_generator')
import interpolator  # noqa: E402


# %% [markdown]
# ## Experiment configuration

# %%
SIMULATION_BASE = Path('/standard/Tan_JC/backup_protoclusters/multiples')
MASS_DIRECTORY = {300: 'M300', 3000: 'M3000new', 30000: 'M30000'}
EXPECTED_N_SEEDS = {300: 200, 3000: 20, 30000: 2}
SIGMA_DIR_CANDIDATES = {
    0.1: ('sigma0p1',),
    1.0: ('sigma1', 'sigma1p0', 'sigma1p00'),
}
EPSILON_FF = 0.03
EFF_DIRECTORY = 'sfe_ff003'
FIDUCIAL_DIRECTORY = 'fiducial'

UPDATED_MERGED_ROOT = Path(
    '/home/wyz5rge/SPISEA/evolution/merged/baraffe_pisa_ekstrom_parsec/'
)
OUTPUT_DIR = Path.cwd() / 'cluster_mass_comparison_all_seeds_outputs'
CACHE_DIR = Path.cwd() / 'cluster_mass_comparison_all_seeds_cache'
ISO_CACHE_DIR = Path.cwd() / 'iso_cache'

RECOMPUTE_REALIZATIONS = False  # Set True to recompute ALL seed metrics.
RETRY_FAILED_SNAPSHOTS = True
SHOW_FIGURES = False  # Avoid displaying extremely large figures on Rivanna.
WRITE_PNG = True
WRITE_PDF = True
STRICT_SEED_COUNTS = False  # Set True if exactly 200/20/2 MUST exist.

USE_ROTATING_MERGED = False
AKS = 0.0
DISTANCE_PC = 410.0
METALLICITY = 0.0
ATM_FUNC = atmospheres.get_BTSettl_2015_atmosphere
RED_LAW = reddening.RedLawHosek18b()

ISO_AGES_MYR = np.arange(1.0, 20.0 + 0.25, 0.5)
ISO_LOG_AGES = np.log10(ISO_AGES_MYR * 1.0e6)
ANALYSIS_TIMES_MYR = np.arange(1.0, 20.0 + 0.25, 0.5)
CMD_DISPLAY_TIMES_MYR = (1.0, 2.0, 3.0, 5.0, 10.0, 20.0)

TEFF_MIN_K, TEFF_MAX_K = 3000.0, 3600.0
N_BINS = 6
MIN_STARS_PER_BIN = 8
HR_TEFF_BIN_EDGES_K = np.linspace(TEFF_MIN_K, TEFF_MAX_K, N_BINS + 1)
REFERENCE_BIN_AGE_MYR = 1.0
CLIP_YOUNG_TO_GRID = True  # ORIGINAL 1 Myr assumption, as requested.
L_SUN_WATTS = 3.846e26

# Fixed CMD density grid. Each seed contributes a unit-normalized 2-D
# histogram, so 200 small-cluster seeds do NOT overwhelm the other masses.
CMD_COLOR_RANGE = (-0.03, 0.67)
CMD_MAG_RANGE = (-5.0, 22.0)
CMD_COLOR_BINS = 100
CMD_MAG_BINS = 110
CMD_X_EDGES = np.linspace(*CMD_COLOR_RANGE, CMD_COLOR_BINS + 1)
CMD_Y_EDGES = np.linspace(*CMD_MAG_RANGE, CMD_MAG_BINS + 1)
CMD_NORM = LogNorm(vmin=1.0e-5, vmax=2.0e-2)

FILTER_OBSMODES = {
    'F070W': 'jwst,F070W',
    'F182M': 'jwst,F182M',
    'F200W': 'jwst,F200W',
    'F555W': 'wfc3,uvis1,f555w',
    'F814W': 'wfc3,uvis1,f814w',
}
ALL_FILTERS = list(FILTER_OBSMODES.values())
FILTER_NAMES = list(FILTER_OBSMODES)

# Explicit pairwise calls avoid a compatibility problem in custom versions
# of interpolator.interpolate that accept two magnitude columns per call.
FILTER_PAIRS = (
    ('F070W', 'F200W'),
    ('F182M', 'F200W'),
    ('F555W', 'F814W'),
)

MASS_COLORS = {
    300: '#2979B9',
    3000: '#E58A2B',
    30000: '#B74353',
}


@dataclass(frozen=True)
class Diagram:
    key: str
    title: str
    xlabel: str
    ylabel: str
    kind: str
    blue: str | None = None
    red: str | None = None
    y_filter: str | None = None
    invert_x: bool = False
    invert_y: bool = False


DIAGRAMS = [
    Diagram('hr', r'$\log(L/L_\odot)$ vs. $T_{\rm eff}$',
            r'$T_{\rm eff}$ [K]', r'$\log(L/L_\odot)$', 'hr', invert_x=True),
    Diagram('f070w_f200w', 'JWST F070W - F200W',
            'F070W - F200W', 'F200W', 'cmd',
            'F070W', 'F200W', 'F200W', invert_y=True),
    Diagram('f182m_f200w', 'JWST F182M - F200W',
            'F182M - F200W', 'F200W', 'cmd',
            'F182M', 'F200W', 'F200W', invert_y=True),
    Diagram('hst_f555w_f814w', 'HST F555W - F814W',
            'F555W - F814W', 'F814W', 'cmd',
            'F555W', 'F814W', 'F814W', invert_y=True),
]
DIAGRAM_BY_KEY = {d.key: d for d in DIAGRAMS}

CATALOG_COLUMNS = [
    'mass', 'age_myr', 'age_used_myr', 'age_clipped_to_grid',
    'teff', 'luminosity_watts', 'log_luminosity_lsun', 'logg',
    *[f'mag_{name}' for name in FILTER_NAMES],
]


# %% [markdown]
# ## Helpers and simulation discovery

# %%
def mass_tag(mass):
    return f'M{int(mass)}'


def sigma_tag(sigma):
    return f'sigma{str(float(sigma)).replace(".", "p")}'


def time_tag(t):
    return f't{float(t):04.1f}'.replace('.', 'p')


def normalize_name(value):
    return ''.join(ch.lower() for ch in str(value) if ch.isalnum())


def save_fig(fig, stem):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    if WRITE_PNG:
        fig.savefig(OUTPUT_DIR / f'{stem}.png', dpi=300, bbox_inches='tight')
    if WRITE_PDF:
        fig.savefig(OUTPUT_DIR / f'{stem}.pdf', bbox_inches='tight')
    if SHOW_FIGURES:
        plt.show()
    else:
        plt.close(fig)


def seed_dir_for(mass, sigma):
    base = SIMULATION_BASE / MASS_DIRECTORY[mass]
    for candidate in SIGMA_DIR_CANDIDATES[sigma]:
        path = base / candidate / FIDUCIAL_DIRECTORY / EFF_DIRECTORY
        if path.is_dir():
            return path
    raise FileNotFoundError(
        f'Cannot find Sigma={sigma:g} directory for {mass} Msun. '
        f'Tried: {SIGMA_DIR_CANDIDATES[sigma]} under {base}'
    )


def discover_simulations():
    records, mapping = [], {}
    for sigma in SIGMA_DIR_CANDIDATES:
        for mass in MASS_DIRECTORY:
            root = seed_dir_for(mass, sigma)
            seeds = sorted(
                (p for p in root.iterdir() if p.is_dir() and p.name.isdigit()),
                key=lambda p: int(p.name),
            )
            count = len(seeds)
            expected = EXPECTED_N_SEEDS[mass]
            print(f'Sigma={sigma:g}, M={mass:5}: {count} seeds '
                  f'(expected {expected}) in {root}', flush=True)
            if count != expected:
                msg = f'Found {count} instead of {expected} seeds: {root}'
                if STRICT_SEED_COUNTS:
                    raise RuntimeError(msg)
                warnings.warn(msg)
            if count == 0:
                raise RuntimeError(f'No seeds under {root}')
            for seed in seeds:
                key = (float(sigma), int(mass), seed.name)
                mapping[key] = seed
                records.append({
                    'sigma_cloud_g_cm2': float(sigma),
                    'cluster_mass_msun': int(mass),
                    'epsilon_ff': EPSILON_FF,
                    'seed': seed.name,
                    'seed_number': int(seed.name),
                    'simulation_path': str(seed),
                    'n_expected_seeds': expected,
                    'n_discovered_in_group': count,
                })
    return mapping, pd.DataFrame(records)


# %% [markdown]
# ## SPISEA evolutionary model, isochrones, and fixed bins

# %%
class MergedBaraffePisaEkstromParsecDAT:
    """Read the same merged Baraffe/Pisa/Ekstrom/Parsec grids as the baseline."""

    def __init__(self, root_dir: Path | str, rot=False):
        self.root_dir = Path(root_dir).expanduser().resolve()
        self.rot = bool(rot)
        self.model_dir = str(self.root_dir)
        self.z_list = [0.015]
        self.z_solar = 0.015
        self.mass_list = []
        self.grid_dir = self.root_dir / ('z015_rot' if rot else 'z015_norot')
        if not self.grid_dir.is_dir():
            raise FileNotFoundError(self.grid_dir)
        self.age_file_map = {}
        for p in sorted(self.grid_dir.glob('iso_*.dat')):
            try:
                age = float(p.stem.split('_')[1])
            except (IndexError, ValueError):
                continue
            self.age_file_map[round(age, 2)] = p
        if not self.age_file_map:
            raise FileNotFoundError(f'No iso_*.dat files in {self.grid_dir}')
        self.age_list = np.asarray(sorted(self.age_file_map), float)

    def isochrone(self, age=1.0e6, metallicity=0.0):
        requested = math.log10(age)
        if requested < self.age_list[0] or requested > self.age_list[-1]:
            raise ValueError(f'logAge {requested:.4f} outside grid')
        selected = float(self.age_list[np.argmin(np.abs(self.age_list - requested))])
        path = self.age_file_map[round(selected, 2)]
        dtype = [
            ('mass', 'f8'), ('logT', 'f8'), ('logL', 'f8'), ('logg', 'f8'),
            ('logT_WR', 'f8'), ('mass_current', 'f8'), ('phase', 'i4'),
            ('model_ref', 'U32'),
        ]
        data = np.genfromtxt(path, comments='#', dtype=dtype, encoding='utf-8')
        iso = Table(np.atleast_1d(data))
        iso.add_column(Column(
            ~np.isclose(np.asarray(iso['logT'], float),
                        np.asarray(iso['logT_WR'], float),
                        rtol=0.0, atol=1e-8),
            name='isWR',
        ))
        iso.meta.update({
            'log_age': selected, 'log_age_requested': requested,
            'metallicity_in': metallicity, 'metallicity_act': 0.0,
            'source_file': str(path),
        })
        return iso


@dataclass
class IsoGrid:
    ages_myr: np.ndarray
    log_ages: np.ndarray
    isochrones: list
    coverage: pd.DataFrame
    filter_columns: dict[str, str]


def resolve_filter_column(colnames, filter_name):
    target = normalize_name(filter_name)
    candidates = [c for c in colnames
                  if normalize_name(c).startswith('m')
                  and normalize_name(c).endswith(target)]
    instrument = 'hst' if filter_name in {'F555W', 'F814W'} else 'jwst'
    preferred = [c for c in candidates if instrument in normalize_name(c)]
    if len(preferred) == 1:
        return preferred[0]
    if len(candidates) == 1:
        return candidates[0]
    raise KeyError(f'Cannot resolve {filter_name}; candidates={candidates}')


def build_iso_grid(evo_model):
    isos, coverage, columns = [], [], None
    for age, log_age in zip(ISO_AGES_MYR, ISO_LOG_AGES):
        print(f'Isochrone: {age:4.1f} Myr', flush=True)
        try:
            iso = synthetic.IsochronePhot(
                log_age, AKS, DISTANCE_PC, metallicity=METALLICITY,
                evo_model=evo_model, atm_func=ATM_FUNC, red_law=RED_LAW,
                filters=ALL_FILTERS, iso_dir=str(ISO_CACHE_DIR),
            )
            current_columns = {
                name: resolve_filter_column(iso.points.colnames, name)
                for name in FILTER_OBSMODES
            }
            if columns is None:
                columns = current_columns
                print('Isochrone filter columns:', columns, flush=True)
            elif current_columns != columns:
                raise RuntimeError('Isochrone magnitude columns changed between ages')
            isos.append(iso)
            coverage.append({'age_myr': age, 'status': 'success',
                             'n_points': len(iso.points), 'error': ''})
        except Exception as exc:
            isos.append(None)
            coverage.append({'age_myr': age, 'status': 'failed',
                             'n_points': 0, 'error': repr(exc)})
            print(f'  ISOCHRONE FAILED: {exc}', flush=True)
    cov = pd.DataFrame(coverage)
    cov.to_csv(OUTPUT_DIR / 'isochrone_coverage.csv', index=False)
    if columns is None or cov['status'].ne('success').any():
        raise RuntimeError('Missing/failed isochrones; see isochrone_coverage.csv')
    return IsoGrid(ISO_AGES_MYR.copy(), ISO_LOG_AGES.copy(), isos, cov, columns)


def nearest_iso_index(age_myr):
    age_myr = np.clip(age_myr, ISO_GRID.ages_myr.min(), ISO_GRID.ages_myr.max())
    return int(np.argmin(np.abs(ISO_GRID.ages_myr - age_myr)))


def isochrone_xy(iso, d):
    teff = np.asarray(iso.points['Teff'], float)
    if d.kind == 'hr':
        lum = np.asarray(iso.points['L'], float)
        y = np.full_like(lum, np.nan)
        good = np.isfinite(lum) & (lum > 0)
        y[good] = np.log10(lum[good] / L_SUN_WATTS)
        return teff, y, teff
    blue = np.asarray(iso.points[ISO_GRID.filter_columns[d.blue]], float)
    red = np.asarray(iso.points[ISO_GRID.filter_columns[d.red]], float)
    y = np.asarray(iso.points[ISO_GRID.filter_columns[d.y_filter]], float)
    return blue - red, y, teff


def color_at_teff(iso, d, target, half_width=250.0):
    x, _, teff = isochrone_xy(iso, d)
    mask = (np.isfinite(x) & np.isfinite(teff)
            & (teff >= target - half_width)
            & (teff <= target + half_width))
    t, c = teff[mask], x[mask]
    if len(t) < 2:
        raise RuntimeError(f'Insufficient Teff coverage for {d.key} at {target} K')
    order = np.argsort(t)
    t, c = t[order], c[order]
    ut, inv = np.unique(t, return_inverse=True)
    sums, counts = np.zeros_like(ut), np.zeros_like(ut)
    np.add.at(sums, inv, c)
    np.add.at(counts, inv, 1)
    uc = sums / counts
    if not (ut.min() <= target <= ut.max()):
        raise RuntimeError(f'{target:g} K not bracketed for {d.key}')
    return float(np.interp(target, ut, uc))


def build_static_bins():
    iso = ISO_GRID.isochrones[nearest_iso_index(REFERENCE_BIN_AGE_MYR)]
    out = {}
    for d in DIAGRAMS:
        if d.kind == 'hr':
            edges = HR_TEFF_BIN_EDGES_K.copy()
            x3000, x3600 = TEFF_MIN_K, TEFF_MAX_K
        else:
            x3000 = color_at_teff(iso, d, TEFF_MIN_K)
            x3600 = color_at_teff(iso, d, TEFF_MAX_K)
            edges = np.linspace(min(x3000, x3600), max(x3000, x3600), N_BINS + 1)
        out[d.key] = {'edges': edges, 'x_3000': x3000,
                      'x_3600': x3600, 'bin_width': float(edges[1] - edges[0])}
    return out


# %% [markdown]
# ## Finite-population interpolation, per source

# %%
def safe_interpolate_pair(age_myr, mass, two_filter_keys):
    try:
        with warnings.catch_warnings(), \
             contextlib.redirect_stdout(io.StringIO()), \
             contextlib.redirect_stderr(io.StringIO()):
            warnings.simplefilter('ignore')
            result = interpolator.interpolate(
                float(age_myr), float(mass),
                ISO_GRID.isochrones, ISO_GRID.log_ages, list(two_filter_keys),
            )
        if result is None:
            return None
        result = np.asarray(result, float).ravel()
        if result.size != 5 or not np.all(np.isfinite(result)):
            return None
        return result
    except Exception:
        return None


def interpolate_all_filters(age_myr, mass):
    """Three 2-band calls -> physical quantities plus all five magnitudes.

    The returned order matches CATALOG_COLUMNS / FILTER_NAMES:
    F070W, F182M, F200W, F555W, F814W.
    """
    answers = []
    for a, b in FILTER_PAIRS:
        pair_keys = (ISO_GRID.filter_columns[a], ISO_GRID.filter_columns[b])
        result = safe_interpolate_pair(age_myr, mass, pair_keys)
        if result is None:
            return None
        answers.append(result)
    uv, ir, hst = answers
    # The stellar evolution quantities should agree across pairwise calls;
    # only the magnitude columns depend on filter choice.
    phys = np.stack([r[:3] for r in answers], axis=0)
    if not np.allclose(phys, phys[0], rtol=1.0e-5, atol=1.0e-7):
        return None
    return np.asarray([
        uv[0], uv[1], uv[2],  # L(W), Teff(K), logg
        uv[3], ir[3], uv[4], hst[3], hst[4],
    ], dtype=float)


def load_finite_table(path, time_myr):
    root = os.path.abspath(str(path)) + os.sep
    snapshot = Reader.read_snapshot(root, time=float(time_myr))
    snapshot.to_physical()
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore',
                                message='divide by zero encountered in log10',
                                category=RuntimeWarning)
        return converter.to_spicea_table(snapshot)


def interpolate_population(masses, ages):
    rows = []
    counts = {
        'n_input': len(masses), 'nonfinite_mass': 0, 'nonpositive_mass': 0,
        'nonfinite_age': 0, 'younger_than_grid': 0, 'older_than_grid': 0,
        'interpolation_failed': 0, 'nonpositive_luminosity': 0, 'retained': 0,
    }
    amin, amax = float(ISO_AGES_MYR[0]), float(ISO_AGES_MYR[-1])
    for m, age in zip(masses, ages):
        m, age = float(m), float(age)
        if not np.isfinite(m):
            counts['nonfinite_mass'] += 1
            continue
        if m <= 0:
            counts['nonpositive_mass'] += 1
            continue
        if not np.isfinite(age):
            counts['nonfinite_age'] += 1
            continue
        if age < amin:
            counts['younger_than_grid'] += 1
            if not CLIP_YOUNG_TO_GRID:
                continue
        if age > amax:
            counts['older_than_grid'] += 1
            continue
        used_age = max(age, amin)
        clipped = used_age != age
        result = interpolate_all_filters(used_age, m)
        if result is None:
            counts['interpolation_failed'] += 1
            continue
        L, teff, logg = map(float, result[:3])
        if not np.isfinite(L) or L <= 0:
            counts['nonpositive_luminosity'] += 1
            continue
        row = {
            'mass': m, 'age_myr': age, 'age_used_myr': used_age,
            'age_clipped_to_grid': bool(clipped), 'teff': teff,
            'luminosity_watts': L, 'log_luminosity_lsun': np.log10(L / L_SUN_WATTS),
            'logg': logg,
        }
        row.update({f'mag_{filter_name}': float(value)
                    for filter_name, value in zip(FILTER_NAMES, result[3:])})
        rows.append(row)
        counts['retained'] += 1
    return pd.DataFrame(rows, columns=CATALOG_COLUMNS), counts


def catalog_xy(df, d):
    if d.kind == 'hr':
        return df['teff'].to_numpy(float), df['log_luminosity_lsun'].to_numpy(float)
    blue = df[f'mag_{d.blue}'].to_numpy(float)
    red = df[f'mag_{d.red}'].to_numpy(float)
    y = df[f'mag_{d.y_filter}'].to_numpy(float)
    return blue - red, y


def interval_mask(values, lo, hi, last=False):
    if last:
        return (values >= lo) & (values <= hi)
    return (values >= lo) & (values < hi)


def tail_spread(values):
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return np.nan, np.nan, np.nan
    q25, q75 = np.quantile(v, [0.25, 0.75])
    lo, hi = v[v <= q25], v[v >= q75]
    if len(lo) == 0 or len(hi) == 0:
        return np.nan, np.nan, np.nan
    lmean, hmean = float(lo.mean()), float(hi.mean())
    return hmean - lmean, lmean, hmean


def measure(df, d, sigma, mass, seed, t):
    edges = STATIC_BINS[d.key]['edges']
    x, y = catalog_xy(df, d)
    teff = df['teff'].to_numpy(float)
    finite = np.isfinite(x) & np.isfinite(y) & np.isfinite(teff)
    teff_ok = finite & (teff >= TEFF_MIN_K) & (teff <= TEFF_MAX_K)
    span = finite & interval_mask(x, edges[0], edges[-1], True)
    bins = []
    for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        x_selected = finite & interval_mask(x, lo, hi, i == N_BINS - 1)
        used = x_selected & teff_ok
        yy = y[used]
        if len(yy) >= MIN_STARS_PER_BIN:
            spread, low_mean, high_mean = tail_spread(yy)
        else:
            spread = low_mean = high_mean = np.nan
        bins.append({
            'sigma_cloud_g_cm2': sigma, 'cluster_mass_msun': mass,
            'epsilon_ff': EPSILON_FF, 'seed': seed, 'snapshot_time_myr': t,
            'diagram': d.key, 'bin_index': i,
            'x_low': float(lo), 'x_high': float(hi),
            'n_in_color_bin': int(x_selected.sum()),
            'n_stars': int(used.sum()),
            'n_rejected_by_teff': int((x_selected & ~teff_ok).sum()),
            'lower_tail_mean': low_mean, 'upper_tail_mean': high_mean,
            'bin_spread': spread, 'valid_bin': bool(np.isfinite(spread)),
        })
    valid = [b['bin_spread'] for b in bins if b['valid_bin']]
    summary = {
        'sigma_cloud_g_cm2': sigma, 'cluster_mass_msun': mass,
        'epsilon_ff': EPSILON_FF, 'seed': seed, 'snapshot_time_myr': t,
        'diagram': d.key, 'diagram_title': d.title,
        'spread_metric': float(np.mean(valid)) if valid else np.nan,
        'spread_all_six_bins': float(np.mean(valid)) if len(valid) == N_BINS else np.nan,
        'n_valid_bins': len(valid), 'n_total_bins': N_BINS,
        'n_catalog_sources': len(df),
        'n_retained_in_temperature_band': int(teff_ok.sum()),
        'n_in_bin_span': int(span.sum()),
        'n_rejected_by_teff': int((span & ~teff_ok).sum()),
        'age_spread_p95_minus_p05_myr': (
            float(np.percentile(df['age_myr'], 95) -
                  np.percentile(df['age_myr'], 5)) if len(df) else np.nan
        ),
    }
    return summary, bins


def normalized_cmd_density(df):
    d = DIAGRAM_BY_KEY['f182m_f200w']
    x, y = catalog_xy(df, d)
    good = np.isfinite(x) & np.isfinite(y)
    hist = np.histogram2d(x[good], y[good], bins=(CMD_X_EDGES, CMD_Y_EDGES))[0]
    in_range = hist.sum()
    if in_range:
        hist = hist / in_range
    return hist.astype(np.float32), int(in_range)


def get_last_formation_time(sim_path):
    """The latest *sampled system insertion* time in gradual.97 (Myr)."""
    path = Path(sim_path) / 'gradual.97'
    last = 0.0
    if not path.is_file():
        return np.nan
    with path.open() as fh:
        for line in fh:
            fields = line.split()
            if len(fields) < 3 or fields[0].upper() not in {'SINGLE', 'BINARY'}:
                continue
            if fields[1].upper() == 'TIME':
                continue
            try:
                last = max(last, float(fields[2]))
            except ValueError:
                continue
    return last


# %% [markdown]
# ## Per-realization checkpoint cache (mass / Sigma / seed / snapshot)

# %%
RUN_SIGNATURE = {
    'version': 'mass-seed-ensemble-20261125-1',
    'evolution_model': str(UPDATED_MERGED_ROOT),
    'use_rotating': USE_ROTATING_MERGED,
    'distance_pc': DISTANCE_PC, 'aks': AKS, 'metallicity': METALLICITY,
    'atm_func': getattr(ATM_FUNC, '__name__', str(ATM_FUNC)),
    'red_law': type(RED_LAW).__name__,
    'iso_ages_myr': ISO_AGES_MYR.tolist(),
    'analysis_times_myr': ANALYSIS_TIMES_MYR.tolist(),
    'minimum_stars_per_bin': MIN_STARS_PER_BIN,
    'teff_band_k': [TEFF_MIN_K, TEFF_MAX_K],
    'clip_young_to_grid': CLIP_YOUNG_TO_GRID,
    'filter_mappings': FILTER_OBSMODES,
    'filter_pairs': [list(pair) for pair in FILTER_PAIRS],
    'reference_bin_age_myr': REFERENCE_BIN_AGE_MYR,
    'cmd_density_x_edges': CMD_X_EDGES.tolist(),
    'cmd_density_y_edges': CMD_Y_EDGES.tolist(),
    'cmd_display_times': list(CMD_DISPLAY_TIMES_MYR),
    'static_bin_edges': None,  # Populated in main() after SPISEA grid loading.
    'diagrams': [asdict(d) for d in DIAGRAMS],
}


def cache_paths(sigma, mass, seed):
    root = CACHE_DIR / sigma_tag(sigma) / mass_tag(mass) / f'seed_{seed}'
    return {
        'root': root,
        'signature': root / 'config.json',
        'summary': root / 'spread_summary.csv',
        'bins': root / 'spread_bins.csv',
        'accounting': root / 'interpolation_accounting.csv',
    }


def read_rows(path):
    if not path.exists():
        return []
    try:
        df = pd.read_csv(path, dtype={'seed': str})
    except pd.errors.EmptyDataError:
        return []
    return df.to_dict('records')


def atomic_csv(path, rows):
    tmp = path.with_suffix(path.suffix + '.tmp')
    pd.DataFrame(rows).to_csv(tmp, index=False)
    tmp.replace(path)


def run_one_realization(sigma, mass, seed, sim_path):
    paths = cache_paths(sigma, mass, seed)
    root = paths['root']
    root.mkdir(parents=True, exist_ok=True)
    valid_cache = False
    if not RECOMPUTE_REALIZATIONS and paths['signature'].exists():
        try:
            valid_cache = json.loads(paths['signature'].read_text()) == RUN_SIGNATURE
        except (ValueError, OSError):
            pass

    if valid_cache:
        summaries = {
            (round(float(x['snapshot_time_myr']), 4), x['diagram']): x
            for x in read_rows(paths['summary'])
        }
        bins = {
            (round(float(x['snapshot_time_myr']), 4),
             x['diagram'], int(x['bin_index'])): x
            for x in read_rows(paths['bins'])
        }
        accounting = {
            round(float(x['snapshot_time_myr']), 4): x
            for x in read_rows(paths['accounting'])
        }
    else:
        summaries, bins, accounting = {}, {}, {}
        paths['signature'].write_text(json.dumps(RUN_SIGNATURE, indent=2))

    display_times = {round(t, 4) for t in CMD_DISPLAY_TIMES_MYR}
    for time_myr in ANALYSIS_TIMES_MYR:
        t = round(float(time_myr), 4)
        density_path = root / f'cmd_density_{time_tag(t)}.npz'
        done = (
            t in accounting and accounting[t].get('status') == 'success'
            and all((t, d.key) in summaries for d in DIAGRAMS)
            and all((t, d.key, i) in bins
                    for d in DIAGRAMS for i in range(N_BINS))
            and (t not in display_times or density_path.is_file())
        )
        if done and valid_cache:
            continue
        if (valid_cache and not RETRY_FAILED_SNAPSHOTS and
                t in accounting and accounting[t].get('status') == 'failed'):
            continue
        print(f'    snapshot t={t:4.1f} Myr', flush=True)
        base = {'sigma_cloud_g_cm2': sigma, 'cluster_mass_msun': mass,
                'epsilon_ff': EPSILON_FF, 'seed': seed,
                'snapshot_time_myr': t}
        try:
            table = load_finite_table(sim_path, t)
            ages = np.asarray(table['age'], float)
            masses = np.asarray(table['mass'], float)
            df, counts = interpolate_population(masses, ages)
            for d in DIAGRAMS:
                summ, detail = measure(df, d, sigma, mass, seed, t)
                summaries[(t, d.key)] = summ
                for item in detail:
                    bins[(t, d.key, int(item['bin_index']))] = item
            if t in display_times:
                density, n_in_range = normalized_cmd_density(df)
                np.savez_compressed(density_path,
                                    density=density, n_in_range=n_in_range)
            accounting[t] = {**base, 'status': 'success', 'error': '', **counts,
                             'fraction_younger_than_grid': (
                                 counts['younger_than_grid'] / counts['n_input']
                                 if counts['n_input'] else np.nan)}
        except Exception as exc:
            # Do not accidentally retain an old partial metric if recomputation
            # of this snapshot fails; all four diagrams must be consistent.
            for d in DIAGRAMS:
                summaries.pop((t, d.key), None)
                for i in range(N_BINS):
                    bins.pop((t, d.key, i), None)
            accounting[t] = {**base, 'status': 'failed', 'error': repr(exc)}
            print(f'      FAILED: {exc}', flush=True)
        # A snapshot checkpoint makes runs restartable even for 30,000 Msun.
        atomic_csv(paths['summary'], list(summaries.values()))
        atomic_csv(paths['bins'], list(bins.values()))
        atomic_csv(paths['accounting'], list(accounting.values()))

    return (pd.DataFrame(list(summaries.values())),
            pd.DataFrame(list(bins.values())),
            pd.DataFrame(list(accounting.values())))


# %% [markdown]
# ## Ensemble averages, equal weight per seed (NOT per stellar component)

# %%
def ensemble_statistics(df_metrics, inventory=None):
    """Equal-seed mean, and coverage relative to discovered seeds."""
    groups = ('sigma_cloud_g_cm2', 'cluster_mass_msun',
              'epsilon_ff', 'diagram', 'diagram_title', 'snapshot_time_myr')
    discovered = {}
    if inventory is not None:
        for (sigma, mass), group in inventory.groupby(
                ['sigma_cloud_g_cm2', 'cluster_mass_msun']):
            discovered[(float(sigma), int(mass))] = group['seed'].nunique()
    rows = []
    for keys, sub in df_metrics.groupby(list(groups), sort=True):
        values = pd.to_numeric(sub['spread_metric'], errors='coerce').to_numpy(float)
        finite = values[np.isfinite(values)]
        complete = pd.to_numeric(sub['spread_all_six_bins'], errors='coerce').to_numpy(float)
        all_six = complete[np.isfinite(complete)]
        valid_bins = pd.to_numeric(sub['n_valid_bins'], errors='coerce').to_numpy(float)
        n = len(finite)
        label = dict(zip(groups, keys))
        n_discovered = discovered.get(
            (float(label['sigma_cloud_g_cm2']), int(label['cluster_mass_msun'])),
            len(sub)
        )
        rows.append({
            **label, 'n_contributing': n,
            'n_seed_rows': len(sub),
            'n_discovered_seeds': n_discovered,
            'n_expected_seeds': EXPECTED_N_SEEDS[int(label['cluster_mass_msun'])],
            'n_all_six_bins': len(all_six),
            'fraction_all_six_bins': len(all_six) / n_discovered,
            'mean_valid_bins': float(np.nanmean(valid_bins)),
            'mean': float(np.mean(finite)) if n else np.nan,
            'std': float(np.std(finite, ddof=1)) if n > 1 else np.nan,
            'sem': float(np.std(finite, ddof=1) / np.sqrt(n)) if n > 1 else np.nan,
            'median': float(np.median(finite)) if n else np.nan,
            'p16': float(np.percentile(finite, 16)) if n else np.nan,
            'p84': float(np.percentile(finite, 84)) if n else np.nan,
            'mean_all_six_bins': float(np.mean(all_six)) if len(all_six) else np.nan,
            'std_all_six_bins': (float(np.std(all_six, ddof=1))
                                 if len(all_six) > 1 else np.nan),
        })
    return pd.DataFrame(rows)


def ensemble_row(ens, sigma, mass, t, dkey):
    sub = ens.loc[
        np.isclose(ens['sigma_cloud_g_cm2'], sigma)
        & ens['cluster_mass_msun'].eq(mass)
        & np.isclose(ens['snapshot_time_myr'], t)
        & ens['diagram'].eq(dkey)
    ]
    return sub.iloc[0] if len(sub) == 1 else None


def unit(d):
    return 'dex' if d.kind == 'hr' else 'mag'


def draw_spread(ax, ensemble, d, sigma):
    for mass in MASS_DIRECTORY:
        sub = ensemble.loc[
            np.isclose(ensemble['sigma_cloud_g_cm2'], sigma)
            & ensemble['cluster_mass_msun'].eq(mass)
            & ensemble['diagram'].eq(d.key)
        ].sort_values('snapshot_time_myr')
        if sub.empty:
            continue
        t = sub['snapshot_time_myr'].to_numpy(float)
        y = sub['mean'].to_numpy(float)
        sd = sub['std'].to_numpy(float)
        color = MASS_COLORS[mass]
        ax.plot(t, y, marker='o', ms=2.5, lw=1.8, color=color,
                label=rf'$M_{{\rm cl}}={mass:,}\,M_\odot$')
        valid_sd = np.isfinite(y) & np.isfinite(sd)
        ax.fill_between(t, np.maximum(0.0, y - np.nan_to_num(sd)),
                        y + np.nan_to_num(sd), where=valid_sd,
                        color=color, alpha=0.16, linewidth=0)
    ax.set_title(d.title, fontsize=FONT_PANEL_TITLE)
    ax.set_ylabel(f'Spread [{unit(d)}]')
    ax.grid(alpha=0.22)
    ax.set_xlim(1.0, 20.0)
    ax.set_ylim(bottom=0)


def plot_spread_figures(ensemble):
    for sigma in SIGMA_DIR_CANDIDATES:
        fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.4),
                                 sharex=True, constrained_layout=False)
        fig.subplots_adjust(left=0.08, right=0.98, bottom=0.08,
                            top=0.76, wspace=0.25, hspace=0.34)
        for ax, d in zip(axes.flat, DIAGRAMS):
            draw_spread(ax, ensemble, d, sigma)
        for ax in axes[-1]:
            ax.set_xlabel('Cluster time [Myr]')
        handles = [Line2D([0], [0], color=MASS_COLORS[m], marker='o', lw=2,
                          label=rf'$M_{{\rm cl}}={m:,}\,M_\odot$')
                   for m in MASS_DIRECTORY]
        fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.5, 0.90),
                   ncol=3, frameon=False, fontsize=FONT_LEGEND)
        fig.suptitle(rf'Cluster-mass dependence, $\Sigma_{{\rm cloud}}={sigma:g}$ '
                     rf'g cm$^{{-2}}$, $\epsilon_{{\rm ff}}={EPSILON_FF:g}$'
                     '\nMean across seeds; shading = ±1 sample SD', fontsize=FONT_FIGURE_TITLE, y=0.98)
        save_fig(fig, f'spread_four_panel_{sigma_tag(sigma)}')

    fig, axes = plt.subplots(2, 4, figsize=(21.5, 10.0),
                             sharex=True, constrained_layout=False)
    fig.subplots_adjust(left=0.075, right=0.985, bottom=0.09,
                        top=0.76, wspace=0.32, hspace=0.33)
    for ridx, sigma in enumerate(SIGMA_DIR_CANDIDATES):
        for j, d in enumerate(DIAGRAMS):
            ax = axes[ridx, j]
            draw_spread(ax, ensemble, d, sigma)
            if j == 0:
                ax.text(-0.21, 0.5, rf'$\Sigma={sigma:g}$ g cm$^{{-2}}$',
                        va='center', ha='center', rotation=90,
                        fontsize=FONT_ANNOTATION, transform=ax.transAxes)
            if ridx == 1:
                ax.set_xlabel('Cluster time [Myr]')
    handles = [Line2D([0], [0], color=MASS_COLORS[m], marker='o', lw=2,
                      label=rf'$M_{{\rm cl}}={m:,}\,M_\odot$')
               for m in MASS_DIRECTORY]
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.5, 0.90),
               ncol=3, frameon=False, fontsize=FONT_LEGEND)
    fig.suptitle(r'Spread vs. cluster age: $\epsilon_{\rm ff}=0.03$'
                 '\nMean across seeds; shaded = ±1 sample SD', fontsize=FONT_FIGURE_TITLE, y=0.98)
    save_fig(fig, 'spread_combined_two_sigma_four_diagrams')


def plot_coverage(ensemble):
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 9.2), constrained_layout=False,
                             sharex=True, sharey=True)
    fig.subplots_adjust(left=0.08, right=0.98, bottom=0.09,
                        top=0.77, wspace=0.24, hspace=0.35)
    for ax, d in zip(axes.flat, DIAGRAMS):
        for sigma in SIGMA_DIR_CANDIDATES:
            for mass in MASS_DIRECTORY:
                sub = ensemble.loc[
                    np.isclose(ensemble['sigma_cloud_g_cm2'], sigma)
                    & ensemble['cluster_mass_msun'].eq(mass)
                    & ensemble['diagram'].eq(d.key)
                ].sort_values('snapshot_time_myr')
                if sub.empty:
                    continue
                ax.plot(sub['snapshot_time_myr'], 100.0 * sub['fraction_all_six_bins'],
                        color=MASS_COLORS[mass],
                        ls='-' if np.isclose(sigma, 0.1) else '--', lw=1.5)
        ax.set_title(d.title, fontsize=FONT_PANEL_TITLE)
        ax.set_ylabel('Seeds with six valid bins [%]')
        ax.set_xlabel('Cluster time [Myr]')
        ax.grid(alpha=0.2)
        ax.set_ylim(-2, 102)
    handles = [Line2D([0], [0], color=MASS_COLORS[m], lw=2,
                      label=f'{m:,} Msun') for m in MASS_DIRECTORY]
    handles += [Line2D([0], [0], color='black', ls='-', label='Sigma=0.1'),
                Line2D([0], [0], color='black', ls='--', label='Sigma=1.0')]
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.5, 0.90),
               ncol=5, frameon=False, fontsize=FONT_LEGEND)
    fig.suptitle('Coverage diagnostic: complete 6/6 spread bins', fontsize=FONT_FIGURE_TITLE, y=0.98)
    save_fig(fig, 'six_bin_metric_coverage')


def ensemble_density(mapping, sigma, mass, t):
    total = np.zeros((CMD_COLOR_BINS, CMD_MAG_BINS), dtype=float)
    n = 0
    total_sources_in_range = 0
    for (s, m, seed), _path in mapping.items():
        if not (np.isclose(sigma, s) and mass == m):
            continue
        p = cache_paths(s, m, seed)
        dpath = p['root'] / f'cmd_density_{time_tag(t)}.npz'
        if not dpath.is_file():
            continue
        # Prevent mixing histogram definitions from stale runs.
        try:
            if json.loads(p['signature'].read_text()) != RUN_SIGNATURE:
                continue
            with np.load(dpath) as z:
                arr = np.asarray(z['density'], float)
                n_in_range = int(z['n_in_range'])
            if arr.shape != total.shape or n_in_range == 0:
                continue
            total += arr
            total_sources_in_range += n_in_range
            n += 1
        except (OSError, KeyError, ValueError):
            continue
    return (total / n if n else total), n, total_sources_in_range


def plot_ensemble_cmd_figures(mapping, ensemble):
    d = DIAGRAM_BY_KEY['f182m_f200w']
    cmap = plt.get_cmap('magma').copy()
    cmap.set_bad('white')
    for sigma in SIGMA_DIR_CANDIDATES:
        fig, axes = plt.subplots(
            len(MASS_DIRECTORY), len(CMD_DISPLAY_TIMES_MYR),
            figsize=(24.0, 12.5), sharex=True, sharey=True,
            constrained_layout=True,
        )
        for i, mass in enumerate(MASS_DIRECTORY):
            for j, t in enumerate(CMD_DISPLAY_TIMES_MYR):
                ax = axes[i, j]
                density, n_seed, n_src = ensemble_density(mapping, sigma, mass, t)
                if n_seed:
                    ax.imshow(
                        np.ma.masked_less_equal(density.T, 0), origin='lower',
                        extent=(*CMD_COLOR_RANGE, *CMD_MAG_RANGE),
                        cmap=cmap, norm=CMD_NORM, aspect='auto',
                        interpolation='nearest', rasterized=True,
                    )
                fid_iso = ISO_GRID.isochrones[nearest_iso_index(t)]
                xx, yy, _ = isochrone_xy(fid_iso, d)
                ok = np.isfinite(xx) & np.isfinite(yy)
                ax.plot(xx[ok], yy[ok], lw=1, color='#888888', alpha=0.9)
                if i == 0:
                    ax.set_title(f'{t:g} Myr', fontsize=FONT_PANEL_TITLE)
                if j == 0:
                    ax.set_ylabel(f'{mass:,} Msun\nF200W [mag]')
                if i == len(MASS_DIRECTORY) - 1:
                    ax.set_xlabel('F182M - F200W [mag]')
                metric = ensemble_row(ensemble, sigma, mass, t, d.key)
                spread = float(metric['mean']) if metric is not None else np.nan
                n_metric = int(metric['n_contributing']) if metric is not None else 0
                spread_str = f'{spread:.2f}' if np.isfinite(spread) else 'N/A'
                ax.text(0.03, 0.96,
                        f'CMD seeds={n_seed}\nspread={spread_str} mag (n={n_metric})',
                        transform=ax.transAxes, va='top', ha='left', fontsize=FONT_ANNOTATION,
                        bbox={'facecolor': 'white', 'alpha': 0.85,
                              'edgecolor': 'none', 'pad': 2})
                if not n_seed:
                    ax.text(0.5, 0.5, 'No valid CMD density',
                            ha='center', va='center', transform=ax.transAxes)
                ax.set_xlim(*CMD_COLOR_RANGE)
                ax.set_ylim(*CMD_MAG_RANGE)
                ax.invert_yaxis()
        # Figure colorbar for normalized, equal-weight seed-averaged density.
        sm = plt.cm.ScalarMappable(norm=CMD_NORM, cmap=cmap)
        sm.set_array([])
        cb = fig.colorbar(sm, ax=axes.ravel().tolist(), fraction=0.012, pad=0.012)
        cb.set_label('Mean probability per CMD bin (each seed normalized)')
        cb.ax.tick_params(labelsize=FONT_TICKS)
        fig.suptitle(
            f'JWST F182M - F200W CMD evolution, '
            rf'$\Sigma_{{\rm cloud}}={sigma:g}$ g cm$^{{-2}}$, '
            rf'$\epsilon_{{\rm ff}}={EPSILON_FF:g}$'
            '\nEnsemble mean of unit-normalized CMD histograms; gray = snapshot-age isochrone',
            fontsize=FONT_FIGURE_TITLE,
        )
        save_fig(fig, f'cmd_ensemble_mass_by_time_{sigma_tag(sigma)}')


def build_peak_spread_table(df_metrics, inventory):
    """Per-seed peaks: do not confuse peaks of the mean with mean of peaks."""
    formation = inventory[[
        'sigma_cloud_g_cm2', 'cluster_mass_msun', 'seed', 'simulation_path',
    ]].copy()
    formation['last_insertion_time_myr'] = formation['simulation_path'].map(
        get_last_formation_time
    )
    formation = formation.drop(columns='simulation_path')
    grouping = ['sigma_cloud_g_cm2', 'cluster_mass_msun', 'seed', 'diagram']
    rows = []
    for keys, sub in df_metrics.groupby(grouping):
        good = sub.loc[np.isfinite(sub['spread_metric'])]
        peak = float(good['spread_metric'].max()) if len(good) else np.nan
        t_peak = (float(good.loc[good['spread_metric'].idxmax(),
                                 'snapshot_time_myr']) if len(good) else np.nan)
        rows.append(dict(zip(grouping, keys),
                         peak_spread=peak, t_peak_spread_myr=t_peak))
    peak_df = pd.DataFrame(rows).merge(
        formation,
        on=['sigma_cloud_g_cm2', 'cluster_mass_msun', 'seed'], how='left',
        validate='many_to_one',
    )
    return peak_df, formation


def peak_ensemble_statistics(peak):
    """Ensemble mean of PER-SEED maxima; not maximum of ensemble mean."""
    rows = []
    for (sigma, mass, dkey), sub in peak.groupby(
            ['sigma_cloud_g_cm2', 'cluster_mass_msun', 'diagram']):
        p = pd.to_numeric(sub['peak_spread'], errors='coerce').to_numpy(float)
        p = p[np.isfinite(p)]
        rows.append({
            'sigma_cloud_g_cm2': sigma, 'cluster_mass_msun': mass,
            'diagram': dkey, 'n_contributing': len(p),
            'n_seed_rows': len(sub),
            'mean_peak_spread': float(np.mean(p)) if len(p) else np.nan,
            'std_peak_spread': float(np.std(p, ddof=1)) if len(p) > 1 else np.nan,
            'median_peak_spread': float(np.median(p)) if len(p) else np.nan,
        })
    return pd.DataFrame(rows)


def plot_peak_spread_vs_mass(peak_ensemble):
    fig, axes = plt.subplots(2, 4, figsize=(21.5, 10.0),
                             constrained_layout=False, sharex=True)
    fig.subplots_adjust(left=0.075, right=0.98, bottom=0.10,
                        top=0.85, wspace=0.36, hspace=0.34)
    for i, sigma in enumerate(SIGMA_DIR_CANDIDATES):
        for j, d in enumerate(DIAGRAMS):
            ax = axes[i, j]
            sub = peak_ensemble[
                np.isclose(peak_ensemble['sigma_cloud_g_cm2'], sigma)
                & peak_ensemble['diagram'].eq(d.key)
            ].sort_values('cluster_mass_msun')
            if len(sub):
                x = sub['cluster_mass_msun'].to_numpy(float)
                y = sub['mean_peak_spread'].to_numpy(float)
                sd = sub['std_peak_spread'].to_numpy(float)
                # SD is undefined for a single seed, but its mean is still shown.
                ax.plot(x, y, lw=1.3, color='#555555', alpha=0.6)
                for k, mass in enumerate(x.astype(int)):
                    if not np.isfinite(y[k]):
                        continue
                    ax.errorbar([mass], [y[k]],
                                yerr=[sd[k]] if np.isfinite(sd[k]) else None,
                                color=MASS_COLORS[mass], marker='o', ms=6,
                                capsize=3, zorder=3)
            ax.set_xscale('log')
            ax.set_xlim(200, 45000)
            ax.set_xticks([300, 3000, 30000])
            ax.set_xticklabels(['300', '3,000', '30,000'])
            ax.set_ylim(bottom=0)
            ax.grid(alpha=0.22)
            ax.set_title(d.title, fontsize=FONT_PANEL_TITLE)
            if j == 0:
                ax.set_ylabel(rf'$\Sigma={sigma:g}$ g cm$^{{-2}}$'
                              '\nMean seed peak spread '
                              f'[{unit(d)}]')
            else:
                ax.set_ylabel(f'Peak spread [{unit(d)}]')
            if i == 1:
                ax.set_xlabel(r'$M_{\rm cl}$ [$M_\odot$]')
    fig.suptitle('Peak spread versus cluster mass\nMean of per-seed peaks;'
                 ' error bars = ±1 sample SD', fontsize=FONT_FIGURE_TITLE, y=0.98)
    save_fig(fig, 'mean_peak_spread_vs_cluster_mass')


def plot_formation_duration_vs_mass(formation):
    groups = formation.groupby(['sigma_cloud_g_cm2', 'cluster_mass_msun'])[
        'last_insertion_time_myr'
    ]
    stats = groups.agg(['mean', 'std', 'count']).reset_index()
    stats.to_csv(OUTPUT_DIR / 'formation_end_time_ensemble.csv', index=False)
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.4), constrained_layout=True,
                             sharey=True)
    for ax, sigma in zip(axes, SIGMA_DIR_CANDIDATES):
        sub = stats[np.isclose(stats['sigma_cloud_g_cm2'], sigma)]
        for row in sub.itertuples():
            m = int(row.cluster_mass_msun)
            ax.errorbar([m], [row.mean],
                        yerr=[row.std] if np.isfinite(row.std) else None,
                        color=MASS_COLORS[m], marker='o', ms=7, capsize=3)
        ax.set_xscale('log')
        ax.set_xticks(list(MASS_DIRECTORY))
        ax.set_xticklabels(['300', '3,000', '30,000'])
        ax.set_title(rf'$\Sigma_{{\rm cloud}}={sigma:g}$ g cm$^{{-2}}$')
        ax.set_xlabel(r'$M_{\rm cl}$ [$M_\odot$]')
        ax.grid(alpha=0.22)
    axes[0].set_ylabel('Last primordial system insertion time [Myr]')
    fig.suptitle('Duration of sampled star formation, mean ± sample SD',
                 fontsize=FONT_FIGURE_TITLE)
    save_fig(fig, 'formation_end_time_vs_cluster_mass')


# %% [markdown]
# ## Execute

# %%
def main():
    global ISO_GRID, STATIC_BINS, RUN_SIGNATURE
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    ISO_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    mapping, inventory = discover_simulations()
    inventory.to_csv(OUTPUT_DIR / 'simulation_inventory.csv', index=False)

    evolution = MergedBaraffePisaEkstromParsecDAT(
        UPDATED_MERGED_ROOT, rot=USE_ROTATING_MERGED)
    ISO_GRID = build_iso_grid(evolution)
    STATIC_BINS = build_static_bins()
    RUN_SIGNATURE['static_bin_edges'] = {
        k: v['edges'].tolist() for k, v in STATIC_BINS.items()
    }
    pd.DataFrame([
        {'diagram': d.key, 'edge_index': i, 'x_edge': float(v),
         'reference_age_myr': REFERENCE_BIN_AGE_MYR}
        for d in DIAGRAMS
        for i, v in enumerate(STATIC_BINS[d.key]['edges'])
    ]).to_csv(OUTPUT_DIR / 'static_bin_edges.csv', index=False)

    summary_files, bin_files, accounting_files = [], [], []
    for idx, ((sigma, mass, seed), path) in enumerate(mapping.items(), start=1):
        print('=' * 80, flush=True)
        print(f'[{idx}/{len(mapping)}] Sigma={sigma:g}, M={mass}, '
              f'seed={seed}', flush=True)
        s, b, a = run_one_realization(sigma, mass, seed, path)
        if len(s):
            summary_files.append(s)
        if len(b):
            bin_files.append(b)
        if len(a):
            accounting_files.append(a)

    if not summary_files:
        raise RuntimeError('No successful spread metrics: examine interpolation errors')
    df_metrics = pd.concat(summary_files, ignore_index=True)
    df_bins = pd.concat(bin_files, ignore_index=True) if bin_files else pd.DataFrame()
    df_accounting = pd.concat(accounting_files, ignore_index=True) if accounting_files else pd.DataFrame()
    df_metrics.to_csv(OUTPUT_DIR / 'spread_by_realization.csv', index=False)
    df_bins.to_csv(OUTPUT_DIR / 'spread_per_bin_by_realization.csv', index=False)
    df_accounting.to_csv(OUTPUT_DIR / 'interpolation_accounting.csv', index=False)

    ensemble = ensemble_statistics(df_metrics, inventory)
    ensemble.to_csv(OUTPUT_DIR / 'spread_ensemble_statistics.csv', index=False)
    print('Contributing seeds by Sigma, mass, and diagram (min/max across time):')
    print(ensemble.groupby(['sigma_cloud_g_cm2', 'cluster_mass_msun', 'diagram'])
          ['n_contributing'].agg(['min', 'max']).to_string(), flush=True)

    peak, formation = build_peak_spread_table(df_metrics, inventory)
    peak.to_csv(OUTPUT_DIR / 'peak_spread_by_realization.csv', index=False)
    peak_ensemble = peak_ensemble_statistics(peak)
    peak_ensemble.to_csv(OUTPUT_DIR / 'peak_spread_ensemble.csv', index=False)
    formation.to_csv(OUTPUT_DIR / 'formation_end_time_by_realization.csv', index=False)
    plot_spread_figures(ensemble)
    plot_coverage(ensemble)
    plot_peak_spread_vs_mass(peak_ensemble)
    plot_ensemble_cmd_figures(mapping, ensemble)
    plot_formation_duration_vs_mass(formation)

    metadata = {
        'experiment': 'cluster-mass ensemble comparison',
        'epsilon_ff': EPSILON_FF,
        'masses_msun': list(MASS_DIRECTORY),
        'sigma_cloud_g_cm2': list(SIGMA_DIR_CANDIDATES),
        'expected_seed_counts_per_sigma': EXPECTED_N_SEEDS,
        'discovered_total_realizations': len(mapping),
        'distance_pc': DISTANCE_PC,
        'age_cutoff_policy': 'clip stellar ages <1 Myr to 1 Myr for interpolation',
        'clipped_ages_retained_in_catalog_as_original': True,
        'population_representation': 'converter.to_spicea_table, as original script',
        'spread_definition': 'equal mean over valid six fixed bins; in each bin, '
                             'mean(y >= 75th percentile) - mean(y <= 25th percentile)',
        'full_bin_sensitivity': 'spread_all_six_bins requires exactly 6 valid bins',
        'seed_aggregation': 'equal-weight arithmetic mean of finite per-seed metrics',
        'seed_scatter': 'plus/minus 1 sample SD, ddof=1, not SEM',
        'cmd_ensemble_density': 'each seed 2-D histogram normalized to 1, '
                                'then equal-weight mean across seeds with sources in range',
        'run_signature': RUN_SIGNATURE,
    }
    (OUTPUT_DIR / 'analysis_metadata.json').write_text(json.dumps(metadata, indent=2))
    manifest = pd.DataFrame([
        ('simulation_inventory.csv', 'All discovered seed directories'),
        ('isochrone_coverage.csv', 'SPISEA isochrone grid build/read outcomes'),
        ('static_bin_edges.csv', 'Fixed six-bin geometry'),
        ('spread_by_realization.csv', 'Every per-seed spread per snapshot and diagram'),
        ('spread_per_bin_by_realization.csv', 'Per-seed bin measurements'),
        ('interpolation_accounting.csv', 'Interpolation and age-clip counts per snapshot'),
        ('spread_ensemble_statistics.csv', 'Equal-seed mean, sample SD, SEM, coverage'),
        ('peak_spread_by_realization.csv', 'Per-seed peak metric and peak time'),
        ('peak_spread_ensemble.csv', 'Mean and SD of per-seed peak spread'),
        ('mean_peak_spread_vs_cluster_mass.pdf/png', 'Mean seed peak spread vs cluster mass'),
        ('formation_end_time_by_realization.csv', 'Per-seed last formation time'),
        ('formation_end_time_ensemble.csv', 'Last formation time mean ± SD'),
        ('spread_four_panel_*.pdf/png', 'Separate Sigma four-diagram spread evolution'),
        ('spread_combined_two_sigma_four_diagrams.pdf/png', 'Both Sigma spread evolution'),
        ('cmd_ensemble_mass_by_time_*.pdf/png', 'Seed-average CMD density evolution'),
        ('six_bin_metric_coverage.pdf/png', 'Fraction with all six bins measured'),
        ('formation_end_time_vs_cluster_mass.pdf/png', 'Formation-duration dependence'),
    ], columns=['file', 'description'])
    manifest.to_csv(OUTPUT_DIR / 'output_manifest.csv', index=False)
    print('ALL DONE; outputs:', OUTPUT_DIR.resolve(), flush=True)
    print('Cache:', CACHE_DIR.resolve(), flush=True)


if __name__ == '__main__':
    main()
