"""
analyse.py — post-processing pipeline for the Mobile Environmental Sensor Node.

Reads a CSV produced by the FireBeetle firmware, filters to valid 3D GNSS
fixes, projects to UTM 56S (metres) so spatial distances are Euclidean, runs
ordinary kriging on gas resistance, and emits the following figures:

    1. sample_path.png                     — walked track over OSM basemap
    2. heatmap_kriged_unmasked.png         — raw kriged surface
    3. heatmap_kriged_masked.png           — kriged surface masked beyond
                                              the fitted variogram range
    4. heatmap_variance_unmasked.png       — raw kriging variance
    5. heatmap_variance_masked.png         — variance masked beyond range
    6. heatmap_panel_2x2.png               — combined 2x2 panel for Ch. 4

Mask justification (Option 1, geostatistical):
    The variogram's fitted "range" parameter is the distance beyond which
    samples become spatially uncorrelated. Kriging estimates beyond this
    distance regress to the global sample mean with high variance — they
    are technically extrapolations dressed up as interpolations. Masking
    at the variogram range therefore restricts the displayed estimate to
    the region where kriging is genuinely informative.

Live interactive map is now handled by the Dash dashboard rather than this
post-processing pipeline (cf. dashboard.py).

Usage:
    python analyse.py sensorlog.csv
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyproj
from pykrige.ok import OrdinaryKriging
from scipy.spatial import cKDTree

import contextily as cx


# ────────────────────────── Configuration ──────────────────────────

# UTM zone 56 South covers Sydney. Converting lat/lon to metres in this
# projection means kriging distances are Euclidean and physically meaningful.
UTM_CRS = "EPSG:32756"          # UTM zone 56S
WGS84   = "EPSG:4326"           # what GNSS reports

# Filtering thresholds — relaxed for indoor/short surveys, tighten for
# Parramatta-Park-scale data.
MIN_FIX_TYPE = 3                # 3 = 3D fix
MAX_HDOP     = 5.0              # anything above this is unreliable
DEDUP_RADIUS_M = 2            # samples closer than this get averaged

# Grid resolution for the kriged surface (metres per pixel).
GRID_SPACING_M = 2.0

# Variogram model. "exponential" is a good default; "spherical" is the
# textbook alternative. pykrige can auto-select if we pass None, but
# explicit choices are more reproducible.
VARIOGRAM_MODEL = "exponential"

# Mask scaling factor applied to the variogram range. 1.0 means mask exactly
# at the fitted range; >1.0 allows a small margin beyond it; <1.0 is more
# conservative. The defensible default is 1.0.
MASK_RANGE_MULTIPLIER = 1.0

# Stationary noise analysis — see --stationary flag.
STATIONARY_MODE_HELP = (
    "Analyse a stationary recording instead of kriging. Useful for "
    "characterising sensor noise floors before/after field surveys."
)

# ────────────────────────── Data loading ──────────────────────────

def load_csv(path: Path) -> pd.DataFrame:
    """Load the firmware's CSV with appropriate dtypes."""
    df = pd.read_csv(path)
    # Coerce the timestamp column. Empty cells become NaT.
    df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"], errors="coerce", utc=True)
    return df


def filter_valid_fixes(df: pd.DataFrame) -> pd.DataFrame:
    """
    Keep only rows with a usable 3D GNSS fix.
    Drops the warm-up samples before the receiver acquired satellites.
    """
    before = len(df)

    # Force numeric conversion. Empty strings or non-parseable values
    # become NaN. Without this, lat/lon may remain as the string "" and
    # propagate NaN through downstream UTM projection.
    for col in ("fix_type", "satellites", "latitude", "longitude", "altitude_m", "hdop",
                "speed_mps", "heading_deg", "gas_ohm",
                "temperature_c", "humidity_pct", "pressure_hpa"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    mask = (
        df["fix_type"].between(MIN_FIX_TYPE, 5)        # u-blox fix types are 0-5
        & df["latitude"].between(-90, 90)              # physical lat range
        & df["longitude"].between(-180, 180)           # physical lon range
        & df["altitude_m"].between(-500, 9000)         # physically plausible
        & df["satellites"].between(0, 32)              # max satellites in solution
        & (df["hdop"] <= MAX_HDOP)
        & df["gas_ohm"].notna()
        & df["gas_ohm"].between(1000, 1_000_000)       # plausible BME680 range
    )
    out = df.loc[mask].copy().reset_index(drop=True)
    print(f"  filter_valid_fixes: kept {len(out)}/{before} rows "
          f"({100 * len(out) / before:.1f}%)")
    print(out.head(3).to_string())
    return out


def project_to_utm(df: pd.DataFrame) -> pd.DataFrame:
    """Add x/y columns (metres in UTM 56S) alongside lat/lon."""
    transformer = pyproj.Transformer.from_crs(WGS84, UTM_CRS, always_xy=True)
    x, y = transformer.transform(df["longitude"].values, df["latitude"].values)
    df = df.copy()
    df["x_m"] = x
    df["y_m"] = y
    return df


def deduplicate_nearby(df: pd.DataFrame, radius_m: float = DEDUP_RADIUS_M) -> pd.DataFrame:
    """
    Average samples that fall into the same `radius_m` spatial grid cell. This recovers
    the spatial-oversampling benefit discussed in Task 4 — multiple fixes
    at the same physical location get averaged into one point with reduced
    position uncertainty.

    Implementation: snap each point to a grid of `radius_m`, then groupby.
    """
    before = len(df)
    df = df.copy()
    df["_xgrid"] = (df["x_m"] / radius_m).round().astype(int)
    df["_ygrid"] = (df["y_m"] / radius_m).round().astype(int)

    # Average numerics, keep first timestamp for reference.
    numeric_cols = [c for c in df.columns
                    if df[c].dtype.kind in "fiu" and c not in ("_xgrid", "_ygrid")]
    grouped = df.groupby(["_xgrid", "_ygrid"], as_index=False)[numeric_cols].mean()

    print(f"  deduplicate_nearby: collapsed {before} → {len(grouped)} unique points "
          f"(radius={radius_m} m)")
    return grouped


# ────────────────────────── Kriging ──────────────────────────

def run_kriging(
    df: pd.DataFrame,
    value_col: str = "gas_ohm",
    grid_spacing_m: float = GRID_SPACING_M,
    margin_m: float = 20.0,
):
    """
    Run ordinary kriging on `value_col`, returning the kriged surface, its
    variance, the grid coordinates, and the fitted variogram range.

    The interpolation grid extends `margin_m` metres beyond the sample
    bounding box. Returning the fitted variogram range lets the caller
    use it as the mask threshold (the geostatistically-meaningful distance
    beyond which samples become spatially uncorrelated).

    Returns:
        z          : (ny, nx) array of estimated values
        var        : (ny, nx) array of kriging variance
        gridx      : (nx,)    array of grid x coordinates (metres)
        gridy      : (ny,)    array of grid y coordinates (metres)
        vario_range: float    fitted variogram range parameter (metres)
    """
    x = df["x_m"].values
    y = df["y_m"].values
    z = df[value_col].values

    # Grid extent.
    x_min, x_max = x.min() - margin_m, x.max() + margin_m
    y_min, y_max = y.min() - margin_m, y.max() + margin_m
    gridx = np.arange(x_min, x_max, grid_spacing_m)
    gridy = np.arange(y_min, y_max, grid_spacing_m)

    OK = OrdinaryKriging(
        x, y, z,
        variogram_model=VARIOGRAM_MODEL,
        coordinates_type="euclidean",
        enable_plotting=False,
        verbose=False,
    )
    z_grid, var_grid = OK.execute("grid", gridx, gridy)

    # Pull the fitted variogram parameters. For the exponential model
    # pykrige uses, the parameters are [sill, range, nugget].
    sill, vario_range, nugget = OK.variogram_model_parameters

    print(f"  run_kriging: surface {z_grid.shape} on {grid_spacing_m} m grid, "
          f"{len(x)} input points")
    print(f"  variogram: model={VARIOGRAM_MODEL}")
    print(f"             sill   = {sill:.3g}")
    print(f"             range  = {vario_range:.2f} m   ← mask threshold")
    print(f"             nugget = {nugget:.3g}")

    return z_grid, var_grid, gridx, gridy, vario_range


def mask_far_from_samples(grid_array, gridx, gridy, df, max_dist_m: float):
    """
    Return a masked copy of grid_array where all cells more than max_dist_m
    from any sample point are masked out. Masked pixels render transparent
    in matplotlib, so the basemap underneath shows through.

    Used for both the kriged surface and the variance grid.
    """
    tree = cKDTree(df[["x_m", "y_m"]].values)
    xx, yy = np.meshgrid(gridx, gridy)
    grid_points = np.column_stack([xx.ravel(), yy.ravel()])
    distances, _ = tree.query(grid_points, k=1)
    mask = distances.reshape(grid_array.shape) > max_dist_m

    n_total = mask.size
    n_masked = mask.sum()
    print(f"  mask_far_from_samples: masked {n_masked}/{n_total} cells "
          f"({100 * n_masked / n_total:.1f}%) beyond {max_dist_m:.1f} m")

    return np.ma.masked_array(grid_array, mask)


# ──────────────────── IDW (deterministic baseline) ────────────────────

# Inverse-distance weighting is the deterministic baseline against which
# ordinary kriging is compared (Objective O4). Unlike kriging, IDW has no
# statistical model of the field and produces no uncertainty estimate; it
# is included precisely so the kriging comparison has a reference point,
# mirroring the comparative-study framing in Chapter 2.

IDW_POWER = 2.0   # standard inverse-square weighting


def idw_interpolate(x_known, y_known, z_known, x_query, y_query,
                    power: float = IDW_POWER, eps: float = 1e-12):
    """
    Inverse-distance-weighted estimate at the query points.

    Each query value is the weighted mean of the known samples, with weights
    1 / d^power. The eps guard avoids division-by-zero when a query point
    coincides exactly with a sample (in which case that sample dominates,
    which is the correct exact-interpolator behaviour).

    Works for both scattered query points (LOOCV) and grids (flatten first).
    """
    x_known = np.asarray(x_known)
    y_known = np.asarray(y_known)
    z_known = np.asarray(z_known)
    x_query = np.atleast_1d(np.asarray(x_query))
    y_query = np.atleast_1d(np.asarray(y_query))

    out = np.empty(x_query.shape[0], dtype=float)
    for i in range(x_query.shape[0]):
        dx = x_known - x_query[i]
        dy = y_known - y_query[i]
        d2 = dx * dx + dy * dy
        # Exact hit: return that sample directly.
        hit = np.where(d2 < eps)[0]
        if hit.size:
            out[i] = z_known[hit[0]]
            continue
        w = 1.0 / np.power(d2, power / 2.0)
        out[i] = np.sum(w * z_known) / np.sum(w)
    return out


def run_idw(df: pd.DataFrame, value_col: str = "gas_ohm",
            grid_spacing_m: float = GRID_SPACING_M, margin_m: float = 20.0):
    """
    IDW counterpart to run_kriging. Returns the interpolated surface and the
    grid coordinates. There is no variance surface — IDW does not produce
    one, which is itself a point worth making in the thesis comparison.

    Returns:
        z_grid : (ny, nx) array of IDW estimates
        gridx  : (nx,) grid x coordinates (metres)
        gridy  : (ny,) grid y coordinates (metres)
    """
    x = df["x_m"].values
    y = df["y_m"].values
    z = df[value_col].values

    x_min, x_max = x.min() - margin_m, x.max() + margin_m
    y_min, y_max = y.min() - margin_m, y.max() + margin_m
    gridx = np.arange(x_min, x_max, grid_spacing_m)
    gridy = np.arange(y_min, y_max, grid_spacing_m)

    xx, yy = np.meshgrid(gridx, gridy)
    flat = idw_interpolate(x, y, z, xx.ravel(), yy.ravel())
    z_grid = flat.reshape(xx.shape)

    print(f"  run_idw: surface {z_grid.shape} on {grid_spacing_m} m grid, "
          f"{len(x)} input points, power={IDW_POWER}")
    return z_grid, gridx, gridy


# ──────────────────── LOOCV (cross-validation, O5 Layer 1) ────────────────────

def run_loocv(df: pd.DataFrame, value_col: str = "gas_ohm",
              method: str = "kriging", k_folds: int | None = None):
    """
    Leave-one-out (or k-fold) cross-validation of an interpolation method.

    For each held-out point, the value is predicted from all remaining
    points and compared to the measured value. Returns predicted/observed
    arrays plus aggregate error statistics.

    method   : "kriging" or "idw"
    k_folds  : if None, full LOOCV (one point held out at a time, O(N) fits).
               If set (e.g. 10), k-fold CV instead — far faster on large N,
               with essentially the same validation conclusion.

    Returns dict with keys: observed, predicted, rmse, mae, mean_error,
    bias_pct, r2, n_used, method, mode.
    """
    x = df["x_m"].values
    y = df["y_m"].values
    z = df[value_col].values
    n = len(z)

    predicted = np.full(n, np.nan)

    # Build fold assignment.
    if k_folds is None:
        # Full LOOCV: each point is its own fold.
        fold_of = np.arange(n)
        n_folds = n
        mode = "LOOCV"
    else:
        rng = np.random.default_rng(42)   # reproducible fold split
        fold_of = rng.integers(0, k_folds, size=n)
        n_folds = k_folds
        mode = f"{k_folds}-fold"

    print(f"  run_loocv: {mode} on {value_col} using {method}, "
          f"{n} points, {n_folds} folds")

    for f in range(n_folds):
        test_mask = (fold_of == f)
        train_mask = ~test_mask
        if test_mask.sum() == 0 or train_mask.sum() < 3:
            continue

        xt, yt, zt = x[train_mask], y[train_mask], z[train_mask]
        xq, yq = x[test_mask], y[test_mask]

        if method == "idw":
            preds = idw_interpolate(xt, yt, zt, xq, yq)
            predicted[test_mask] = preds
        elif method == "kriging":
            try:
                OK = OrdinaryKriging(
                    xt, yt, zt,
                    variogram_model=VARIOGRAM_MODEL,
                    coordinates_type="euclidean",
                    enable_plotting=False, verbose=False,
                )
                preds, _ = OK.execute("points", xq, yq)
                predicted[test_mask] = np.asarray(preds)
            except Exception as e:
                # Leave as NaN if this fold's fit fails; reported in n_used.
                pass
        else:
            raise ValueError(f"unknown method: {method}")

        # Progress ping for slow full-LOOCV kriging.
        if mode == "LOOCV" and method == "kriging" and (f + 1) % 200 == 0:
            print(f"    ... {f + 1}/{n_folds} points done")

    valid = ~np.isnan(predicted)
    obs = z[valid]
    pred = predicted[valid]
    err = pred - obs

    rmse = float(np.sqrt(np.mean(err ** 2)))
    mae = float(np.mean(np.abs(err)))
    mean_error = float(np.mean(err))
    value_range = float(obs.max() - obs.min())
    bias_pct = float(100.0 * mean_error / np.mean(obs)) if np.mean(obs) != 0 else float("nan")
    # Coefficient of determination of predicted vs observed.
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((obs - obs.mean()) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else float("nan")

    print(f"    {method:>8} {mode}: "
          f"RMSE={rmse:.1f}  MAE={mae:.1f}  "
          f"mean_err={mean_error:.1f} ({bias_pct:+.2f}%)  "
          f"R²={r2:.3f}  n={valid.sum()}/{n}")
    print(f"    (RMSE as % of value range: {100.0 * rmse / value_range:.1f}%)")

    return {
        "observed": obs, "predicted": pred,
        "rmse": rmse, "mae": mae, "mean_error": mean_error,
        "bias_pct": bias_pct, "r2": r2,
        "value_range": value_range,
        "n_used": int(valid.sum()), "n_total": n,
        "method": method, "mode": mode,
    }


def plot_loocv_comparison(krig_result, idw_result, value_col, out_path: Path):
    """
    Two-panel predicted-vs-observed scatter: kriging (left), IDW (right).
    Each panel shows the 1:1 line, the RMSE, and R². The headline
    method-comparison figure for Ch. 4.
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 7))

    for ax, res, label in (
        (axes[0], krig_result, "Ordinary kriging"),
        (axes[1], idw_result,  "IDW (baseline)"),
    ):
        obs = res["observed"]
        pred = res["predicted"]
        ax.scatter(obs, pred, s=10, alpha=0.4, edgecolor="none", color="#1f78b4")
        lo = min(obs.min(), pred.min())
        hi = max(obs.max(), pred.max())
        ax.plot([lo, hi], [lo, hi], "k--", lw=1, label="1:1")
        ax.set_xlabel(f"Observed {value_col}")
        ax.set_ylabel(f"Predicted {value_col}")
        ax.set_aspect("equal")
        ax.set_title(
            f"{label} - {res['mode']}\n"
            f"RMSE={res['rmse']:.0f}   "
            f"R²={res['r2']:.3f}   "
            f"n={res['n_used']}"
        )
        ax.legend(loc="upper left")
        ax.grid(True, alpha=0.3)

    # Improvement annotation.
    if idw_result["rmse"] > 0:
        improvement = 100.0 * (idw_result["rmse"] - krig_result["rmse"]) / idw_result["rmse"]
        fig.suptitle(
            f"Cross-validation: kriging vs IDW for {value_col}  "
            f"(kriging RMSE is {improvement:+.1f}% relative to IDW)",
            fontsize=13,
        )
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  saved {out_path}")


# ────────────────────────── Plotting ──────────────────────────

def _add_basemap(ax, df_latlon):
    """Add OpenStreetMap basemap. df_latlon must have 'latitude'/'longitude'."""
    try:
        cx.add_basemap(
            ax, crs=UTM_CRS,
            source=cx.providers.OpenStreetMap.Mapnik,
            attribution_size=6,
        )
    except Exception as e:
        # Offline / network blocked / cx not playing nicely — degrade
        # gracefully to no basemap.
        print(f"  (basemap unavailable: {e})")


def plot_sample_path(df: pd.DataFrame, out_path: Path):
    """Plot the walked path over a basemap."""
    fig, ax = plt.subplots(figsize=(9, 9))
    ax.plot(df["x_m"], df["y_m"], "-",
            color="#1f78b4", lw=1.5, alpha=0.7, label="Sample path")
    ax.scatter(df["x_m"], df["y_m"], c="#1f78b4", s=8, zorder=3)
    ax.scatter([df["x_m"].iloc[0]], [df["y_m"].iloc[0]],
               c="green", s=80, marker="o", edgecolor="black",
               zorder=5, label="Start")
    ax.scatter([df["x_m"].iloc[-1]], [df["y_m"].iloc[-1]],
               c="red", s=80, marker="s", edgecolor="black",
               zorder=5, label="End")
    ax.set_xlabel("UTM east (m)")
    ax.set_ylabel("UTM north (m)")
    ax.set_aspect("equal")
    ax.legend(loc="upper left")
    ax.set_title(f"Sample path - {len(df)} valid points")
    _add_basemap(ax, df)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  saved {out_path}")


# ── Drawing primitives. These render onto an existing Axes, so they
#    can be reused for both standalone figures and the 2×2 panel.

def _draw_kriged_surface(ax, df, z_grid, gridx, gridy, value_col,
                         title: str, vmin=None, vmax=None):
    """Draw kriged surface onto an existing Axes. Returns the imshow handle."""
    extent = (gridx.min(), gridx.max(), gridy.min(), gridy.max())
    ax.set_xlim(gridx.min(), gridx.max())
    ax.set_ylim(gridy.min(), gridy.max())

    # Basemap first so the raster sits on top.
    _add_basemap(ax, df)

    im = ax.imshow(
        z_grid, extent=extent, origin="lower",
        cmap="viridis", alpha=0.65, aspect="equal", zorder=2,
        vmin=vmin, vmax=vmax,
    )
    ax.scatter(
        df["x_m"], df["y_m"], c=df[value_col], cmap="viridis",
        vmin=vmin, vmax=vmax, s=10, edgecolor="black",
        linewidth=0.25, zorder=3,
    )
    ax.set_xlabel("UTM east (m)")
    ax.set_ylabel("UTM north (m)")
    ax.set_aspect("equal")
    ax.set_title(title)
    return im


def _draw_variance_surface(ax, df, var_grid, gridx, gridy,
                           title: str, vmin=None, vmax=None):
    """Draw variance grid onto an existing Axes. Returns the imshow handle."""
    extent = (gridx.min(), gridx.max(), gridy.min(), gridy.max())
    ax.set_xlim(gridx.min(), gridx.max())
    ax.set_ylim(gridy.min(), gridy.max())

    _add_basemap(ax, df)

    im = ax.imshow(
        var_grid, extent=extent, origin="lower",
        cmap="magma", alpha=0.65, aspect="equal", zorder=2,
        vmin=vmin, vmax=vmax,
    )
    ax.scatter(
        df["x_m"], df["y_m"], c="white",
        s=3, edgecolor="black", linewidth=0.2, zorder=3,
    )
    ax.set_xlabel("UTM east (m)")
    ax.set_ylabel("UTM north (m)")
    ax.set_aspect("equal")
    ax.set_title(title)
    return im


# ── Standalone (single-figure) wrappers, used outside the panel ──

def plot_kriged_surface(df, z_grid, gridx, gridy, value_col, out_path: Path,
                        title: str | None = None, vmin=None, vmax=None):
    fig, ax = plt.subplots(figsize=(9, 9))
    if title is None:
        title = f"Kriged surface - {value_col}"
    im = _draw_kriged_surface(ax, df, z_grid, gridx, gridy, value_col,
                              title, vmin=vmin, vmax=vmax)
    cbar = fig.colorbar(im, ax=ax, shrink=0.7, pad=0.02)
    cbar.set_label(value_col)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  saved {out_path}")


def plot_variance_surface(df, var_grid, gridx, gridy, out_path: Path,
                          title: str | None = None, vmin=None, vmax=None):
    fig, ax = plt.subplots(figsize=(9, 9))
    if title is None:
        title = "Kriging uncertainty (lower = more confident)"
    im = _draw_variance_surface(ax, df, var_grid, gridx, gridy,
                                title, vmin=vmin, vmax=vmax)
    cbar = fig.colorbar(im, ax=ax, shrink=0.7, pad=0.02)
    cbar.set_label("Kriging variance")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  saved {out_path}")


# ── The 2x2 combined panel (Approach C) ──

def plot_panel_2x2(df, z, var, z_masked, var_masked, gx, gy, value_col,
                   vario_range, mask_distance, out_path: Path):
    """
    Combined 2x2 figure for Ch. 4:
        Top-left      : kriged surface (unmasked)
        Top-right     : variance map (unmasked)
        Bottom-left   : kriged surface (masked beyond variogram range)
        Bottom-right  : variance map (masked beyond variogram range)

    All four panels share colour scales — surfaces use the same vmin/vmax,
    variances use the same vmin/vmax — so direct visual comparison is valid.
    """
    fig, axes = plt.subplots(2, 2, figsize=(18, 18))

    # Shared colour scales from unmasked data (so the masked panels show
    # where the visible corridor sits on the global range).
    z_vmin = float(np.nanmin(z))
    z_vmax = float(np.nanmax(z))
    v_vmin = float(np.nanmin(var))
    v_vmax = float(np.nanmax(var))

    # Top-left: unmasked kriged surface
    im_z_u = _draw_kriged_surface(
        axes[0, 0], df, z, gx, gy, value_col,
        title="(a) Kriged surface - full grid",
        vmin=z_vmin, vmax=z_vmax,
    )
    fig.colorbar(im_z_u, ax=axes[0, 0], shrink=0.7, pad=0.02, label=value_col)

    # Top-right: unmasked variance
    im_v_u = _draw_variance_surface(
        axes[0, 1], df, var, gx, gy,
        title="(b) Kriging variance - full grid",
        vmin=v_vmin, vmax=v_vmax,
    )
    fig.colorbar(im_v_u, ax=axes[0, 1], shrink=0.7, pad=0.02, label="Variance")

    # Bottom-left: masked kriged surface
    im_z_m = _draw_kriged_surface(
        axes[1, 0], df, z_masked, gx, gy, value_col,
        title=f"(c) Kriged surface - masked (d ≤ {mask_distance:.1f} m)",
        vmin=z_vmin, vmax=z_vmax,
    )
    fig.colorbar(im_z_m, ax=axes[1, 0], shrink=0.7, pad=0.02, label=value_col)

    # Bottom-right: masked variance
    im_v_m = _draw_variance_surface(
        axes[1, 1], df, var_masked, gx, gy,
        title=f"(d) Kriging variance - masked (d ≤ {mask_distance:.1f} m)",
        vmin=v_vmin, vmax=v_vmax,
    )
    fig.colorbar(im_v_m, ax=axes[1, 1], shrink=0.7, pad=0.02, label="Variance")

    fig.suptitle(
        f"Kriging output for {value_col}: full grid vs. variogram-range mask\n"
        f"(variogram range = {vario_range:.2f} m, mask multiplier "
        f"= {MASK_RANGE_MULTIPLIER:.1f}×)",
        fontsize=13, y=0.995,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  saved {out_path}")


# ────────────────────────── Stationary mode ──────────────────────────

def analyse_stationary(df: pd.DataFrame, out_dir: Path):
    """
    Analysis for stationary recordings (sensor sitting still on a bench).
    Produces GNSS scatter, per-channel time series, and a stats summary.
    Skips kriging since there's no spatial gradient to interpolate.
    """
    # ── GNSS position scatter ──
    fig, ax = plt.subplots(figsize=(8, 8))
    x_mean = df["x_m"].mean()
    y_mean = df["y_m"].mean()
    dx = df["x_m"].values - x_mean
    dy = df["y_m"].values - y_mean

    ax.scatter(dx, dy, c="#1f78b4", s=8, alpha=0.4, edgecolor="none")
    ax.scatter([0], [0], c="red", s=120, marker="+",
               linewidths=2, zorder=5, label="Mean position")
    ax.set_xlabel("East offset from mean (m)")
    ax.set_ylabel("North offset from mean (m)")
    ax.set_aspect("equal")
    ax.axhline(0, color="grey", lw=0.5, ls="--")
    ax.axvline(0, color="grey", lw=0.5, ls="--")
    ax.legend()

    sd_x = dx.std()
    sd_y = dy.std()
    # 2D circular error: 95% of points within this radius.
    r95 = np.quantile(np.sqrt(dx**2 + dy**2), 0.95)
    ax.set_title(
        f"GNSS stationary position scatter, n={len(df)}\n"
        f"σ_east={sd_x:.2f} m, σ_north={sd_y:.2f} m, R95={r95:.2f} m"
    )
    fig.tight_layout()
    fig.savefig(out_dir / "stationary_position.png", dpi=150)
    plt.close(fig)
    print(f"  saved stationary_position.png")
    print(f"  → σ_east={sd_x:.3f} m, σ_north={sd_y:.3f} m, R95={r95:.3f} m")

    # ── Per-channel time series ──
    df = df.copy()
    df["t_min"] = (df["timestamp_ms"] - df["timestamp_ms"].iloc[0]) / 60000.0

    fig, axes = plt.subplots(4, 1, figsize=(10, 9), sharex=True)
    channels = [
        ("temperature_c", "Temperature (°C)", "#d62728"),
        ("humidity_pct",  "Humidity (%RH)",   "#1f77b4"),
        ("pressure_hpa",  "Pressure (hPa)",   "#2ca02c"),
        ("gas_ohm",       "Gas resistance (Ω)", "#9467bd"),
    ]
    for ax, (col, label, color) in zip(axes, channels):
        ax.plot(df["t_min"], df[col], color=color, lw=0.8)
        ax.set_ylabel(label)
        ax.grid(True, alpha=0.3)
        mean = df[col].mean()
        sd = df[col].std()
        ax.text(0.99, 0.95,
                f"μ={mean:.3f}  σ={sd:.3f}",
                transform=ax.transAxes, ha="right", va="top",
                fontsize=9, family="monospace")
    axes[-1].set_xlabel("Elapsed time (minutes)")
    fig.suptitle("Stationary recording — sensor time series")
    fig.tight_layout()
    fig.savefig(out_dir / "stationary_timeseries.png", dpi=150)
    plt.close(fig)
    print(f"  saved stationary_timeseries.png")

    # ── Stats summary table ──
    print("\n  Stationary noise summary:")
    print(f"  {'channel':<20} {'mean':>12} {'std':>12} {'CV':>8}")
    print(f"  {'-'*20} {'-'*12} {'-'*12} {'-'*8}")
    for col, label, _ in channels:
        mean = df[col].mean()
        sd = df[col].std()
        cv = sd / mean if mean != 0 else float("nan")
        print(f"  {label:<20} {mean:>12.4f} {sd:>12.4f} {cv*100:>7.3f}%")


# ────────────────────────── Pipeline ──────────────────────────

def run_pipeline(csv_path: Path, output_dir: Path | None = None,
                 value_col: str = "gas_ohm", stationary: bool = False,
                 do_idw: bool = False, do_loocv: bool = False,
                 kfold: int | None = None):
    """Top-level orchestration. Calls the stages in order and writes outputs."""
    if output_dir is None:
        output_dir = csv_path.parent / "output"
    output_dir.mkdir(exist_ok=True, parents=True)

    print(f"[load] reading {csv_path}")
    df = load_csv(csv_path)
    print(f"  total rows: {len(df)}")

    print("[filter] applying validity filters")
    df = filter_valid_fixes(df)
    if len(df) < 10:
        print("  !! too few valid points to krige; aborting.")
        return

    print("[project] WGS84 → UTM 56S")
    df = project_to_utm(df)

    # Branch on stationary vs spatial mode.
    if stationary:
        print("\n[stationary] analysing as bench/static recording")
        analyse_stationary(df, output_dir)
        print(f"\nDone. Outputs in {output_dir}/")
        return

    print("[dedup] averaging spatially-coincident samples")
    df_dedup = deduplicate_nearby(df)

    print("\n[plot] sample path")
    plot_sample_path(df, output_dir / "sample_path.png")

    print(f"\n[krige] ordinary kriging on {value_col}")
    z, var, gx, gy, vario_range = run_kriging(df_dedup, value_col=value_col)

    # Compute the mask using the variogram range (Option 1 — most defensible).
    mask_distance = vario_range * MASK_RANGE_MULTIPLIER
    print(f"\n[mask] applying variogram-range mask (d > {mask_distance:.2f} m)")
    z_masked   = mask_far_from_samples(z,   gx, gy, df_dedup, mask_distance)
    var_masked = mask_far_from_samples(var, gx, gy, df_dedup, mask_distance)

    # Shared colour scales — let unmasked data dictate them so the masked
    # panels can be read on the same scale.
    z_vmin = float(np.nanmin(z))
    z_vmax = float(np.nanmax(z))
    v_vmin = float(np.nanmin(var))
    v_vmax = float(np.nanmax(var))

    # ── Four standalone figures ──
    print("\n[plot] kriged surface (unmasked)")
    plot_kriged_surface(df_dedup, z, gx, gy, value_col,
                        output_dir / "heatmap_kriged_unmasked.png",
                        title=f"Kriged surface — {value_col} (unmasked)",
                        vmin=z_vmin, vmax=z_vmax)

    print("\n[plot] kriged surface (masked at variogram range)")
    plot_kriged_surface(df_dedup, z_masked, gx, gy, value_col,
                        output_dir / "heatmap_kriged_masked.png",
                        title=f"Kriged surface — {value_col} "
                              f"(masked, d ≤ {mask_distance:.1f} m)",
                        vmin=z_vmin, vmax=z_vmax)

    print("\n[plot] kriging variance (unmasked)")
    plot_variance_surface(df_dedup, var, gx, gy,
                          output_dir / "heatmap_variance_unmasked.png",
                          title="Kriging variance — unmasked",
                          vmin=v_vmin, vmax=v_vmax)

    print("\n[plot] kriging variance (masked at variogram range)")
    plot_variance_surface(df_dedup, var_masked, gx, gy,
                          output_dir / "heatmap_variance_masked.png",
                          title=f"Kriging variance — masked "
                                f"(d ≤ {mask_distance:.1f} m)",
                          vmin=v_vmin, vmax=v_vmax)

    # ── The 2x2 combined panel (Ch. 4 headline figure) ──
    print("\n[plot] 2x2 panel — masked vs unmasked")
    plot_panel_2x2(df_dedup, z, var, z_masked, var_masked, gx, gy,
                   value_col, vario_range, mask_distance,
                   output_dir / "heatmap_panel_2x2.png")

    # ── IDW baseline surface (Objective O4) ──
    if do_idw:
        print(f"\n[idw] inverse-distance-weighting baseline on {value_col}")
        z_idw, gx_idw, gy_idw = run_idw(df_dedup, value_col=value_col)
        z_idw_masked = mask_far_from_samples(z_idw, gx_idw, gy_idw,
                                             df_dedup, mask_distance)
        plot_kriged_surface(df_dedup, z_idw_masked, gx_idw, gy_idw, value_col,
                            output_dir / "heatmap_idw_masked.png",
                            title=f"IDW baseline — {value_col} "
                                  f"(masked, d ≤ {mask_distance:.1f} m)",
                            vmin=z_vmin, vmax=z_vmax)

    # ── Cross-validation: kriging vs IDW (Objective O5, Layer 1) ──
    if do_loocv:
        print(f"\n[loocv] cross-validation on {value_col}")
        krig_cv = run_loocv(df_dedup, value_col=value_col,
                            method="kriging", k_folds=kfold)
        idw_cv = run_loocv(df_dedup, value_col=value_col,
                          method="idw", k_folds=kfold)
        plot_loocv_comparison(krig_cv, idw_cv, value_col,
                              output_dir / "loocv_kriging_vs_idw.png")

        # Summary line for easy copy into the thesis.
        if idw_cv["rmse"] > 0:
            impr = 100.0 * (idw_cv["rmse"] - krig_cv["rmse"]) / idw_cv["rmse"]
            print("\n  ┌─ CROSS-VALIDATION SUMMARY "
                  "─────────────────────────────")
            print(f"  │ kriging RMSE : {krig_cv['rmse']:.1f}  (R²={krig_cv['r2']:.3f})")
            print(f"  │ IDW     RMSE : {idw_cv['rmse']:.1f}  (R²={idw_cv['r2']:.3f})")
            print(f"  │ kriging improvement over IDW: {impr:+.1f}%")
            print("  └──────────────────────────────────────────────────")

    print(f"\nDone. Outputs in {output_dir}/")
    print("  Headline figure for thesis Ch. 4: heatmap_panel_2x2.png")


# ────────────────────────── CLI ──────────────────────────

def main():
    ap = argparse.ArgumentParser(description="Sensor-node post-processing pipeline.")
    ap.add_argument("csv", type=Path, help="Path to sensorlog.csv")
    ap.add_argument("--output-dir", type=Path, default=None,
                    help="Directory for output figures (default: ./output)")
    ap.add_argument("--value-col", default="gas_ohm",
                    help="Column to krige (default: gas_ohm). "
                         "Alternatives: temperature_c, humidity_pct, pressure_hpa")
    ap.add_argument("--stationary", action="store_true",
                    help=STATIONARY_MODE_HELP)
    ap.add_argument("--idw", action="store_true",
                    help="Also produce an IDW baseline surface for comparison.")
    ap.add_argument("--loocv", action="store_true",
                    help="Run leave-one-out cross-validation comparing "
                         "kriging vs IDW (Objective O5). Slow on large N; "
                         "use --kfold to speed up.")
    ap.add_argument("--kfold", type=int, default=None,
                    help="Use k-fold CV instead of full LOOCV (e.g. --kfold 10). "
                         "Much faster; near-identical validation conclusion.")
    args = ap.parse_args()

    if not args.csv.exists():
        print(f"Error: {args.csv} not found.", file=sys.stderr)
        sys.exit(1)

    run_pipeline(args.csv, args.output_dir, args.value_col, args.stationary,
                 do_idw=args.idw, do_loocv=args.loocv, kfold=args.kfold)


if __name__ == "__main__":
    main()
