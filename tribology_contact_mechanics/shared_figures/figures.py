"""
Saving journal-ready figures: line plots, grouped bar charts and maps, all in the
paper style of tribology_contact_mechanics/shared_figures/journal_style.py, each saved as PNG and TIFF at 300 dpi.

HOW TO USE

    import numpy as np
    from tribology_contact_mechanics.shared_figures.figures import save_plot_figure, save_bar_figure, save_map_figure

    time_s = np.linspace(0, 7200, 100)
    save_plot_figure([(time_s, 0.5 + 0 * time_s)], "results/COF",
                     x_label="Time (s)", y_label="COF")          # -> results/COF.png and results/COF.tif

    save_bar_figure([[0.57, 0.36, 0.27], [0.56, 0.35, 0.27]], "results/COF_bars", y_label="COF",
                    group_labels=["X30", "WR"], series_labels=["RT", "350 °C", "700 °C"],
                    errors=[[0.02, 0.01, 0.01], [0.01, 0.01, 0.01]])

    heights_um = np.random.default_rng(0).normal(size=(50, 80))
    save_map_figure(heights_um, "results/height_map", x_step=5.0, y_step=5.0,
                    colorbar_label="Height (µm)", signed=True)

WHAT EACH FUNCTION DRAWS
  save_plot_figure          one or more curves, each its own (x, y) pair, 5 x 5 in, with legend
  save_bar_figure           grouped bars (e.g. samples x temperatures) with black edges and error bars,
                            like the COF and wear-volume bar charts of the paper
  save_map_figure           a 2-D array (e.g. surface heights) with axes in µm and a colour bar
  save_scatter_map_figure   one value at scattered (x, y) points (e.g. hardness of each indent)
  Every function returns the list of files it wrote.

  For your own figures: apply_journal_style() (journal_style.py), then
  save_figure_png_and_tif(fig, path) from this file.
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")                       # draw to files only; works without a screen
import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.axes_grid1 import make_axes_locatable

from tribology_contact_mechanics.shared_figures.journal_style import (DPI, LINE_COLORS, NO_DATA_GREY, PANEL_SIZE_IN, SIGNED_COLORMAP,
                                          VALUE_COLORMAP, apply_journal_style)

MARKERS = ["o", "s", "^", "D", "v", "P", "X", "h"]


def save_plot_figure(curves, path, x_label, y_label, curve_labels=None, title=None, x_limits=None,
                     y_limits=None, markers=False, zero_line=False, log_y=False, lines=True):
    """Save one or more curves as a journal-ready plot (PNG + TIFF).

    curves:        a list of (x, y) pairs, one per curve (they may have different x values)
    curve_labels:  legend text for each curve; None = no legend
    markers:       True = draw a marker (black edge) at every point
    lines:         False = markers only, no connecting line (for scattered points)
    zero_line:     True = a thin dash-dot line at y = 0 (as in the paper's wear-depth plots)
    """
    apply_journal_style()
    fig, ax = plt.subplots(figsize=(PANEL_SIZE_IN, PANEL_SIZE_IN))
    curve_labels = curve_labels or [None] * len(curves)
    for number, ((x, y), label) in enumerate(zip(curves, curve_labels)):
        marker = MARKERS[number % len(MARKERS)] if (markers or not lines) else None
        ax.plot(x, y, marker=marker, linestyle="-" if lines else "none", label=label,
                color=LINE_COLORS[number % len(LINE_COLORS)])
    if zero_line:
        ax.axhline(0, color="black", linewidth=1, linestyle="-.")
    _finish_axes(ax, x_label, y_label, title, x_limits, y_limits)
    if log_y:
        ax.set_yscale("log")
    if any(curve_labels):
        ax.legend()
    return save_figure_png_and_tif(fig, path)


def save_bar_figure(values, path, y_label, group_labels, series_labels=None, errors=None,
                    y_limits=None, title=None):
    """Save grouped bars (PNG + TIFF): one group per entry of group_labels, one bar per series.

    values:   values[group][series], e.g. COF[sample][temperature]; a flat list = one bar per group
    errors:   same shape as values (e.g. standard deviations), or None
    """
    apply_journal_style()
    values = np.atleast_2d(np.asarray(values, dtype=float))
    if values.shape[0] == 1 and len(group_labels) > 1:      # a flat list was given: one series
        values = values.T
    errors = None if errors is None else np.asarray(errors, dtype=float).reshape(values.shape)
    n_groups, n_series = values.shape
    bar_width = 0.65 / n_series
    fig, ax = plt.subplots(figsize=(PANEL_SIZE_IN, PANEL_SIZE_IN))
    centres = np.arange(n_groups)
    for series in range(n_series):
        offsets = centres + (series - (n_series - 1) / 2) * bar_width
        label = series_labels[series] if series_labels else None
        ax.bar(offsets, values[:, series], width=bar_width, label=label, edgecolor="black",
               color=LINE_COLORS[(series + 1) % len(LINE_COLORS)] if n_series > 1 else LINE_COLORS[1],
               yerr=None if errors is None else errors[:, series],
               error_kw=dict(lw=2, capsize=2, capthick=2, ecolor="black"))
    ax.set_xticks(centres, group_labels)
    ax.tick_params(axis="x", which="minor", bottom=False, top=False)   # categories: no minor ticks
    ax.tick_params(axis="x", which="major", bottom=False)
    _finish_axes(ax, None, y_label, title, None, y_limits)
    if y_limits is None:
        ax.set_ylim(bottom=0)
    if series_labels:
        ax.legend()
    return save_figure_png_and_tif(fig, path)


def save_map_figure(values, path, x_step, y_step, colorbar_label, units="µm", title=None,
                    colormap=None, value_limits=None, signed=False):
    """Save a 2-D array as a map with axes in physical units and a colour bar (PNG + TIFF).

    x_step, y_step:  distance between neighbouring columns / rows, in `units`
    signed:          True = a blue-white-crimson colour scale centred on 0 (for heights)
    value_limits:    (low, high) of the colour scale; None = 0.5 and 99.5 percentiles
    """
    apply_journal_style()
    values = np.asarray(values, dtype=float)
    n_rows, n_cols = values.shape
    width, height = n_cols * x_step, n_rows * y_step
    finite = values[np.isfinite(values)]
    if value_limits is None:
        low, high = np.percentile(finite, [0.5, 99.5]) if finite.size else (0.0, 1.0)
        if signed:
            largest = max(abs(low), abs(high))
            low, high = -largest, largest
        value_limits = (low, high)
    cmap = plt.get_cmap(colormap or (SIGNED_COLORMAP if signed else VALUE_COLORMAP)).with_extremes(bad=NO_DATA_GREY)
    figure_height = PANEL_SIZE_IN * min(max(height / width, 0.3), 3.0)
    fig, ax = plt.subplots(figsize=(PANEL_SIZE_IN + 0.9, figure_height + 0.3))
    picture = ax.imshow(values, cmap=cmap, vmin=value_limits[0], vmax=value_limits[1], origin="upper",
                        extent=[0, width, height, 0], interpolation="nearest", aspect="auto")
    ax.set_xlabel(f"x ({units})")
    ax.set_ylabel(f"y ({units})")
    if title:
        ax.set_title(title)
    _add_colorbar(fig, ax, picture, colorbar_label)
    return save_figure_png_and_tif(fig, path)


def save_scatter_map_figure(x, y, values, path, colorbar_label, units="µm", title=None,
                            colormap=VALUE_COLORMAP, value_limits=None):
    """Save one value per point at scattered (x, y) positions, e.g. the hardness of each indent (PNG + TIFF)."""
    apply_journal_style()
    fig, ax = plt.subplots(figsize=(PANEL_SIZE_IN + 0.9, PANEL_SIZE_IN))
    low, high = value_limits if value_limits else (np.nanmin(values), np.nanmax(values))
    points = ax.scatter(x, y, c=values, cmap=colormap, vmin=low, vmax=high, s=80, edgecolors="black")
    ax.set_xlabel(f"x ({units})")
    ax.set_ylabel(f"y ({units})")
    ax.set_aspect("equal", adjustable="datalim")
    if title:
        ax.set_title(title)
    _add_colorbar(fig, ax, points, colorbar_label)
    return save_figure_png_and_tif(fig, path)


def save_figure_png_and_tif(fig, path):
    """Save `fig` as <path>.png and <path>.tif (LZW) at 300 dpi, then close it; returns both paths."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    stem = path.with_suffix("") if path.suffix.lower() in (".png", ".tif", ".tiff") else path
    written = []
    for suffix, extra in ((".png", {}), (".tif", {"pil_kwargs": {"compression": "tiff_lzw"}})):
        target = stem.parent / (stem.name + suffix)
        fig.savefig(target, dpi=DPI, bbox_inches="tight", pad_inches=0.03, **extra)
        written.append(target)
    plt.close(fig)
    return written


# ------------------------------------------------------------------------------
# internal helpers
# ------------------------------------------------------------------------------
def _finish_axes(ax, x_label, y_label, title, x_limits, y_limits):
    if x_label:
        ax.set_xlabel(x_label)
    if y_label:
        ax.set_ylabel(y_label)
    if x_limits:
        ax.set_xlim(*x_limits)
    if y_limits:
        ax.set_ylim(*y_limits)
    if title:
        ax.set_title(title)


def _add_colorbar(fig, ax, mappable, label):
    divider = make_axes_locatable(ax)
    colorbar_axes = divider.append_axes("right", size="5%", pad=0.12)
    colorbar = fig.colorbar(mappable, cax=colorbar_axes)
    colorbar.set_label(label)
    colorbar.ax.tick_params(direction="in", which="both")
