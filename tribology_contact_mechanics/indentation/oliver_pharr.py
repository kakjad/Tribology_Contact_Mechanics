r"""
Oliver-Pharr analysis of an indentation curve: hardness H, reduced modulus Er,
indentation modulus E, contact depth hc and contact stiffness S from every unloading
of one load-depth curve (one unloading, or many in a partial-unload test).

HOW TO USE

    from tribology_contact_mechanics.file_readers.hld import read_hld
    from tribology_contact_mechanics.file_readers.ara import read_ara
    from tribology_contact_mechanics.indentation.oliver_pharr import oliver_pharr_analysis, save_load_depth_figure

    curve = read_hld(r"C:\path\to\your\indent.hld")
    tip = read_ara(r"C:\path\to\your\tip.ara")
    results = oliver_pharr_analysis(curve, tip, sample_poisson_ratio=0.30, beta=1.0)   # beta = 1 as Hysitron's software
    print(results[["max_load_mN", "contact_depth_nm", "hardness_GPa", "reduced_modulus_GPa"]])
    save_load_depth_figure(curve, results, r"C:\path\to\results\indent_curve")

    # many indents -> one INDENT RESULTS table (for tribology_contact_mechanics/hardness/hardness_statistics.py)
    import pandas as pd
    from pathlib import Path
    files = sorted(Path(r"C:\path\to\your\folder").glob("*.hld"))
    all_results = pd.concat([oliver_pharr_analysis(read_hld(f), tip, 0.30) for f in files],
                            ignore_index=True)

WHAT IT CALCULATES (Oliver & Pharr, J. Mater. Res. 7 (1992) 1564; J. Mater. Res. 19 (2004) 3)
  For each unloading:
  1. Pmax, hmax: load and depth at the first point of the unloading.
  2. The power law P = alpha (h - hf)^m is fitted (least squares) to the unloading points
     whose load is between 20 % and 95 % of Pmax (fit_range=(0.20, 0.95)). Only the upper
     part matters, because S is the slope at the very top. The top 5 % is left out because
     the first points after the hold can still carry creep and the turn-around of the
     actuator; the lowest 20 % because the end of unloading often does not follow the
     power law. (A partial unload that stops at 50 % of Pmax is fitted from 50 % to 95 %.)
  3. Contact stiffness S = dP/dh at hmax = m alpha (hmax - hf)^(m - 1).
  4. Contact depth hc = hmax - epsilon Pmax / S, epsilon = 0.75 (O&P 1992: the value of a
     paraboloid of revolution, the shape that best describes Berkovich unloading curves).
  5. Contact area A = A(hc) from the tip area function (tribology_contact_mechanics.file_readers.ara).
  6. Reduced modulus Er = sqrt(pi) / (2 beta) x S / sqrt(A), beta = 1.034: the correction
     for a punch with a triangular cross-section such as the Berkovich tip (King,
     Int. J. Solids Struct. 23 (1987) 1657; discussed in O&P 2004).
  7. Hardness H = Pmax / A.
  8. Indentation modulus E from 1/Er = (1 - nu²)/E + (1 - nu_i²)/E_i, with the diamond tip
     E_i = 1141 GPa, nu_i = 0.07 (O&P 1992) and your sample's Poisson's ratio nu.

  Which unloadings: every segment of the load function (curve.attrs["segments"], from
  read_hld) whose set-point goes down from a positive value. A curve without a load
  function is treated as one unloading, from its highest load to its end.

  The result has one row per unloading, in the INDENT RESULTS format (core columns
  max_load_mN, max_depth_nm, contact_depth_nm, contact_stiffness_mN_per_nm, hardness_GPa,
  reduced_modulus_GPa, indentation_modulus_GPa, x_um, y_um) plus source_file,
  unloading_number, unloading_start_time_s, contact_area_nm2 and the fit:
  unloading_fit_alpha (mN/nm^m), unloading_fit_final_depth_nm (hf), unloading_fit_exponent
  (m), unloading_fit_points and unloading_fit_rms_mN.

NOTES
  - The area function and beta belong together: an area function calibrated on fused
    quartz with beta = 1 (Hysitron TriboScan's choice) and used here with beta = 1.034
    gives Er 3.3 % lower than TriboScan. Use the beta your area function was made with.
  - Depth and load must already be zeroed at the contact point and corrected for frame
    compliance and thermal drift (read_hld: they are; see its docstring).
  - For partial unloads the fit uses few points over a short range: alpha, hf and m then
    trade off against each other and are not meaningful one by one, but S (the slope at
    the top) is still well defined.
  - m of a clean elastic unloading lies between 1 (flat punch) and 2 (cone); O&P 1992
    found 1.2 to 1.6. Look at rows with m far outside this range. A row is left empty
    (NaN, with a warning) when the depth does not decrease during unloading (e.g. an
    over-corrected frame compliance) or when the fit runs into its limits.
  - A curve without a load function: the unloading starts at the highest load. After a
    hold this may be early in the hold, not at its end (read_hld curves are not affected).
  - Vendor software differs in details: Hysitron TriboScan takes S at the depth where the
    fitted power law reaches Pmax (not at the measured hmax) and uses beta = 1; Anton Paar
    takes epsilon from the fitted m (Pharr & Bolshakov, J. Mater. Res. 17 (2002) 2660)
    and beta = 1.034. Here S is taken at the measured hmax and epsilon = 0.75 (O&P 1992).
  - The area function is only valid inside its calibrated depth range; rows with hc
    outside it are not flagged automatically.
"""

import warnings

import matplotlib
matplotlib.use("Agg")                       # draw to files only; works without a screen
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

from tribology_contact_mechanics.shared_figures.figures import save_figure_png_and_tif
from tribology_contact_mechanics.shared_figures.journal_style import LINE_COLORS, PANEL_SIZE_IN, apply_journal_style

MN_PER_NM2_TO_GPA = 1e6         # 1 mN/nm² = 1e-3 N / 1e-18 m² = 1e15 Pa = 1e6 GPa
MINIMUM_FIT_POINTS = 5
EXPONENT_LIMITS = (0.1, 10.0)   # a fitted m at these limits means the fit failed (physical: 1 to 2)


def oliver_pharr_analysis(curve, area_function, sample_poisson_ratio, fit_range=(0.20, 0.95),
                          epsilon=0.75, beta=1.034, tip_modulus_GPa=1141.0, tip_poisson_ratio=0.07):
    """H, Er, E, hc and S for every unloading of one curve: a DataFrame, one row per unloading.

    curve:          INDENTATION CURVE (time_s, depth_nm, load_mN), e.g. from read_hld
    area_function:  a TipAreaFunction (read_ara), or any function hc (nm) -> A (nm²)
    fit_range:      (lowest, highest) load of the fitted points, as fractions of Pmax
    """
    area_nm2 = area_function.area_nm2 if hasattr(area_function, "area_nm2") else area_function
    rows = []
    for number, part in enumerate(unloading_curves(curve), start=1):
        row = _analyse_one_unloading(part, area_nm2, fit_range, epsilon, beta,
                                     sample_poisson_ratio, tip_modulus_GPa, tip_poisson_ratio)
        row = {"source_file": curve.attrs.get("source_file", ""), "unloading_number": number,
               "unloading_start_time_s": float(part["time_s"].iloc[0]), **row,
               "x_um": curve.attrs.get("x_um", np.nan), "y_um": curve.attrs.get("y_um", np.nan)}
        rows.append(row)
    results = pd.DataFrame(rows)
    results.attrs = {"format": "INDENT RESULTS",
                     "method": "Oliver & Pharr (1992, 2004)",
                     "settings": {"fit_range": list(fit_range), "epsilon": epsilon, "beta": beta,
                                  "sample_poisson_ratio": sample_poisson_ratio,
                                  "tip_modulus_GPa": tip_modulus_GPa, "tip_poisson_ratio": tip_poisson_ratio}}
    return results


def unloading_curves(curve):
    """The unloading parts of an indentation curve, one DataFrame each, in time order."""
    segments = curve.attrs.get("segments") or []
    unloadings = [segment for segment in segments
                  if segment["begin_setpoint"] > segment["end_setpoint"] and segment["begin_setpoint"] > 0]
    if not unloadings:
        # no load function: one unloading, from the highest load to the end of the curve
        highest = int(np.argmax(curve["load_mN"].to_numpy()))
        return [curve.iloc[highest:]]
    parts = []
    for segment in unloadings:
        inside = (curve["time_s"] >= segment["begin_time_s"]) & (curve["time_s"] <= segment["end_time_s"])
        if inside.any():
            parts.append(curve[inside])
    return parts


def save_load_depth_figure(curve, results, path, title=None):
    """Save Depth (nm) vs Load (mN) with the fitted unloading curves dashed (PNG + TIFF).

    results: the output of oliver_pharr_analysis for this curve (rows of other files are ignored)
    Returns the list of files written.
    """
    apply_journal_style()
    fig, ax = plt.subplots(figsize=(PANEL_SIZE_IN, PANEL_SIZE_IN))
    ax.plot(curve["depth_nm"], curve["load_mN"], color=LINE_COLORS[0], linewidth=1.5, label="Measured")

    if "source_file" in results and curve.attrs.get("source_file"):
        results = results[results["source_file"] == curve.attrs["source_file"]]
    lowest_fraction, highest_fraction = results.attrs.get("settings", {}).get("fit_range", (0.20, 0.95))
    parts = unloading_curves(curve)
    first_fit = True
    for row in results.itertuples():
        if not np.isfinite(row.unloading_fit_alpha):
            continue
        part = parts[row.unloading_number - 1]          # unloading_number counts from 1
        # draw the fit over the loads it was fitted to
        lowest_load = max(lowest_fraction * row.max_load_mN, part["load_mN"].min())
        loads = np.linspace(lowest_load, highest_fraction * row.max_load_mN, 100)
        depths = row.unloading_fit_final_depth_nm + (loads / row.unloading_fit_alpha) ** (1 / row.unloading_fit_exponent)
        ax.plot(depths, loads, color=LINE_COLORS[2], linestyle="--", linewidth=2.0,
                label="Power-law fit" if first_fit else None)
        first_fit = False

    ax.set_xlabel("Depth (nm)")
    ax.set_ylabel("Load (mN)")
    if title:
        ax.set_title(title)
    ax.legend(loc="upper left")
    return save_figure_png_and_tif(fig, path)


# ------------------------------------------------------------------------------
# internal helpers
# ------------------------------------------------------------------------------
def _power_law(depth_nm, alpha, final_depth_nm, exponent):
    """P = alpha (h - hf)^m; (h - hf) is kept above 0 so the fit cannot produce NaN."""
    return alpha * np.clip(depth_nm - final_depth_nm, 1e-12, None) ** exponent


def _analyse_one_unloading(part, area_nm2, fit_range, epsilon, beta, sample_poisson_ratio,
                           tip_modulus_GPa, tip_poisson_ratio):
    depth = part["depth_nm"].to_numpy(dtype=float)
    load = part["load_mN"].to_numpy(dtype=float)
    max_load, max_depth = load[0], depth[0]           # where the unloading starts
    in_range = (load >= fit_range[0] * max_load) & (load <= fit_range[1] * max_load)
    where = f"unloading starting at {part['time_s'].iloc[0]:.3f} s"

    row = {"max_load_mN": max_load, "max_depth_nm": max_depth, "contact_depth_nm": np.nan,
           "contact_stiffness_mN_per_nm": np.nan, "hardness_GPa": np.nan, "reduced_modulus_GPa": np.nan,
           "indentation_modulus_GPa": np.nan, "contact_area_nm2": np.nan, "unloading_fit_alpha": np.nan,
           "unloading_fit_final_depth_nm": np.nan, "unloading_fit_exponent": np.nan,
           "unloading_fit_points": int(in_range.sum()), "unloading_fit_rms_mN": np.nan}
    if max_load <= 0 or in_range.sum() < MINIMUM_FIT_POINTS:
        warnings.warn(f"{where}: only {in_range.sum()} points in the fit range (or no positive load); "
                      "no result.", stacklevel=3)
        return row
    if np.polyfit(depth[in_range], load[in_range], 1)[0] <= 0:
        warnings.warn(f"{where}: the depth does not go down while the load goes down (over-corrected "
                      "frame compliance or drift?); no result.", stacklevel=3)
        return row

    alpha, final_depth, exponent = _fit_power_law(depth[in_range], load[in_range])
    residuals = load[in_range] - _power_law(depth[in_range], alpha, final_depth, exponent)
    row.update({"unloading_fit_alpha": alpha, "unloading_fit_final_depth_nm": final_depth,
                "unloading_fit_exponent": exponent,
                "unloading_fit_rms_mN": float(np.sqrt(np.mean(residuals ** 2)))})
    if not EXPONENT_LIMITS[0] * 1.001 < exponent < EXPONENT_LIMITS[1] * 0.999:
        warnings.warn(f"{where}: the power-law fit ran into its limit (m = {exponent:.3g}); the unloading "
                      "does not follow a power law. No result.", stacklevel=3)
        return row

    if not final_depth < max_depth:
        warnings.warn(f"{where}: the fitted final depth hf = {final_depth:.1f} nm is not below hmax = "
                      f"{max_depth:.1f} nm; the unloading does not follow a power law. No result.", stacklevel=3)
        return row

    stiffness = exponent * alpha * (max_depth - final_depth) ** (exponent - 1)     # dP/dh at hmax, mN/nm
    contact_depth = max_depth - epsilon * max_load / stiffness
    area = area_nm2(contact_depth)
    if not area > 0:                                   # also catches NaN (hc < 0)
        warnings.warn(f"{where}: contact area {area} nm² at hc = {contact_depth:.1f} nm, outside the area "
                      "function.", stacklevel=3)
        area = np.nan
    hardness = max_load / area * MN_PER_NM2_TO_GPA
    reduced_modulus = np.sqrt(np.pi) / (2 * beta) * stiffness / np.sqrt(area) * MN_PER_NM2_TO_GPA
    # 1/Er = (1 - nu²)/E + (1 - nu_i²)/E_i, solved for E
    tip_term = (1 - tip_poisson_ratio ** 2) / tip_modulus_GPa
    modulus = (1 - sample_poisson_ratio ** 2) / (1 / reduced_modulus - tip_term)

    row.update({"contact_depth_nm": contact_depth, "contact_stiffness_mN_per_nm": stiffness,
                "hardness_GPa": hardness, "reduced_modulus_GPa": reduced_modulus,
                "indentation_modulus_GPa": modulus, "contact_area_nm2": area})
    return row


def _fit_power_law(depth_nm, load_mN):
    """Least-squares fit of P = alpha (h - hf)^m; returns (alpha, hf, m)."""
    # starting values: m = 1.5 (paraboloid); for a power law hmax - hf = m Pmax / S, and the
    # slope of a straight line through the points is a first guess for S
    top = int(np.argmax(load_mN))
    slope = np.polyfit(depth_nm, load_mN, 1)[0]
    exponent = 1.5
    final_depth = min(depth_nm[top] - exponent * load_mN[top] / slope, depth_nm.min() - 1.0)
    alpha = load_mN[top] / (depth_nm[top] - final_depth) ** exponent
    # hf must stay below every fitted depth, so that h - hf > 0; m is kept inside EXPONENT_LIMITS
    lower = [0.0, -np.inf, EXPONENT_LIMITS[0]]
    upper = [np.inf, depth_nm.min() - 1e-6, EXPONENT_LIMITS[1]]
    (alpha, final_depth, exponent), _ = curve_fit(_power_law, depth_nm, load_mN,
                                                  p0=[alpha, final_depth, exponent],
                                                  bounds=(lower, upper), maxfev=20000)
    return float(alpha), float(final_depth), float(exponent)
