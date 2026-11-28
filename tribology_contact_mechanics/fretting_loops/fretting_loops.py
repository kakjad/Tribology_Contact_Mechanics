r"""
Fretting loops (tangential force against displacement, one loop per cycle), the
energy dissipated in each cycle, and the sliding regime (partial or gross slip).

HOW TO USE

    from tribology_contact_mechanics.file_readers.tst import read_tst
    from tribology_contact_mechanics.fretting_loops.fretting_loops import (loop_for_cycle, dissipated_energy_per_cycle, slip_regime,
                                               save_fretting_loop_figure, save_dissipated_energy_figure)

    test = read_tst(r"C:\path\to\your\WR_RT_TR1.tst")
    loop = loop_for_cycle(test, cycle=1000)             # stroke_position_um, tangential_force_N of cycle 1000
    energy = dissipated_energy_per_cycle(test)          # one row per cycle
    print(energy["cumulative_dissipated_energy_J"].iloc[-1], "J in total")
    print(slip_regime(energy))                          # fraction of cycles in gross slip
    save_fretting_loop_figure(test, [10, 1000, 70000], "results/fretting_loops")
    save_dissipated_energy_figure([energy], "results/dissipated_energy", labels=["WR, RT"])

WHAT IT CALCULATES
  Fretting loop: the tangential force Q plotted against the stage displacement x
  over one cycle (see tribology_contact_mechanics/fretting_loops/cycles.py for how cycles are found).
  Dissipated energy of a cycle, Ed: the area inside its loop, i.e. the integral of
  Q dx around the cycle. N x µm = µJ, reported in J. Cumulative = running sum over cycles.
    dissipated_energy_J      from sine fits of x and Q within the cycle (cycles.sine_fit_per_cycle):
                             x = x0 + a cos(wt) + b sin(wt),  Q = Q0 + c cos(wt) + d sin(wt).
                             Because the stroke is a sine, only the part of Q that swings in
                             step with the sliding SPEED does work over a full cycle, and the
                             loop integral is exactly Ed = pi (c b - d a) (the other harmonics
                             of Q integrate to zero against a pure sine motion).
    sampled_loop_area_J      the area of the polygon through the cycle's records (trapezoid
                             rule, closed by the first record of the next cycle). With 10 records
                             per cycle the polygon cuts the loop's corners (0.90-0.98 of the true
                             area on synthetic gross-slip loops; also shrunk by the recorder's
                             averaging). Kept as a check: dissipated_energy_J is about 10 % larger
                             for the IN625 tests.
  Both sine fits are corrected for the recorder's averaging (cycles.py), so Ed is not
  shrunk by it. On synthetic loops sampled at 10 points per cycle the sine-fit Ed was
  within -4 % to +4 % of the true area, depending on where the records fall and on how
  sharp the loop corners are; the UMT records fall at the same points in every cycle of a
  test, so this error does not average out within one test.
  For each cycle also:
    displacement_amplitude_um   delta*, amplitude of the sine fit of the stroke
    tangential_force_amplitude_N  Q* = (Q_max - Q_min) / 2 of the samples (the force is flat
                                while sliding, so the samples catch it)
    energy_ratio                A = Ed / (4 delta* Q*), the area of the loop divided by the
                                area of the rectangle around it. Fouvry, Kapsa & Vincent,
                                Wear 185 (1995) 35-46: for a sphere on a flat the contact is
                                in GROSS SLIP when A > 0.2 and in PARTIAL SLIP below. Measured
                                A depends on the rig's compliance, because the displacement is
                                measured at the stage, not at the contact: treat 0.2 as a
                                guide, and look at the loops.
    energy_friction_coefficient mu_e = Ed / (4 delta* P): a friction coefficient averaged over
                                the whole loop instead of one force value (the "energy
                                coefficient of friction" of Fouvry and co-workers, e.g. Fouvry,
                                Liskiewicz, Kapsa, Hannel & Sauger, Wear 255 (2003) 287-298).
  A strongly slanted loop (energy ratio well below 1) means part of the stage motion is
  taken up elastically (set-up compliance, contact accommodation) instead of by sliding,
  so mu_e is smaller than the COF from force values (about 0.23 vs 0.57 for IN625 at RT).

NOTES
  - The stage displacement is measured at the reciprocating drive, not at the contact:
    it also includes elastic bending of the set-up, which makes loops look slanted at
    the stroke ends.
  - The sine-fit energy assumes a sinusoidal stroke (true for the UMT drive; check the
    fit with loop figures if you use another rig).
  - A loop with almost no area (energy ratio near 0, e.g. the IN625 X30 tests at 700 °C)
    means the ball did not slide: the force only follows the elastic deflection.
  - Ed is reported as a positive number (the sign of the integral only says which way
    round the loop is traversed, which depends on the force sensor's sign convention).
"""

import numpy as np
import pandas as pd

from tribology_contact_mechanics.fretting_loops.cycles import cycle_numbers, sine_fit_per_cycle
from tribology_contact_mechanics.shared_figures.figures import save_plot_figure

MICROJOULE_TO_J = 1e-6          # N x µm = 1e-6 J
GROSS_SLIP_ENERGY_RATIO = 0.2   # Fouvry et al. 1995, sphere on flat


def loop_for_cycle(test, cycle):
    """Samples of one cycle (closed by the first sample of the next): stroke_position_um, tangential_force_N, time_s."""
    numbers = cycle_numbers(test)
    indices = np.flatnonzero(numbers == cycle)
    if len(indices) == 0:
        raise ValueError(f"No complete cycle number {cycle} (this test has {numbers.max()} cycles)")
    indices = np.append(indices, indices[-1] + 1)      # close the loop
    return test.iloc[indices][["time_s", "stroke_position_um", "tangential_force_N"]].reset_index(drop=True)


def dissipated_energy_per_cycle(test):
    """One row per cycle: dissipated energy (J), cumulative energy, amplitudes, energy ratio, energy COF."""
    if test["stroke_position_um"].isna().all():
        raise ValueError("This test has no stroke channel (LVDT): fretting loops and energies need it")
    numbers = cycle_numbers(test)
    x = test["stroke_position_um"].to_numpy()
    q = test["tangential_force_N"].to_numpy()
    p = test["normal_force_N"].to_numpy()
    n_cycles = numbers.max()

    # 1) energy from the sine fits: Ed = pi (c b - d a)  (see WHAT IT CALCULATES)
    stroke_fit = sine_fit_per_cycle(test, "stroke_position_um", numbers)
    force_fit = sine_fit_per_cycle(test, "tangential_force_N", numbers)
    energy_uJ = np.pi * (force_fit["cosine_part"] * stroke_fit["sine_part"]
                         - force_fit["sine_part"] * stroke_fit["cosine_part"]).to_numpy()

    # 2) the sampled polygon: energy of every step from sample i to i+1 (trapezoid), credited to sample i's cycle
    step_energy = 0.5 * (q[:-1] + q[1:]) * (x[1:] - x[:-1])
    polygon_uJ = np.bincount(numbers[:-1], weights=step_energy, minlength=n_cycles + 1)[1:]

    if np.nanmedian(energy_uJ) < 0:            # loops traversed the other way round: report positive energies
        energy_uJ, polygon_uJ = -energy_uJ, -polygon_uJ

    samples = pd.DataFrame({"cycle": numbers, "time_s": test["time_s"].to_numpy(), "q": q, "p": p})
    by_cycle = samples[samples["cycle"] > 0].groupby("cycle")
    table = pd.DataFrame({
        "time_s": by_cycle["time_s"].mean(),
        "tangential_force_amplitude_N": (by_cycle["q"].max() - by_cycle["q"].min()) / 2,
        "normal_force_N": by_cycle["p"].mean(),
    }).reset_index()
    table["displacement_amplitude_um"] = stroke_fit["amplitude"].to_numpy()
    table["dissipated_energy_J"] = energy_uJ * MICROJOULE_TO_J
    table["cumulative_dissipated_energy_J"] = table["dissipated_energy_J"].cumsum()
    table["sampled_loop_area_J"] = polygon_uJ * MICROJOULE_TO_J
    rectangle_uJ = 4 * table["displacement_amplitude_um"] * table["tangential_force_amplitude_N"]
    table["energy_ratio"] = energy_uJ / rectangle_uJ
    table["energy_friction_coefficient"] = energy_uJ / (4 * table["displacement_amplitude_um"]
                                                         * table["normal_force_N"])
    table.attrs["source_file"] = test.attrs.get("source_file", "")
    return table


def slip_regime(energy_table, gross_slip_ratio=GROSS_SLIP_ENERGY_RATIO):
    """Sliding regime from the energy ratio A of every cycle (A > 0.2 = gross slip, Fouvry et al. 1995).

    Returns the fraction of cycles in gross slip, the median A, and the regime of the majority of cycles.
    """
    ratio = energy_table["energy_ratio"].dropna()
    if ratio.empty:
        return {"gross_slip_fraction": np.nan, "median_energy_ratio": np.nan, "regime": "unknown",
                "threshold_energy_ratio": gross_slip_ratio}
    gross_fraction = float((ratio > gross_slip_ratio).mean())
    return {
        "gross_slip_fraction": gross_fraction,
        "median_energy_ratio": float(ratio.median()),
        "regime": "gross slip" if gross_fraction >= 0.5 else "partial slip",
        "threshold_energy_ratio": gross_slip_ratio,
    }


def save_fretting_loop_figure(test, cycles, path, title=None):
    """Fretting loops (Displacement (µm) vs Tangential force (N)) of the chosen cycles, PNG + TIFF."""
    curves, labels = [], []
    for cycle in cycles:
        loop = loop_for_cycle(test, cycle)
        centre = np.median(test["stroke_position_um"])
        curves.append((loop["stroke_position_um"].to_numpy() - centre, loop["tangential_force_N"].to_numpy()))
        labels.append(f"Cycle {cycle}")
    return save_plot_figure(curves, path, x_label="Displacement (µm)", y_label="Tangential force (N)",
                            curve_labels=labels, markers=True, title=title)


def save_dissipated_energy_figure(energy_tables, path, labels=None, cumulative=True, title=None):
    """Cumulative (or per-cycle) dissipated energy against cycles for one or more tests, PNG + TIFF."""
    column = "cumulative_dissipated_energy_J" if cumulative else "dissipated_energy_J"
    y_label = "Cumulative dissipated energy (J)" if cumulative else "Dissipated energy per cycle (J)"
    curves = [(table["cycle"].to_numpy(), table[column].to_numpy()) for table in energy_tables]
    return save_plot_figure(curves, path, x_label="Cycles", y_label=y_label, curve_labels=labels, title=title)
