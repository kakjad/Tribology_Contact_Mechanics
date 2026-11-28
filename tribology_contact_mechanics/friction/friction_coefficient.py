r"""
Coefficient of friction (COF) of a reciprocating / fretting test, cycle by cycle,
and its steady-state average.

HOW TO USE

    from tribology_contact_mechanics.file_readers.tst import read_tst
    from tribology_contact_mechanics.friction.friction_coefficient import friction_per_cycle, steady_state_friction, save_friction_figure

    test = read_tst(r"C:\path\to\your\WR_RT_TR1.tst")
    cycles = friction_per_cycle(test)                       # one row per cycle
    steady = steady_state_friction(cycles, start_s=1200)    # mean and SD after the running-in period
    print(steady["friction_coefficient"], steady["standard_deviation"])
    save_friction_figure([cycles], "results/COF", labels=["WR, RT"])

WHAT IT CALCULATES
  For every cycle (see tribology_contact_mechanics/fretting_loops/cycles.py) two common definitions:
    friction_coefficient_mean_absolute = average over the cycle's samples of |Q| / P
        (Q = tangential force, P = normal force): the friction force averaged over a
        whole back-and-forth cycle, the usual way reciprocating sliding tests report COF.
        It is also how Bruker's software computes Ff and COF (checked: Bruker's Ff = mean
        |Fx| and COF = mean |Fx|/|Fz| over each 2-s row, to better than 0.2 %), so it
        reproduces the COF values of Tripathy et al., Addit. Manuf. 67 (2023) 103492
        (all 21 steady-state values of its Fig. 8b to 4 decimals).
    friction_coefficient_amplitude = Q* / P, with Q* = (Q_max - Q_min) / 2 the
        tangential force amplitude of the cycle. The usual definition in fretting
        studies (e.g. Fouvry, Kapsa & Vincent, Wear 185 (1995) 35-46); in gross slip Q* is
        the force at which the contact slides.
  Q* is larger than mean |Q| because |Q| is small while the stroke reverses, so the
  amplitude COF is higher (about 1.35x for the IN625 tests at room temperature, 1.5x at 700 °C). Always say which one you report.
  The steady-state COF is the mean over all cycles from start_s to end_s (the paper used
  the 2-s rows from 1200 s to the end); its SD is the cycle-to-cycle scatter. For a
  sample, average the steady-state values of repeated tracks and report their SD.

NOTES
  - With 100 samples per second and 10 Hz fretting a cycle has only 10 samples, so Q_max
    and Q_min can miss the true peaks slightly (little effect on a flat gross-slip plateau),
    and mean |Q| depends on where the records fall in the cycle: on synthetic gross-slip
    loops it ranged from 0.84 to 1.04 of the true value. The UMT drive is locked to the
    recorder (exactly 10.000 Hz), so the records fall at the same points in every cycle and
    this error is the SAME for a whole test (it does not average out). Each record is also
    the mean of 10 raw samples (tribology_contact_mechanics/file_readers/tst.py), which rounds off the force reversals.
    Bruker's COF has exactly the same limits, so agreeing with Bruker does not prove
    accuracy; expect a few per cent.
  - P is the MEASURED normal force of each sample (it varies by a few N around the set load).
"""

import numpy as np
import pandas as pd

from tribology_contact_mechanics.fretting_loops.cycles import cycle_numbers
from tribology_contact_mechanics.shared_figures.figures import save_plot_figure

DEFINITIONS = {"mean_absolute": "friction_coefficient_mean_absolute",
               "amplitude": "friction_coefficient_amplitude"}


def friction_per_cycle(test):
    """One row per complete cycle: time, forces and both friction coefficients."""
    numbers = cycle_numbers(test)
    inside = numbers > 0
    samples = pd.DataFrame({
        "cycle": numbers[inside],
        "time_s": test["time_s"].to_numpy()[inside],
        "normal_force_N": test["normal_force_N"].to_numpy()[inside],
        "tangential_force_N": test["tangential_force_N"].to_numpy()[inside],
    })
    samples["absolute_tangential_force_N"] = samples["tangential_force_N"].abs()
    samples["absolute_ratio"] = samples["absolute_tangential_force_N"] / samples["normal_force_N"]

    by_cycle = samples.groupby("cycle")
    cycles = pd.DataFrame({
        "time_s": by_cycle["time_s"].mean(),
        "normal_force_N": by_cycle["normal_force_N"].mean(),
        "tangential_force_amplitude_N": (by_cycle["tangential_force_N"].max()
                                         - by_cycle["tangential_force_N"].min()) / 2,
        "mean_absolute_tangential_force_N": by_cycle["absolute_tangential_force_N"].mean(),
        "friction_coefficient_mean_absolute": by_cycle["absolute_ratio"].mean(),
        "samples_in_cycle": by_cycle.size(),
    })
    cycles["friction_coefficient_amplitude"] = cycles["tangential_force_amplitude_N"] / cycles["normal_force_N"]
    cycles = cycles.reset_index()
    cycles.attrs["source_file"] = test.attrs.get("source_file", "")
    return cycles


def steady_state_friction(cycles, start_s=1200.0, end_s=None, definition="mean_absolute"):
    """Mean and SD of the COF of all cycles between start_s and end_s (None = to the end).

    definition: "mean_absolute" (as Bruker and the 2023 paper) or "amplitude" (Q*/P).
    """
    column = DEFINITIONS[definition]
    end_s = cycles["time_s"].max() if end_s is None else end_s
    chosen = cycles[(cycles["time_s"] >= start_s) & (cycles["time_s"] <= end_s)]
    if chosen.empty:
        raise ValueError(f"No cycles between {start_s} s and {end_s} s")
    return {
        "friction_coefficient": float(chosen[column].mean()),
        "standard_deviation": float(chosen[column].std()),
        "number_of_cycles": int(len(chosen)),
        "start_s": float(start_s),
        "end_s": float(end_s),
        "definition": definition,
    }


def average_over_time(cycles, column, seconds=2.0):
    """Average a per-cycle column over consecutive time blocks (default 2 s, like Bruker's export)."""
    block = np.floor(cycles["time_s"] / seconds).astype(int)
    averaged = cycles.groupby(block)[["time_s", column]].mean()
    return averaged["time_s"].to_numpy(), averaged[column].to_numpy()


def save_friction_figure(cycle_tables, path, labels=None, definition="mean_absolute", average_seconds=2.0,
                         y_limits=(0, 1), title=None):
    """COF against time for one or more tests (each averaged over `average_seconds` blocks), PNG + TIFF."""
    column = DEFINITIONS[definition]
    curves = [average_over_time(table, column, average_seconds) for table in cycle_tables]
    y_label = "COF" if definition == "mean_absolute" else "COF (Q*/P)"
    return save_plot_figure(curves, path, x_label="Time (s)", y_label=y_label, curve_labels=labels,
                            y_limits=y_limits, title=title)
