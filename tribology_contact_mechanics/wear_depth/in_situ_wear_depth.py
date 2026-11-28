r"""
In-situ wear depth: how far the ball sinks into (or rises from) the sample during
a test, from the vertical position of the ball carriage.

HOW TO USE

    from tribology_contact_mechanics.file_readers.tst import read_tst
    from tribology_contact_mechanics.wear_depth.in_situ_wear_depth import (in_situ_wear_depth, loading_compliance_um_per_N,
                                               save_wear_depth_figure)

    path = r"C:\path\to\your\WR_RT_TR1.tst"
    test = read_tst(path)
    compliance = loading_compliance_um_per_N(path)          # about 0.75 µm/N for the UMT
    depth = in_situ_wear_depth(test, compliance_um_per_N=compliance)   # time_s, wear_depth_um (2-s averages)
    raw = in_situ_wear_depth(test)                          # without the correction, as in the 2023 paper
    print(depth["wear_depth_um"].iloc[-1], raw["wear_depth_um"].iloc[-1], "µm at the end")
    save_wear_depth_figure([depth], "results/wear_depth", labels=["WR, RT"])

WHAT IT CALCULATES
  wear_depth_um = change of the carriage's vertical position since the start of the test,
  both averaged over blocks of `average_seconds` (2 s by default, the same rows as
  Bruker's export). The reader gives a vertical position that increases when the ball
  moves down, so a POSITIVE wear depth means the ball moved down into the sample, the
  convention of Tripathy et al., Addit. Manuf. 67 (2023) 103492 (Fig. 10).
  Load correction: the carriage holds the ball through a spring-like force sensor, so when
  the normal load P rises by dP the carriage moves down by C dP even without any wear
  (C = compliance, µm/N). During a test the load wanders by several newtons around the set
  value (22-31 N in the IN625 tests), which moves the carriage by up to about 6 µm. With
  compliance_um_per_N = C the depth becomes  change of position - C x change of load.
  loading_compliance_um_per_N(path) measures C from the same file: the straight-line slope
  of carriage position against normal force in the loading step just before the test, where
  the load rises from the touch load to the test load and nothing slides yet.

NOTES
  - This is NOT the depth of the wear scar: it also contains wear of the ball, debris and
    oxide build-up under the ball (negative values), and thermal expansion of the ball
    holder at high temperature. Measure the scar with a profilometer (wear_scar package).
  - The measured C also contains the elastic (Hertz) approach of ball and flat during
    loading, about 1.5 µm of the 16 µm moved while loading to 25 N.
  - The position encoder resolution (about 0.5 µm for the UMT) limits the small values.
"""

import numpy as np
import pandas as pd

from tribology_contact_mechanics.file_readers.tst import read_tst
from tribology_contact_mechanics.shared_figures.figures import save_plot_figure

MINIMUM_LOAD_RISE_N = 5.0          # a loading step must raise the load by at least this much


def in_situ_wear_depth(test, average_seconds=2.0, compliance_um_per_N=0.0):
    """Wear depth (µm, positive = ball moved down) against time, averaged over blocks of average_seconds,
    optionally corrected for load changes (compliance_um_per_N, see loading_compliance_um_per_N)."""
    block = np.floor(test["time_s"].to_numpy() / average_seconds).astype(int)
    averaged = test.groupby(block)[["time_s", "vertical_position_um", "normal_force_N"]].mean()
    position_change = averaged["vertical_position_um"] - averaged["vertical_position_um"].iloc[0]
    load_change = averaged["normal_force_N"] - averaged["normal_force_N"].iloc[0]
    depth = pd.DataFrame({
        "time_s": averaged["time_s"].to_numpy(),
        "wear_depth_um": (position_change - compliance_um_per_N * load_change).to_numpy(),
    })
    depth.attrs.update({"source_file": test.attrs.get("source_file", ""),
                        "compliance_um_per_N": compliance_um_per_N})
    return depth


def loading_compliance_um_per_N(path):
    """Carriage compliance C (µm/N): slope of vertical position against normal force in the loading
    step before the test (the step that raises the load the most)."""
    test = read_tst(path)
    best_step, best_rise = None, 0.0
    for step in test.attrs["steps"]:
        if step["step"] >= test.attrs["step"] or step["number_of_records"] < 20:
            continue                               # only steps before the test, with enough records
        loading = read_tst(path, step=step["step"])
        rise = loading["normal_force_N"].iloc[-1] - loading["normal_force_N"].iloc[0]
        if rise > best_rise:
            best_step, best_rise = loading, rise
    if best_step is None or best_rise < MINIMUM_LOAD_RISE_N:
        raise ValueError(f"No loading step (load rising by at least {MINIMUM_LOAD_RISE_N} N) before the test "
                         f"in {path}; pass compliance_um_per_N yourself, or in main.py set CORRECT_WEAR_DEPTH_FOR_LOAD = False")
    in_contact = best_step[best_step["normal_force_N"] > 1.0]      # ignore records before touching
    slope, _ = np.polyfit(in_contact["normal_force_N"], in_contact["vertical_position_um"], 1)
    return float(slope)


def save_wear_depth_figure(depth_tables, path, labels=None, y_limits=None, title=None):
    """In-situ wear depth (µm) against time for one or more tests, with a zero line, PNG + TIFF."""
    curves = [(table["time_s"].to_numpy(), table["wear_depth_um"].to_numpy()) for table in depth_tables]
    return save_plot_figure(curves, path, x_label="Time (s)", y_label="Wear depth (µm)", curve_labels=labels,
                            y_limits=y_limits, zero_line=True, title=title)
