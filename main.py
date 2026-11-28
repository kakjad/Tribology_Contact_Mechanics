"""
Tribology_Contact_Mechanics: example pipeline. Analyses ONE sample tested under one
condition (e.g. wrought IN625 at room temperature): its repeated fretting tracks,
the scans of their wear scars, and the sample's indentation / hardness data. Saves
every chosen figure and table.

HOW TO USE
  1. In SETTINGS, set SAMPLE_NAME and the files you have. Leave a list empty ([]) or
     a file as None for data you don't have, and switch that analysis off.
  2. Check the test and material settings below the files.
  3. In WHICH ANALYSES TO RUN, set each switch to True or False.
  4. Run this file (in PyCharm: right-click in the editor -> Run 'main').
  Results go to results/<SAMPLE_NAME>/ : figures (PNG + TIFF, 300 dpi), CSV tables,
  and summary.txt (key numbers plus every setting used, so the run can be repeated).

You normally only edit the two sections at the top. To use one analysis in your own
script instead, see the HOW TO USE block at the top of its module
(e.g. tribology_contact_mechanics/friction/friction_coefficient.py).
"""

from pathlib import Path

# ==============================================================================
# SETTINGS
# ==============================================================================
SAMPLE_NAME = "WR_RT"                              # names the results folder
OUTPUT_DIR = Path("results")

# --- data files (leave empty / None if you don't have them) ---
TEST_FILES = [                                     # repeated tracks of this sample (.tst, Bruker UMT)
    Path(r"C:\path\to\your\WR_RT_TR1.tst"),
]
WEAR_SCAN_FILES = []          # 3-D scans of the same tracks' wear scars (.OPDx), SAME ORDER as TEST_FILES
PROFILE_FILES = []            # wear-scar cross-sections: exported from Vision64 (.csv) or .OPDx line scans
INDENTATION_FILES = []        # Hysitron load-displacement curves (.hld)
AREA_FUNCTION_FILE = None     # Hysitron tip area function (.ara) for those curves
HARDNESS_FILE = None          # Anton Paar results export (.TXT)
RESIDUAL_STRESS_FILE = None   # residual-stress depth profile (.csv from the XRD toolkit)
ROUGHNESS_FILES = []          # surfaces for roughness: .OPDx 3-D maps, .OPDx line scans or exported .csv profiles

# --- the test ---
STEADY_STATE_START_S = 1200.0      # running-in is over after this time (the 2023 paper used 1200 s)
FRICTION_DEFINITION = "mean_absolute"   # "mean_absolute" (mean |Q|/P, as Bruker and the paper) or "amplitude" (Q*/P)
LOOP_CYCLES = [100, 1000, 36000, 71000]  # cycles whose fretting loops are drawn
CORRECT_WEAR_DEPTH_FOR_LOAD = False  # True = subtract the carriage movement caused by load changes (~0.75 um/N);
                                     # False = raw position change, as in the 2023 paper

# --- wear scars ---
PROFILE_END_FRACTION = 0.10        # each unworn end used to level a profile (use ~0.05 when the scar fills the profile)
WEAR_SCAN_BORDER_UM = None         # unworn border frame used to level a 3-D scan, µm (None = 10 % of the map)
WEAR_SCAR_RIM_UM = 100.0           # band around the scar where piled-up material is counted, µm
WEAR_VOLUME_FOR_WEAR_RATE = "worn" # "worn" (removed below the unworn surface) or "net" (worn minus piled-up, which
                                   # depends on WEAR_SCAR_RIM_UM and can even turn negative) volume in the wear rates

# --- surface roughness ---
ROUGHNESS_CUTOFF_UM = "ISO 4288"   # Gaussian filter cutoff (lambda c), µm: a number (e.g. 800.0), "ISO 4288" (chosen
                                   # from each surface's own Ra), or None (form removed only, no filter)

# --- the contact (for Hertz). Typical datasheet values: replace them with your materials' values ---
CONTACT_NORMAL_FORCE_N = 25.0      # used only when no TEST_FILES are given (otherwise the test's set force)
BALL_DIAMETER_MM = 9.525           # 3/8 inch Si3N4 ball
BALL_MODULUS_GPA = 310.0           # Si3N4
BALL_POISSON_RATIO = 0.27
SAMPLE_MODULUS_GPA = 207.5         # Inconel 625
SAMPLE_POISSON_RATIO = 0.278       # also used to turn reduced modulus into sample modulus (indentation)

# --- indentation and hardness ---
INDENTATION_BETA = 1.0             # Oliver-Pharr geometry factor: 1 as Hysitron's software (its area functions are
                                   # calibrated with it); 1.034 is the literature value for a Berkovich tip
HARDNESS_GROUP_COLUMN = "Group"    # column that names each sample in the hardness export (None = all indents together)
HARDNESS_PROFILE_DIRECTION_DEG = 0.0   # direction of the hardness profile in the x-y plane (0 = along +x, 90 = along +y)
HARDNESS_PROFILE_BIN_UM = 50.0     # indents within this distance are averaged in the profile (None = every indent)
INDENT_MAX_DEPTH_FACTOR = None     # e.g. 1.5: indents deeper than this x the median are invalid (None = no check)
INDENT_MIN_MODULUS_GPA = None      # e.g. 150 for IN625: indents with a lower modulus are invalid (None = no check)
INDENT_EDGE_X_UM = None            # x of a straight sample edge: flags indents closer than 3 indent sizes (None = skip)
INDENT_EDGE_SIDE = None            # "min x", "max x", "min y" or "max y": edge-effect test from that side (None = skip)

# ==============================================================================
# WHICH ANALYSES TO RUN (True = run, False = skip)
# ==============================================================================
MAKE_HERTZ_CONTACT = True          # contact radius and pressures at the start (uses the set normal force)
MAKE_FRICTION = True               # COF against time, steady-state COF per track and mean +- SD
MAKE_FRETTING_LOOPS = True         # loops, dissipated energy, sliding regime
MAKE_WEAR_DEPTH = True             # in-situ wear depth against time
MAKE_WEAR_PROFILES = False         # needs PROFILE_FILES
MAKE_WEAR_VOLUME = False           # needs WEAR_SCAN_FILES
MAKE_WEAR_RATE = False             # needs TEST_FILES and WEAR_SCAN_FILES (paired by order)
MAKE_INDENTATION = False           # Oliver-Pharr H and E from curves; needs INDENTATION_FILES and AREA_FUNCTION_FILE
MAKE_HARDNESS = False              # statistics, map and profile of a results export; needs HARDNESS_FILE
MAKE_CONTACT_WITH_RESIDUAL_STRESS = False   # Hertz stresses + measured residual stress; needs RESIDUAL_STRESS_FILE
MAKE_SURFACE_ROUGHNESS = False     # Ra, Rq, Rz ... (profiles) or Sa, Sq, Sz ... (3-D maps); needs ROUGHNESS_FILES

# ==============================================================================
# The pipeline (no need to edit below this line)
# ==============================================================================
import numpy as np
import pandas as pd

from tribology_contact_mechanics.file_readers.tst import read_tst
from tribology_contact_mechanics.friction.friction_coefficient import friction_per_cycle, steady_state_friction, save_friction_figure
from tribology_contact_mechanics.fretting_loops.fretting_loops import (dissipated_energy_per_cycle, slip_regime, save_fretting_loop_figure,
                                           save_dissipated_energy_figure)
from tribology_contact_mechanics.wear_depth.in_situ_wear_depth import in_situ_wear_depth, loading_compliance_um_per_N, save_wear_depth_figure
from tribology_contact_mechanics.file_readers.opdx import read_opdx
from tribology_contact_mechanics.file_readers.dektak_csv import read_dektak_csv
from tribology_contact_mechanics.wear_scar.profiles import level_profile, scar_size, save_profile_figure
from tribology_contact_mechanics.wear_scar.wear_volume import level_height_map, wear_volume, save_height_map_figure, save_cross_sections_figure
from tribology_contact_mechanics.wear_rate.archard import sliding_distance_m, specific_wear_rate, energy_wear_coefficient
from tribology_contact_mechanics.hertz_contact.hertz_contact import ball_on_flat_contact
from tribology_contact_mechanics.hertz_contact.contact_with_residual_stress import (add_residual_stress_to_contact_stresses,
                                                        save_contact_and_residual_stress_figure)
from tribology_contact_mechanics.file_readers.residual_stress_csv import read_residual_stress_csv
from tribology_contact_mechanics.surface_roughness.roughness_parameters import (profile_roughness, areal_roughness, suggested_cutoff_um,
                                                    save_roughness_profile_figure)
from tribology_contact_mechanics.shared_figures.figures import save_plot_figure
from tribology_contact_mechanics.file_readers.hld import read_hld
from tribology_contact_mechanics.file_readers.ara import read_ara
from tribology_contact_mechanics.file_readers.anton_paar_txt import read_anton_paar_txt
from tribology_contact_mechanics.indentation.oliver_pharr import oliver_pharr_analysis, save_load_depth_figure
from tribology_contact_mechanics.hardness.hardness_statistics import (hardness_summary, vickers_from_indentation_hardness,
                                          save_hardness_map_figure, save_hardness_profile_figure)
from tribology_contact_mechanics.indentation.indent_checks import flag_invalid_indents, flag_indents_near_edge, edge_effect_test

TEST_SWITCHES = ("MAKE_FRICTION", "MAKE_FRETTING_LOOPS", "MAKE_WEAR_DEPTH", "MAKE_HERTZ_CONTACT", "MAKE_WEAR_RATE",
                 "MAKE_CONTACT_WITH_RESIDUAL_STRESS")       # the analyses that read TEST_FILES
REQUIRED_FILES = {   # switch -> the settings it needs
    "MAKE_FRICTION": ["TEST_FILES"], "MAKE_FRETTING_LOOPS": ["TEST_FILES"], "MAKE_WEAR_DEPTH": ["TEST_FILES"],
    "MAKE_WEAR_PROFILES": ["PROFILE_FILES"],
    "MAKE_WEAR_VOLUME": ["WEAR_SCAN_FILES"], "MAKE_WEAR_RATE": ["TEST_FILES", "WEAR_SCAN_FILES"],
    "MAKE_INDENTATION": ["INDENTATION_FILES", "AREA_FUNCTION_FILE"], "MAKE_HARDNESS": ["HARDNESS_FILE"],
    "MAKE_CONTACT_WITH_RESIDUAL_STRESS": ["RESIDUAL_STRESS_FILE"], "MAKE_SURFACE_ROUGHNESS": ["ROUGHNESS_FILES"],
}


def check_files():
    """Stop with a clear message if a switched-on analysis is missing its data files."""
    problems = []
    for switch, settings in REQUIRED_FILES.items():
        if not globals()[switch]:
            continue
        for setting in settings:
            value = globals()[setting]
            files = value if isinstance(value, list) else [value]
            if not files or files == [None]:
                problems.append(f"{switch} is True but {setting} is empty.")
            for file in files:
                if file is not None and not Path(file).exists():
                    problems.append(f"{setting}: file not found: {file}")
    if any(globals()[switch] for switch in TEST_SWITCHES):          # Hertz and contact use TEST_FILES if given
        problems += [f"TEST_FILES: file not found: {file}" for file in TEST_FILES if not Path(file).exists()]
    if MAKE_WEAR_RATE and len(WEAR_SCAN_FILES) != len(TEST_FILES):
        problems.append("MAKE_WEAR_RATE pairs TEST_FILES and WEAR_SCAN_FILES by order: give one scan per test.")
    if FRICTION_DEFINITION not in ("mean_absolute", "amplitude"):
        problems.append(f'FRICTION_DEFINITION must be "mean_absolute" or "amplitude", not {FRICTION_DEFINITION!r}.')
    if WEAR_VOLUME_FOR_WEAR_RATE not in ("worn", "net"):
        problems.append(f'WEAR_VOLUME_FOR_WEAR_RATE must be "worn" or "net", not {WEAR_VOLUME_FOR_WEAR_RATE!r}.')
    if not (ROUGHNESS_CUTOFF_UM is None or ROUGHNESS_CUTOFF_UM == "ISO 4288"
            or isinstance(ROUGHNESS_CUTOFF_UM, (int, float))):
        problems.append(f'ROUGHNESS_CUTOFF_UM must be a number, "ISO 4288" or None, not {ROUGHNESS_CUTOFF_UM!r}.')
    if (INDENT_MAX_DEPTH_FACTOR is None) != (INDENT_MIN_MODULUS_GPA is None):
        problems.append("Set both INDENT_MAX_DEPTH_FACTOR and INDENT_MIN_MODULUS_GPA (or neither) to check indents.")
    if problems:
        problems = list(dict.fromkeys(problems))      # each message once, in order
        raise SystemExit("Please fix the SETTINGS at the top of main.py:\n  " + "\n  ".join(problems))


def mean_and_sd(values):
    values = np.asarray(values, dtype=float)
    return values.mean(), (values.std(ddof=1) if len(values) > 1 else np.nan)


def main():
    check_files()
    out = OUTPUT_DIR / SAMPLE_NAME
    out.mkdir(parents=True, exist_ok=True)
    summary = [f"sample: {SAMPLE_NAME}"]
    try:
        run_analyses(out, summary)
    finally:                        # summary.txt is written even if an analysis stops with an error
        write_summary(out, summary)


def saved(paths):
    """Print the files an analysis wrote."""
    for path in (paths if isinstance(paths, list) else [paths]):
        print(f"  saved {path}")


def run_analyses(out, summary):
    """Run every switched-on analysis; key numbers are appended to `summary`."""
    tests, names = [], []
    if any(globals()[switch] for switch in TEST_SWITCHES):
        for path in TEST_FILES:
            test = read_tst(path)
            tests.append(test)
            names.append(Path(path).stem)
            summary.append(f"test {Path(path).name}: {test.attrs['duration_s']:.0f} s, "
                           f"{test.attrs['oscillation_frequency_Hz']} Hz, set force {test.attrs['set_normal_force_N']} N")
        print("\n".join(summary))

    if MAKE_HERTZ_CONTACT:
        force = tests[0].attrs["set_normal_force_N"] if tests else CONTACT_NORMAL_FORCE_N
        contact = ball_on_flat_contact(force, BALL_DIAMETER_MM, BALL_MODULUS_GPA, BALL_POISSON_RATIO,
                                       SAMPLE_MODULUS_GPA, SAMPLE_POISSON_RATIO)
        results = ("effective_modulus_GPa", "contact_radius_um", "max_pressure_GPa", "mean_pressure_GPa",
                   "approach_um", "max_shear_stress_GPa", "max_shear_depth_um")
        summary.append(f"Hertz contact at {force} N: " + ", ".join(f"{k} {contact[k]:.4g}" for k in results))

    energies = {}
    sliding_cof = None               # mean steady-state Q*/P of the tracks (the sliding friction, for the contact analysis)
    if tests and (MAKE_FRICTION or MAKE_FRETTING_LOOPS or MAKE_WEAR_RATE or MAKE_CONTACT_WITH_RESIDUAL_STRESS):
        cycle_tables = []
        rows = []
        for name, test in zip(names, tests):
            cycles = friction_per_cycle(test)
            energy = dissipated_energy_per_cycle(test)
            energies[name] = energy
            cycle_tables.append(cycles)
            if cycles["time_s"].max() < STEADY_STATE_START_S:
                raise SystemExit(f"{name} lasts only {cycles['time_s'].max():.0f} s, less than STEADY_STATE_START_S = "
                                 f"{STEADY_STATE_START_S} s (an aborted test?). Remove it from TEST_FILES or lower the setting.")
            steady = steady_state_friction(cycles, STEADY_STATE_START_S, definition=FRICTION_DEFINITION)
            late = energy[energy["time_s"] >= STEADY_STATE_START_S]
            regime = slip_regime(late)
            rows.append({"track": name, "steady_state_COF": steady["friction_coefficient"],
                         "COF_cycle_to_cycle_SD": steady["standard_deviation"],
                         "steady_state_COF_amplitude": steady_state_friction(cycles, STEADY_STATE_START_S,
                                                                             definition="amplitude")["friction_coefficient"],
                         "energy_COF": late["energy_friction_coefficient"].mean(),
                         "median_energy_ratio": regime["median_energy_ratio"], "regime": regime["regime"],
                         "total_dissipated_energy_J": energy["cumulative_dissipated_energy_J"].iloc[-1],
                         "displacement_amplitude_um": energy["displacement_amplitude_um"].median(),
                         "cycles": len(cycles)})
            table = cycles.merge(energy[["cycle", "displacement_amplitude_um", "dissipated_energy_J",
                                         "cumulative_dissipated_energy_J", "energy_ratio",
                                         "energy_friction_coefficient"]], on="cycle")
            table.to_csv(out / f"{name}_per_cycle.csv", index=False, float_format="%.6g")
            saved(out / f"{name}_per_cycle.csv")
        per_track = pd.DataFrame(rows)
        per_track.to_csv(out / "tracks.csv", index=False)
        saved(out / "tracks.csv")
        mean, sd = mean_and_sd(per_track["steady_state_COF"])
        sliding_cof = per_track["steady_state_COF_amplitude"].mean()
        summary.append(f"steady-state COF ({FRICTION_DEFINITION}, from {STEADY_STATE_START_S} s): "
                       f"{mean:.4f} +- {sd:.4f} (mean +- SD of {len(per_track)} tracks)")
        if (per_track["median_energy_ratio"] < 0.2).any():
            summary.append("WARNING: some tracks are not in gross slip (energy ratio < 0.2): "
                           + ", ".join(per_track.loc[per_track["median_energy_ratio"] < 0.2, "track"])
                           + " - look at their fretting loops before trusting their COF")
        if MAKE_FRICTION:
            saved(save_friction_figure(cycle_tables, out / "COF", labels=names, definition=FRICTION_DEFINITION))

    if MAKE_FRETTING_LOOPS:
        for name, test in zip(names, tests):
            n_cycles = len(energies[name])
            chosen = [c for c in LOOP_CYCLES if c <= n_cycles]
            saved(save_fretting_loop_figure(test, chosen, out / f"{name}_fretting_loops"))
        saved(save_dissipated_energy_figure(list(energies.values()), out / "dissipated_energy", labels=names))
        summary.append("total dissipated energy (J): "
                       + ", ".join(f"{n} {e['cumulative_dissipated_energy_J'].iloc[-1]:.1f}" for n, e in energies.items()))

    if MAKE_WEAR_DEPTH:
        compliances = [loading_compliance_um_per_N(path) if CORRECT_WEAR_DEPTH_FOR_LOAD else 0.0
                       for path in TEST_FILES]
        depths = [in_situ_wear_depth(test, compliance_um_per_N=c) for test, c in zip(tests, compliances)]
        saved(save_wear_depth_figure(depths, out / "wear_depth", labels=names))
        pd.concat([d.assign(track=n) for n, d in zip(names, depths)]).to_csv(out / "wear_depth.csv", index=False)
        saved(out / "wear_depth.csv")
        summary.append("in-situ wear depth at the end (um, + = ball moved down"
                       + (", corrected for load changes" if CORRECT_WEAR_DEPTH_FOR_LOAD else "") + "): "
                       + ", ".join(f"{n} {d['wear_depth_um'].iloc[-1]:.2f}" for n, d in zip(names, depths)))
        if CORRECT_WEAR_DEPTH_FOR_LOAD:
            summary.append("carriage compliance from each loading step (um/N): "
                           + ", ".join(f"{n} {c:.3f}" for n, c in zip(names, compliances)))

    if MAKE_WEAR_PROFILES:
        levelled_profiles, rows = [], []
        for path in PROFILE_FILES:
            profile = read_dektak_csv(path) if Path(path).suffix.lower() == ".csv" else read_opdx(path)
            if not isinstance(profile, pd.DataFrame):
                raise SystemExit(f"{path} is a 3-D scan: put it in WEAR_SCAN_FILES, not PROFILE_FILES")
            levelled = level_profile(profile, end_fraction=PROFILE_END_FRACTION)
            levelled_profiles.append(levelled)
            rows.append({"profile": Path(path).stem, **scar_size(levelled)})
        table = pd.DataFrame(rows)
        table.to_csv(out / "wear_scar_profiles.csv", index=False)
        saved(out / "wear_scar_profiles.csv")
        saved(save_profile_figure(levelled_profiles, out / "wear_scar_profiles", curve_labels=list(table["profile"])))
        mean, sd = mean_and_sd(table["worn_area_um2"])
        summary.append(f"wear-scar cross-sections: worn area {mean:.4g} +- {sd:.3g} um2, max depth "
                       f"{table['max_depth_um'].mean():.3g} um, width {table['width_um'].mean():.4g} um "
                       f"(mean of {len(table)} profiles)")

    volumes = []
    if MAKE_WEAR_VOLUME or MAKE_WEAR_RATE:
        for path in WEAR_SCAN_FILES:
            scan = read_opdx(path)
            if isinstance(scan, pd.DataFrame):
                raise SystemExit(f"{path} is a line scan: put it in PROFILE_FILES, not WEAR_SCAN_FILES")
            levelled = level_height_map(scan, border_width_um=WEAR_SCAN_BORDER_UM)
            volumes.append({"scan": Path(path).stem, **wear_volume(levelled, rim_width_um=WEAR_SCAR_RIM_UM)})
            if MAKE_WEAR_VOLUME:
                saved(save_height_map_figure(levelled, out / f"{Path(path).stem}_height_map"))
                saved(save_cross_sections_figure(levelled, out / f"{Path(path).stem}_cross_sections"))
        table = pd.DataFrame(volumes)
        table.to_csv(out / "wear_volume.csv", index=False)
        saved(out / "wear_volume.csv")
        for kind in ("worn", "net"):
            mean, sd = mean_and_sd(table[f"{kind}_volume_um3"])
            summary.append(f"{kind} wear volume: {mean:.4g} +- {sd:.3g} um3 (mean +- SD of {len(table)} scans)")

    if MAKE_WEAR_RATE:
        rows = []
        for name, test, volume in zip(names, tests, volumes):
            used_volume = volume[f"{WEAR_VOLUME_FOR_WEAR_RATE}_volume_um3"]
            stage = sliding_distance_m(test)
            contact = sliding_distance_m(test, at_contact=True)
            energy = energies[name]["cumulative_dissipated_energy_J"].iloc[-1]
            force = test.attrs["set_normal_force_N"]
            rows.append({"track": name, "scan": volume["scan"], "volume_um3": used_volume,
                         "stage_sliding_distance_m": stage, "contact_sliding_distance_m": contact,
                         "specific_wear_rate_stage_mm3_per_Nm": specific_wear_rate(used_volume, force, stage),
                         "specific_wear_rate_contact_mm3_per_Nm": specific_wear_rate(used_volume, force, contact),
                         "dissipated_energy_J": energy,
                         "energy_wear_coefficient_um3_per_J": energy_wear_coefficient(used_volume, energy)})
        table = pd.DataFrame(rows)
        table.to_csv(out / "wear_rates.csv", index=False)
        saved(out / "wear_rates.csv")
        for column in ("specific_wear_rate_stage_mm3_per_Nm", "specific_wear_rate_contact_mm3_per_Nm",
                       "energy_wear_coefficient_um3_per_J"):
            mean, sd = mean_and_sd(table[column])
            summary.append(f"{column} ({WEAR_VOLUME_FOR_WEAR_RATE} volume): {mean:.4g} +- {sd:.3g}")

    if MAKE_INDENTATION:
        tip = read_ara(AREA_FUNCTION_FILE)
        tables = []
        for path in INDENTATION_FILES:
            curve = read_hld(path)
            results = oliver_pharr_analysis(curve, tip, SAMPLE_POISSON_RATIO, beta=INDENTATION_BETA)
            saved(save_load_depth_figure(curve, results, out / f"{Path(path).stem}_load_depth"))
            tables.append(results)
        indents = pd.concat(tables, ignore_index=True)
        indents.to_csv(out / "indentation_results.csv", index=False)
        saved(out / "indentation_results.csv")
        # hardness against contact depth: shows the depth dependence (indentation size effect, surface layers)
        saved(save_plot_figure([(indents["contact_depth_nm"], indents["hardness_GPa"])], out / "hardness_vs_depth",
                               x_label="Contact depth (nm)", y_label="Hardness (GPa)", lines=False))
        summary.append(f"indentation: {len(indents)} unloadings from {len(INDENTATION_FILES)} curves, beta = "
                       f"{INDENTATION_BETA}. The means below pool ALL unloadings (all depths): see "
                       f"hardness_vs_depth before quoting one number.")
        for column in ("hardness_GPa", "reduced_modulus_GPa", "indentation_modulus_GPa"):
            row = hardness_summary(indents, value_column=column).iloc[0]
            summary.append(f"indentation {column}: {row['mean']:.4g} +- {row['standard_deviation']:.3g} "
                           f"(95 % CI {row['confidence_interval_low']:.4g}-{row['confidence_interval_high']:.4g}, "
                           f"n = {row['n']})")

    if MAKE_HARDNESS:
        results = read_anton_paar_txt(HARDNESS_FILE)
        results["HV_from_H_IT"] = vickers_from_indentation_hardness(results["hardness_GPa"])
        if INDENT_MAX_DEPTH_FACTOR is not None and INDENT_MIN_MODULUS_GPA is not None:
            results = flag_invalid_indents(results, INDENT_MAX_DEPTH_FACTOR, INDENT_MIN_MODULUS_GPA,
                                           group_column=HARDNESS_GROUP_COLUMN)
            summary.append(f"indent checks: {int((~results['valid']).sum())} of {len(results)} indents invalid "
                           f"(deeper than {INDENT_MAX_DEPTH_FACTOR} x median or modulus below "
                           f"{INDENT_MIN_MODULUS_GPA} GPa); they are left out of the statistics below")
        if INDENT_EDGE_X_UM is not None:
            results = flag_indents_near_edge(results, INDENT_EDGE_X_UM)
            summary.append(f"indent checks: {int(results['near_edge'].sum())} indents closer than 3 indent sizes "
                           f"to the edge at x = {INDENT_EDGE_X_UM} um (column near_edge in hardness_indents.csv)")
        if INDENT_EDGE_SIDE is not None:
            for column in ("indentation_modulus_GPa", "hardness_GPa"):
                test = edge_effect_test(results, INDENT_EDGE_SIDE, value_column=column)
                summary.append(f"edge-effect test ({column}, from {INDENT_EDGE_SIDE}): first indent of each line "
                               f"vs the rest, median change {test['median_relative_change_percent']:.1f} %, "
                               f"Wilcoxon p = {test['p_value']:.3g} ({len(test['per_line'])} lines)")
        results.to_csv(out / "hardness_indents.csv", index=False)
        saved(out / "hardness_indents.csv")
        if "valid" in results:
            results = results[results["valid"]]
        table = pd.concat([hardness_summary(results, value_column=column, group_column=HARDNESS_GROUP_COLUMN)
                           for column in ("hardness_GPa", "indentation_modulus_GPa", "HV_from_H_IT")])
        table.to_csv(out / "hardness_summary.csv", index=False)
        saved(out / "hardness_summary.csv")
        saved(save_hardness_map_figure(results, out / "hardness_map"))
        saved(save_hardness_profile_figure(results, out / "hardness_profile",
                                           direction_deg=HARDNESS_PROFILE_DIRECTION_DEG,
                                           bin_width_um=HARDNESS_PROFILE_BIN_UM))
        hardness = table[table["quantity"] == "hardness_GPa"]
        for _, row in hardness.iterrows():
            summary.append(f"hardness H_IT ({row.iloc[0]}): {row['mean']:.4g} +- {row['standard_deviation']:.3g} GPa "
                           f"(n = {row['n']})")

    if MAKE_CONTACT_WITH_RESIDUAL_STRESS:
        force = tests[0].attrs["set_normal_force_N"] if tests else CONTACT_NORMAL_FORCE_N
        contact = ball_on_flat_contact(force, BALL_DIAMETER_MM, BALL_MODULUS_GPA, BALL_POISSON_RATIO,
                                       SAMPLE_MODULUS_GPA, SAMPLE_POISSON_RATIO)
        friction = sliding_cof            # Hamilton's formula needs the sliding friction: Q*/P in gross slip
        combined = add_residual_stress_to_contact_stresses(contact, read_residual_stress_csv(RESIDUAL_STRESS_FILE),
                                                           friction_coefficient=friction)
        combined.to_csv(out / "contact_with_residual_stress.csv", index=False)
        saved(out / "contact_with_residual_stress.csv")
        saved(save_contact_and_residual_stress_figure(combined, out / "contact_with_residual_stress"))
        hertz_peak = combined.attrs["largest_hertz_von_mises"]
        combined_peak = combined.attrs["largest_combined_von_mises_in_contact_zone"]
        summary.append(f"contact at {force} N: largest von Mises stress {hertz_peak['stress_MPa']:.0f} MPa at "
                       f"{hertz_peak['depth_um']:.1f} um (Hertz alone), {combined_peak['stress_MPa']:.0f} MPa at "
                       f"{combined_peak['depth_um']:.1f} um with the residual stress (within the contact-stress zone)")
        if friction is not None:
            surface = combined.attrs["surface"]
            summary.append(f"trailing-edge surface tension at sliding COF Q*/P = {friction:.3f}: {surface['trailing_edge_tension_MPa']:.0f} MPa, "
                           f"with the surface residual stress {surface['trailing_edge_tension_with_residual_x_MPa']:.0f} MPa (x), "
                           f"{surface['trailing_edge_tension_with_residual_y_MPa']:.0f} MPa (y)")
        summary.extend(f"note: {note}" for note in combined.attrs["notes"])

    if MAKE_SURFACE_ROUGHNESS:
        rows = []
        for path in ROUGHNESS_FILES:
            surface = read_dektak_csv(path) if Path(path).suffix.lower() == ".csv" else read_opdx(path)
            is_map = not isinstance(surface, pd.DataFrame)
            measure = areal_roughness if is_map else profile_roughness
            cutoff = ROUGHNESS_CUTOFF_UM
            if cutoff == "ISO 4288":          # ISO 4288: a first look without filter, then the cutoff for that Ra
                first = measure(surface, None)
                cutoff = suggested_cutoff_um(first["Sa_um"] if is_map else first["Ra_um"])
            try:
                result = measure(surface, cutoff)
            except ValueError as problem:
                raise SystemExit(f"Roughness of {Path(path).name}: {problem}. "
                                 "Set ROUGHNESS_CUTOFF_UM in main.py to a smaller number (and say so when you "
                                 "report the values), or measure a longer profile.")
            rows.append({"surface": Path(path).stem, "kind": "3-D map" if is_map else "profile",
                         "cutoff_um": cutoff, **result})
            if not is_map:
                saved(save_roughness_profile_figure(surface, cutoff, out / f"{Path(path).stem}_roughness"))
        table = pd.DataFrame(rows)
        table.to_csv(out / "surface_roughness.csv", index=False)
        saved(out / "surface_roughness.csv")
        for _, row in table.iterrows():
            values = (f"Sa {row['Sa_um']:.4g}, Sq {row['Sq_um']:.4g}, Sz {row['Sz_um']:.4g} um" if row["kind"] == "3-D map"
                      else f"Ra {row['Ra_um']:.4g}, Rq {row['Rq_um']:.4g}, Rz {row['Rz_um']:.4g} um")
            summary.append(f"roughness {row['surface']} ({row['kind']}, cutoff {row['cutoff_um']} um): {values}")



def write_summary(out, summary):
    """Save the key numbers and every setting, so the run can be repeated exactly."""
    settings = {k: v for k, v in globals().items() if k.isupper() and k not in ("REQUIRED_FILES", "TEST_SWITCHES")}
    (out / "summary.txt").write_text(
        "\n".join(summary) + "\n\nSETTINGS\n" + "\n".join(f"{k} = {v!r}" for k, v in settings.items()) + "\n",
        encoding="utf-8")
    print("\n" + "\n".join(summary))
    print(f"\nAll results in {out.resolve()}")


if __name__ == "__main__":
    main()
