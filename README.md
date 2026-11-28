# Tribology_Contact_Mechanics

Python tools for fretting / reciprocating wear tests, wear-scar profilometry,
surface roughness, indentation and hardness, and contact stresses, built on published
methods: coefficient of friction, fretting loops and dissipated energy, in-situ wear
depth, wear-scar profiles and volumes, Archard and energy wear rates, roughness
parameters, Hertz contact (alone and with a measured residual-stress profile),
Oliver–Pharr indentation, indent quality checks and hardness statistics. Each analysis is its own small package, so you can run all of
them with one script or use just the one you need.

## What it does

| Package | Output |
|---|---|
| `friction` | COF per cycle (mean \|Q\|/P and Q\*/P), steady-state COF, COF-vs-time figure |
| `fretting_loops` | fretting loops (force vs displacement), dissipated energy per cycle and cumulative, sliding regime (gross / partial slip), energy COF |
| `wear_depth` | in-situ wear depth from the ball carriage's vertical position |
| `wear_scar` | levelled wear-scar profiles (depth, width, worn and piled-up area) and wear volume from 3-D scans |
| `wear_rate` | sliding distance, Archard specific wear rate, energy wear coefficient |
| `surface_roughness` | profile (Ra, Rq, Rz, ...) and areal (Sa, Sq, Sz, ...) roughness with ISO Gaussian filtering and cutoff choice |
| `hertz_contact` | ball-on-flat Hertz contact: contact radius, pressures, stresses below the contact, trailing-edge tension when sliding, Mindlin gross-slip displacement; the same stresses combined with a measured residual-stress profile (von Mises, Tresca) |
| `indentation` | Oliver–Pharr hardness and modulus from load–displacement curves; indent checks (invalid indents, distance from an edge, edge effect, pile-up) |
| `hardness` | hardness statistics (mean, SD, 95 % CI), Vickers number from indentation hardness, hardness maps and profiles |

## Supported file formats

| Instrument | Format | Reader |
|---|---|---|
| Bruker UMT TriboLab | raw test `.tst` | `tribology_contact_mechanics/file_readers/tst.py` |
| Bruker Data Viewer | text export `.txt` (used to check, not to analyse) | `tribology_contact_mechanics/file_readers/umt_txt.py` |
| Bruker DektakXT / Vision64 | scan `.OPDx` | `tribology_contact_mechanics/file_readers/opdx.py` |
| Bruker Vision64 | exported profile `.csv` | `tribology_contact_mechanics/file_readers/dektak_csv.py` |
| Hysitron PI 89 | indentation curve `.hld`, tip area function `.ara` | `tribology_contact_mechanics/file_readers/hld.py`, `tribology_contact_mechanics/file_readers/ara.py` |
| Anton Paar MHT / STeP | results export `.TXT` | `tribology_contact_mechanics/file_readers/anton_paar_txt.py` |
| XRD toolkit (sin²ψ, separate repository) | residual-stress depth profile `.csv` | `tribology_contact_mechanics/file_readers/residual_stress_csv.py` |

## Installation

You need Python (tested with 3.12). Install this toolkit into your Python
environment as a package, so that its analyses can be used from any folder,
for example from a repository for one paper:

```
pip install -e "C:\path\to\Tribology_Contact_Mechanics"
```

`-e` ("editable") links the installed package to this folder: changes made
here, or pulled from GitHub, are used straight away without reinstalling. pip
also installs the packages this toolkit needs (listed in `pyproject.toml`, the
same as `requirements.txt`). In PyCharm, run the command in the **Terminal**
tab at the bottom of the window; it uses the project's interpreter.

To install straight from GitHub instead (e.g. on another computer):

```
pip install "git+https://github.com/kakjad/Tribology_Contact_Mechanics"
```

After installing, any script can use it, e.g.
`from tribology_contact_mechanics.file_readers.hld import read_hld`.
`main.py` also runs without installing, from this folder.

## Quick start: analyse one sample with `main.py`

1. Open `main.py`.
2. Under **SETTINGS**, set `SAMPLE_NAME` and the files you have: the repeated
   tracks (`TEST_FILES`, `.tst`), and if you have them the wear-scar scans,
   exported profiles, indentation curves and hardness export. Leave the others empty.
3. Check the test and material settings (ball diameter, moduli, Poisson ratios,
   steady-state start time).
4. Under **WHICH ANALYSES TO RUN**, set each switch to `True` or `False`.
5. Run `main.py` (in PyCharm: right-click in the editor → **Run 'main'**).

Everything is saved to `results/<sample name>/`: PNG and TIFF figures (300 dpi),
CSV tables, and `summary.txt` with the key numbers **and every setting used**, so a
run can be repeated exactly.

## Using one analysis in your own script

Every module starts with a short **HOW TO USE** example. For instance:

```python
from tribology_contact_mechanics.file_readers.tst import read_tst
from tribology_contact_mechanics.friction.friction_coefficient import friction_per_cycle, steady_state_friction

test = read_tst(r"C:\path\to\your\WR_RT_TR1.tst")
cycles = friction_per_cycle(test)
print(steady_state_friction(cycles, start_s=1200))
```

## Repository layout

```
main.py            example pipeline with settings and on/off switches
requirements.txt   packages to install
pyproject.toml     makes this folder installable (see Installation)
tribology_contact_mechanics/ the package itself:
  file_readers/    one reader per file format -> five common formats
  shared_figures/  the journal figure style and figure-saving code
  friction/ fretting_loops/ wear_depth/ wear_scar/ wear_rate/
  surface_roughness/ hertz_contact/ indentation/ hardness/
                   one package per analysis
```

## The common data formats

Every reader returns one of five formats, described in `tribology_contact_mechanics/file_readers/__init__.py`:
a **tribology test** table (`time_s`, `tangential_force_N`, `normal_force_N` positive
when pressing, `stroke_position_um`, `vertical_position_um`), **surface heights**
(a `HeightMap` in µm, or a profile table `position_um`, `height_um`), an
**indentation curve** (`time_s`, `depth_nm`, `load_mN`), **indent results** (one
row per indent: hardness, moduli, depths, position) and a **residual-stress profile**
(`depth_um`, `stress_MPa` tensile positive, `stress_uncertainty_MPa`, `direction`). Every unit and sign conversion
happens in the reader, never in the analysis code. Vendor-computed numbers (Bruker's
COF, Anton Paar's HVIT, ...) are kept only as extras, to check the toolkit's own
calculations.

## Important notes

- **Two COF definitions.** `mean_absolute` (mean |Q|/P over a cycle) is what Bruker's
  software reports and what the 2023 IN625 paper used; `amplitude` (Q\*/P) is the
  usual fretting definition and is about 1.35× larger for the IN625 tests at room
  temperature (1.5× at 700 °C). Always
  state which one you report.
- **10 samples per cycle.** The UMT records 100 samples per second, so a 10 Hz
  fretting cycle has only 10 points. The stroke amplitude, sliding distance and loop
  energy therefore come from a sine fit within each cycle (unbiased), not from the
  sampled maximum and minimum (up to 5 % low). Single-cycle values scatter by a few
  per cent; long averages are reliable.
- **Check the loops.** A loop with almost no area (energy ratio near 0) means the
  ball is not sliding; its "COF" is then elastic force, not friction.
- **Sliding distance: stage or contact.** The stage moves further than the ball slides
  (the set-up deflects first). `sliding_distance_m(test, at_contact=True)` gives the
  slip at the contact from the loop energy; for the IN625 tests it is only 0.25–0.4 of
  the stage distance, so Archard's k differs by that factor. Say which one you use.
- **In-situ wear depth is not scar depth.** It includes ball wear, debris and oxide
  under the ball and thermal expansion. Measure scars with the profilometer. It also
  moves with the load (about 0.75 µm per newton); `CORRECT_WEAR_DEPTH_FOR_LOAD = True`
  removes that, using the compliance measured in the file's own loading step.
- **Wear volume needs an unworn reference.** The volume removed is measured below a
  plane fitted to the unworn border of the scan. A plane fitted to the whole scan
  (scar included) puts as much volume above it as below, so its "net missing volume"
  is close to zero whatever the wear: it is not a wear volume.
- **Indentation β.** `main.py` uses β = 1, as Hysitron's software, because its area
  functions are calibrated with it; the literature value for a Berkovich tip is 1.034
  (Er and E 3.3 % lower). Use the β your area function was made with.
- **Roughness cutoff.** Report the cutoff with every roughness value. `ROUGHNESS_CUTOFF_UM =
  "ISO 4288"` picks it from each surface's own Ra (0.8 mm for Ra 0.1–2 µm, 2.5 mm for
  2–10 µm, 8 mm above); much shorter cutoffs remove real roughness. Values from a 3-D map
  are areal (Sa, Sq, ...), not profile (Ra, Rq, ...) values, and a surface with a lay
  (grinding marks) gives very different Ra along and across it.
- **Indent spacing.** ISO 14577-1 asks for indents at least 3 indent diameters from an
  edge and 5 apart; `flag_indents_near_edge` and `edge_effect_test` check the first.
- **Hertz values describe the start of a test.** Wear flattens the contact quickly.

## Data

No measurement data is included in this repository. `.gitignore` blocks raw and
exported data files (`.tst`, `.OPDx`, `.hld`, `.txt`, `.csv`, `.xlsx`, images, ...)
and the `results/` folder, so they cannot be committed by accident.

## License

The code is released under the GNU General Public License v3.0; see `LICENSE`.
