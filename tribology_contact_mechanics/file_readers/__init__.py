"""
file_readers: open tribology, profilometry and indentation files from different
instruments, so the analysis packages work the same for every instrument.

    from tribology_contact_mechanics.file_readers.tst import read_tst                    # Bruker UMT TriboLab raw test (.tst)
    from tribology_contact_mechanics.file_readers.umt_txt import read_umt_txt            # Bruker Data Viewer export of a test (.txt)
    from tribology_contact_mechanics.file_readers.opdx import read_opdx                  # Bruker Dektak / Vision64 scan (.OPDx)
    from tribology_contact_mechanics.file_readers.dektak_csv import read_dektak_csv      # profile exported from Vision64 (.csv)
    from tribology_contact_mechanics.file_readers.hld import read_hld                    # Hysitron (PI 89) indentation curve (.hld)
    from tribology_contact_mechanics.file_readers.ara import read_ara                    # Hysitron tip area function (.ara)
    from tribology_contact_mechanics.file_readers.anton_paar_txt import read_anton_paar_txt   # Anton Paar MHT results (.TXT)
    from tribology_contact_mechanics.file_readers.residual_stress_csv import read_residual_stress_csv   # residual-stress depth profile (.csv)

Every reader returns one of FIVE common formats:

1. TRIBOLOGY TEST (read_tst, read_umt_txt): a pandas DataFrame, one row per
   time sample, in time order. CORE COLUMNS (same names, units and signs in every reader):
       time_s                 time since the start of the test step, s
       tangential_force_N     friction (tangential) force as measured; its sign follows the
                              sliding direction, so it swings + / - every stroke
       normal_force_N         normal load, POSITIVE when the ball presses on the sample
       stroke_position_um     position of the reciprocating stage (the sliding displacement), µm
       vertical_position_um   height of the upper carriage holding the ball, µm; see each reader
                              for which way is positive. In-situ wear depth = change of this value.
   VENDOR EXTRAS keep the vendor's names (read_umt_txt: Ff, COF, computed by Bruker's software).
   test.attrs (read_tst): format, source_file, sampling_rate_Hz, oscillation_frequency_Hz,
               set_normal_force_N, duration_s, start_time, step_title, ...

2. SURFACE HEIGHTS (read_opdx, read_dektak_csv)
   a 3-D map (heights over an area) -> a HeightMap (tribology_contact_mechanics/file_readers/height_map.py): heights_um (rows = y, columns = x),
                 x_step_um, y_step_um, source_file, metadata
   a line scan (a profile)          -> a pandas DataFrame with columns position_um, height_um (attrs: source_file, format)

3. INDENTATION CURVE (read_hld): a pandas DataFrame, one row per sample, with
       time_s, depth_nm, load_mN
   curve.attrs: format, source_file, stage position, and the load function (segments).

4. INDENT RESULTS (read_anton_paar_txt, and tribology_contact_mechanics.indentation.oliver_pharr for many curves):
   a pandas DataFrame, one row per indent. CORE COLUMNS:
       max_load_mN, max_depth_nm, contact_depth_nm, contact_stiffness_mN_per_nm,
       hardness_GPa (H_IT), reduced_modulus_GPa (Er), indentation_modulus_GPa (E_IT),
       x_um, y_um (stage position of the indent)
   VENDOR EXTRAS keep the vendor's names (Anton Paar: HVIT, CIT, nit, Welast, ...).

5. RESIDUAL STRESS PROFILE (read_residual_stress_csv): a pandas DataFrame, one row per
   measured depth: depth_um (below the original surface), stress_MPa (tensile positive),
   stress_uncertainty_MPa, direction (e.g. phi_0, phi_90). Written by the XRD toolkit.

CRITICAL
1. Each reader converts its instrument's storage into these formats (units, signs,
   names). Do conversions in the reader, never in analysis code.
2. Vendor-computed numbers (Bruker's COF, Anton Paar's HVIT, Hysitron's H) are kept
   only as extras, to CHECK our own literature-based calculations, never as inputs.
"""
