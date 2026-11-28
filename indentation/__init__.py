"""
indentation: Oliver-Pharr analysis of indentation load-depth curves (from file_readers.hld),
giving one INDENT RESULTS row per unloading. See indentation/oliver_pharr.py.

    from indentation.oliver_pharr import (
        oliver_pharr_analysis,      # H, Er, E, hc, S for every unloading of one curve
        unloading_curves,           # the unloading parts of a curve, one DataFrame each
        save_load_depth_figure,     # Depth (nm) vs Load (mN) with the fitted unloading curves
    )

Quality checks of any INDENT RESULTS table (Anton Paar or Oliver-Pharr). See indentation/indent_checks.py.

    from indentation.indent_checks import (
        flag_invalid_indents,       # too deep (x the median depth) or too low a modulus: your limits
        flag_indents_near_edge,     # distance from a straight edge in indent sizes (ISO 14577-1: >= 3)
        edge_effect_test,           # first indent of each line vs the rest of the line (Wilcoxon)
        pile_up_ratio,              # optical / Oliver-Pharr contact area, H and Er with the optical area
    )
"""
