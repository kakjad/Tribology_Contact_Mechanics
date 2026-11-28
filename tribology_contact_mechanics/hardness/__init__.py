"""
hardness: statistics, Vickers conversion, maps and profiles of indentation results
(INDENT RESULTS tables from read_anton_paar_txt or tribology_contact_mechanics.indentation.oliver_pharr).
See tribology_contact_mechanics/hardness/hardness_statistics.py.

    from tribology_contact_mechanics.hardness.hardness_statistics import (
        hardness_summary,                     # n, mean, SD, 95 % confidence interval per group
        vickers_from_indentation_hardness,    # HV = 0.0945 x H_IT (MPa), ISO 14577-1
        hardness_profile,                     # value against distance along a direction (table)
        save_hardness_map_figure,             # one coloured dot per indent at its x, y position
        save_hardness_profile_figure,         # the profile as a figure, SD error bars when binned
    )
"""
