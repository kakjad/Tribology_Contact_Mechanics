"""
surface_roughness: roughness of a surface profile (Ra, Rq, Rz, ...) or of a 3-D map
(Sa, Sq, Sz, ...) by the ISO definitions, after removing the form and, if you choose a
cutoff, the waviness with the standard Gaussian filter. See roughness_parameters.py.

    from tribology_contact_mechanics.surface_roughness.roughness_parameters import (
        profile_roughness,              # Ra Rq Rz Rp Rv Rt Rsk Rku of a profile (ISO 4287 / 4288 / 16610-21)
        areal_roughness,                # Sa Sq Sz Sp Sv Ssk Sku of a HeightMap (ISO 25178-2 / 16610-61)
        gaussian_roughness_filter,      # split a profile or map into roughness and waviness (mean line)
        suggested_cutoff_um,            # the ISO 4288 cutoff for your Ra (or RSm for periodic profiles)
        save_roughness_profile_figure,  # profile + mean line above, roughness below (PNG + TIFF)
    )
"""
