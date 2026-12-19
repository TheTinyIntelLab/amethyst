"""Frozen CONF-TDC2 recipes and archived CONF-TDC comparator statistics."""

# Task -> (metric, CONF-TDC2 method, (CONF-TDC method, q, test mean, test SD)).
RECIPES = {
    "caco2_wang": ("mae", "TINY4_ana_lwr_mapl_desc", ("ANA+R", 8, 0.434, 0.011)),
    "hia_hou": ("auroc", "ENS_rev4fp_q8", ("ANA", 8, 0.938, 0.026)),
    "pgp_broccatelli": ("auroc", "TINY4_ana_lwr_mapl_desc", ("ANA+R", 4, 0.924, 0.005)),
    "bioavailability_ma": (
        "auroc",
        "TINY4_ana_lwr_mapl_desc",
        ("ANA", 4, 0.707, 0.016),
    ),
    "lipophilicity_astrazeneca": (
        "mae",
        "TINY4_ana_lwr_mapl_desc",
        ("ANA+R", 8, 0.77, 0.008),
    ),
    "solubility_aqsoldb": (
        "mae",
        "TINY4_ana_lwr_mapl_desc",
        ("ANA+R", 8, 1.337, 0.049),
    ),
    "bbb_martins": ("auroc", "TINY4_ana_lwr_mapl_desc", ("ANA+R", 4, 0.855, 0.005)),
    "ppbr_az": ("mae", "TINY4_ana_lwr_mapl_desc", ("ANA", 8, 9.432, 0.126)),
    "vdss_lombardo": ("spearman", "MULTI_avg4_q8", ("ANA", 8, 0.546, 0.024)),
    "cyp2c9_veith": ("auprc", "TINY4_ana_lwr_mapl_desc", ("ANA+R", 4, 0.722, 0.002)),
    "cyp2d6_veith": ("auprc", "TINY4_ana_lwr_mapl_desc", ("ANA+R", 4, 0.609, 0.003)),
    "cyp3a4_veith": ("auprc", "TINY4_ana_lwr_mapl_desc", ("ANA+R", 4, 0.815, 0.001)),
    "cyp2c9_substrate_carbonmangels": ("auprc", "ANA_q8", ("ANA", 8, 0.396, 0.027)),
    "cyp2d6_substrate_carbonmangels": (
        "auprc",
        "ENS_rev4fp_q8",
        ("ANA", 4, 0.646, 0.021),
    ),
    "cyp3a4_substrate_carbonmangels": (
        "auroc",
        "MULTI_avg4_q8",
        ("ANA", 4, 0.629, 0.009),
    ),
    "half_life_obach": ("spearman", "ANA_q8", ("ANA", 8, 0.404, 0.017)),
    "clearance_hepatocyte_az": ("spearman", "ENS_rev4fp_q8", ("ANA", 8, 0.415, 0.016)),
    "clearance_microsome_az": (
        "spearman",
        "TINY4_ana_lwr_mapl_desc",
        ("ANA", 8, 0.538, 0.018),
    ),
    "ld50_zhu": ("mae", "TINY4_ana_lwr_mapl_desc", ("ANA", 8, 0.568, 0.014)),
    "herg": ("auroc", "TINY4_ana_lwr_mapl_desc", ("ANA+R", 4, 0.776, 0.01)),
    "ames": ("auroc", "ENS_rev4fp_q8", ("ANA", 4, 0.806, 0.004)),
    "dili": ("auroc", "MULTI_avg4_q8", ("ANA", 8, 0.799, 0.022)),
}
