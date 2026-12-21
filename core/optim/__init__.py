# Manage the importable files, functions, classes, and variables
"""
@reference: PE-GPT: a New Paradigm for Power Electronics Design, by Fanfan Lin, Xinze Li, et al.
@code-author: Xinze Li, Fanfan Lin
@modified-by: Tiến Đạt (2026), based on the original PE-GPT code
@github: https://github.com/XinzeLee/PE-GPT

@reference:
    Following references are related to power electronics GPT (PE-GPT)
    1: PE-GPT: a New Paradigm for Power Electronics Design
        Authors: Fanfan Lin, Xinze Li (corresponding), Weihao Lei, Juan J. Rodriguez-Andina, Josep M. Guerrero, Changyun Wen, Xin Zhang, and Hao Ma
        Paper DOI: 10.1109/TIE.2024.3454408
"""

# import files
from . import obj_func
from . import optimizers
from . import star_metric
from .import obj_func_buck
from .import star_metric_buck

# import functions
from .optimizers import optimize_cs, optimize_mod_dab, optimize_cs_buck, optimize_mod_buck
from .star_metric import locate, eval_cs, eval_zvzcs
from .star_metric_buck import eval_iL_ripple, eval_vout_ripple





__all__ = [
    # importable files
    obj_func,
    optimizers,
    star_metric,
    obj_func_buck,
    star_metric_buck,
    
    
    # importable functions
    optimize_cs,
    optimize_mod_dab,
    
    locate,
    eval_cs,
    eval_zvzcs,
    
    eval_vout_ripple,
    eval_iL_ripple,
    
    # importable variables
    # please directly import from the files #
    
    
    ]

