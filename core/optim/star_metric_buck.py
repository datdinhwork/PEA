"""
@author: Tiến Đạt (2026)
@based-on: PE-GPT (https://github.com/XinzeLee/PE-GPT) by Fanfan Lin, Xinze Li, et al.
@reference: PE-GPT: a New Paradigm for Power Electronics Design, DOI: 10.1109/TIE.2024.3454408
@license: GNU AGPLv3 (see LICENSE)
"""

import numpy as np
import math

def eval_cs_buck(pred, criterion="ipp"):
    """
        Evaluate the current stress based on the current waveforms
    """
    assert criterion in ["ipp", "irms"]
    
    if criterion == "ipp":
        current_stress = (pred.max(axis=1).ravel() - pred.min(axis=1).ravel())
    elif criterion == "irms":
        current_stress = (pred[..., 0] ** 2).mean(axis=1)
        
    return current_stress


def eval_vout_ripple(vo):
    """
        Evaluate output voltage ripple from vo(t) waveform in %.
        vo: shape (N, Tslen) — output voltage over 1 switching cycle
        return: shape (N,) — voltage ripple as % of mean(vo)
    """
    delta_vo = vo.max(axis=1).ravel() - vo.min(axis=1).ravel()
    vo_mean = vo.mean(axis=1).ravel()
    return delta_vo / vo_mean * 100


def eval_iL_ripple(iL):
    """
        Evaluate inductor current ripple from iL(t) waveform in %.
        iL: shape (N, Tslen) — inductor current over 1 switching cycle
        return: shape (N,) — current ripple as % of mean(iL)
    """
    delta_iL = iL.max(axis=1).ravel() - iL.min(axis=1).ravel()
    iL_mean = iL.mean(axis=1).ravel()
    return delta_iL / iL_mean * 100

def cal_harmonic_components(Uin, Uo, P, fs, Cf, iL_ripple, n):
    
    D = Uo / Uin
    R = Uo ** 2 / P
    ws = 2 * math.pi * fs

    # iL_ripple is the inductor ripple amplitude (in A) used for harmonic calculation.
    iL_hmn = (iL_ripple / (D * (1 - D))) * abs(math.sin(n * math.pi * D)) / (n ** 2 * math.pi ** 2)
    Vout_hmn = iL_hmn / math.sqrt((1 / R) ** 2 + (n * ws * Cf) ** 2)
    return iL_hmn, Vout_hmn