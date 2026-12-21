"""
@author: Tiến Đạt (2026)
@based-on: PE-GPT (https://github.com/XinzeLee/PE-GPT) by Fanfan Lin, Xinze Li, et al.
@reference: PE-GPT: a New Paradigm for Power Electronics Design, DOI: 10.1109/TIE.2024.3454408
@license: GNU AGPLv3 (see LICENSE)
"""
import copy
import torch
import numpy as np

from ..optim.star_metric_buck import eval_cs_buck, eval_vout_ripple, eval_iL_ripple
from ..utils.pann_utils import get_inputs_buck, evaluate_buck, evaluate_buck_batched
from ..model_zoo.pann_buck_vars import Ts as Ts_buck, Tsim as Tsim_buck, Tslen as Tslen_buck


_BUCK_INPUT_CACHE = {}
_DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def obj_func_buck(x, model_pann_buck, Vin, Vref, PL, fs, Vout_ripple, iL_ripple,
                  return_all=False):
    """
        Objective function for Buck converter, structured analogous to DAB obj_func.

        Difference to DAB:
            - DAB optimizes modulation variables directly in the input generation.
            - Buck optimizes circuit parameters [Lf, Cf], so we update model parameters
              per particle and evaluate by calling evaluate_buck().
    """
    x = np.atleast_2d(np.asarray(x, dtype=np.float32))
    n_particles = x.shape[0]
    if n_particles == 0:
        return np.array([], dtype=np.float32)

    # Guard invalid global conditions to keep PSO stable.
    if (Vin <= 0) or (PL <= 0) or (fs <= 0):
        large_penalty = np.ones((n_particles,), dtype=np.float32) * 1e9
        if return_all:
            zeros = np.zeros((n_particles,), dtype=np.float32)
            pred = np.zeros((n_particles, Tslen_buck, 2), dtype=np.float32)
            return zeros, zeros, zeros, zeros, pred, large_penalty
        return large_penalty

    # Decode particle variables [Lf, Cf].
    Lf = np.clip(x[:, 0], 1e-8, None)
    Cf = np.clip(x[:, 1], 1e-8, None)

    # Build Buck modulation input from required operating point.
    D0 = float(np.clip(Vref / Vin, 1e-4, 1 - 1e-4))
    Ts = 1.0 / float(fs)
    dt = Ts / Tslen_buck
    n_cycles = max(1, int(round(Tsim_buck / Ts_buck)))
    Tsim = Ts * n_cycles
    cache_key = (
        round(float(D0), 8),
        round(float(Vin), 8),
        round(float(dt), 12),
        round(float(Tsim), 8),
        round(float(Ts), 12),
        int(Tslen_buck),
    )
    cached_inputs = _BUCK_INPUT_CACHE.get(cache_key)
    if cached_inputs is None:
        cached_inputs = get_inputs_buck([D0], Vin, dt, Tsim, Ts).astype(np.float32)
        if len(_BUCK_INPUT_CACHE) > 8:
            _BUCK_INPUT_CACHE.clear()
        _BUCK_INPUT_CACHE[cache_key] = cached_inputs
    inputs = torch.FloatTensor(cached_inputs)  # (1, T, 1)

    # Run all N particles in a single batched forward pass (GPU-accelerated).
    target_Ro = float(np.clip((Vref ** 2) / PL, 1e-6, None))
    dt_val    = float(model_pann_buck.cell.dt)
    Lf_t = torch.tensor(Lf, dtype=torch.float32)
    Cf_t = torch.tensor(Cf, dtype=torch.float32)

    with torch.no_grad():
        pred = evaluate_buck_batched(
            inputs, float(Vin), target_Ro, dt_val,
            Lf_t, Cf_t, Tslen_buck, _DEVICE
        )  # (N, Tslen_buck, 2)

    # Metrics block (analogous to DAB obj_func).
    P_pred = pred[..., 1].mean(axis=1) * pred[..., 0].mean(axis=1)
    ipp = eval_cs_buck(pred[..., 0], criterion="ipp")
    Vout_ripple_pred = eval_vout_ripple(pred[..., 1])
    iL_ripple_pred = eval_iL_ripple(pred[..., 0])

    # Penalty block (analogous to DAB objective style).
    penalty = np.zeros((n_particles,), dtype=np.float32)

    P_threshold = 5.0
    idx_P = np.abs(P_pred - PL) > P_threshold
    penalty[idx_P] += (np.abs(P_pred[idx_P] - PL) - P_threshold) * 2

    ipp_origin = copy.deepcopy(ipp)
    safe_P = np.maximum(np.abs(P_pred), 1e-6)
    ipp[~idx_P] = ipp[~idx_P] * PL / safe_P[~idx_P]

    # Ripple setpoint-tracking objective:
    # penalize all deviations (both above and below) so results stay as close as possible to targets.
    vo_scale = max(abs(float(Vout_ripple)), 1e-3)
    iL_scale = max(abs(float(iL_ripple)), 1e-3)

    vo_rel_err = (Vout_ripple_pred - Vout_ripple) / vo_scale
    iL_rel_err = (iL_ripple_pred - iL_ripple) / iL_scale

    # Mixed L1 + L2 tracking loss: L1 keeps robust pull, L2 strongly suppresses large mismatches.
    penalty += np.abs(vo_rel_err) * 25.0 + (vo_rel_err ** 2) * 75.0
    penalty += np.abs(iL_rel_err) * 15.0 + (iL_rel_err ** 2) * 45.0

    if return_all:
        return ipp_origin, P_pred, Vout_ripple_pred, iL_ripple_pred, pred, penalty
    # Make ipp a secondary objective; ripple tracking dominates.
    return penalty + 0.05 * ipp
