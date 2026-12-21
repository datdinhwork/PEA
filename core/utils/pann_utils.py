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

import torch
import numpy as np
import warnings
warnings.simplefilter(action='ignore', category=FutureWarning)

from collections import deque
from scipy import signal




def sync(vp, Vin):
    """
        Conduct synchronization
    """
    idx = 0
    for i in range(len(vp)-1):
        if (vp[i]<-Vin/2) and (vp[i+1]>=-Vin/2):
            idx = i+1
            break
    return idx


def create_vpvs(D0, D1, D2, Vin, Vref, 
                D1_cycle=0.5, D2_cycle=0.5):
    """
        Support these modulation strategies:
            1. Single phase shift (SPS)
            2. Double phase shift (DPS)
            3. Extended phase shift (EPS)
            4. Triple phase shift (TPS)
            5. Hybrid phase shift and duty cycle (5DOF)
    """
    
    D0 = D0+D1-D2
    # create a time array with the sampling period dt
    t = np.linspace(0, Ts, round(Ts/dt), endpoint=False)
    
    # create switching functions
    s_pri = signal.square(2*np.pi/Ts*t, D1_cycle)
    s_pri2 = deque(-s_pri)
    s_pri2.rotate(int(np.ceil(np.round(D1*Ts/2/dt, 5))))
    
    s_sec = deque(signal.square(2*np.pi/Ts*t, D2_cycle))
    s_sec.rotate(int(np.ceil(np.round(D0*Ts/2/dt, 5))))
    s_sec2 = deque(-np.array(s_sec))
    s_sec2.rotate(int(np.ceil(np.round(D2*Ts/2/dt, 5))))
    
    # create high-frequency ac waveforms
    vp = (np.array(s_pri)+np.array(s_pri2)).clip(-1, 1)*Vin
    vs = (np.array(s_sec)+np.array(s_sec2)).clip(-1, 1)*Vref
    
    # extend the length of waveforms
    vp = np.tile(vp, (round(Tsim/Ts),))
    vs = np.tile(vs, (round(Tsim/Ts),))
    
    # perform synchronization
    idx = sync(vp, Vin)
    vp = vp[idx:Tslen*(round(Tsim/Ts)-1)+idx]
    vs = vs[idx:Tslen*(round(Tsim/Ts)-1)+idx]
    return vp, vs


def transform(input_, pred, Vin, convert_to_mean=False):
    """
        Perform synchronization, which extends to general modulation modeling
    """
    
    if isinstance(input_, torch.Tensor):
        pred_o = torch.zeros(input_.shape[0], Tslen, 
                             pred.shape[-1]).to(input_.device)
        input_o = torch.zeros(input_.shape[0], Tslen, 
                              input_.shape[-1]).to(input_.device)
    elif isinstance(input_, np.ndarray):
        pred_o = np.zeros((input_.shape[0], Tslen, 
                           pred.shape[-1]), np.float32)
        input_o = np.zeros((input_.shape[0], Tslen, 
                            input_.shape[-1]), np.float32)
    
    for i in range(input_.shape[0]):
        vp = input_[i, :, 0]
        idx = sync(vp, Vin)
        pred_o[i] = pred[i, idx:idx+Tslen]
        input_o[i] = input_[i, idx:idx+Tslen]
        if convert_to_mean:
            pred_o[i, :, 0] -= pred_o[i, :, 0].mean() # eleminate DC bias for steady-state waveforms
    return pred_o, input_o


def get_inputs(D0, D1, D2, phi1, phi2, Vin, Vref):
    """
        Expert system: store the knowledge to generate key switching waveforms vp and vs
    """
    
    inputs = []
    
    for _D0, _D1, _D2, _phi1, _phi2 in zip(D0, D1, D2, phi1, phi2):
        vp_, vs_ = create_vpvs(_D0, _D1, _D2, Vin, Vref, 
                              D1_cycle=0.5+_phi1/2, D2_cycle=0.5+_phi2/2)
        _input = np.concatenate([vp_[None, :, None], 
                                  vs_[None, :, None]], axis=-1)
        inputs.append(_input)
    return np.concatenate(inputs, axis=0)


def evaluate(inputs, targets, model_pann, 
             Vin, convert_to_mean=True):
    """
        Evaluate all for PANN using PyTorch
    """
    
    model_pann = model_pann.to("cpu")
    model_pann.eval()
    
    with torch.no_grad():
        
        if targets is None:
            state0 = torch.zeros((inputs.shape[0], 1, 1))
        else:
            state0 = targets[:, 0:1]
        pred = model_pann.forward(inputs, state0)
        
        pred, inputs = transform(inputs[:, -2*Tslen:], pred[:, -2*Tslen:], Vin,
                                 convert_to_mean=convert_to_mean)
        if targets is None:
            return pred, inputs
        test_loss = (targets[:, 1:]-pred).abs().mean().item()
        return pred, inputs, test_loss


def evaluate_onnx(inputs, targets, model_pann_onnx, 
                  Vin, convert_to_mean=True):
    """
        Evaluate all for PANN using ONNX inference engine
    """
    
    key1, key2 = [key.name for key in model_pann_onnx.get_inputs()]
    ort_inputs = {key: None for key in [key1, key2]}
    
    
    if targets is None:
        state0 = np.zeros((inputs.shape[0], 1, 1)).astype(np.float32)
    else:
        state0 = targets[:, 0:1]

    pred = []
    for j in range(inputs.shape[1]//seqlen_onnx):
        ort_inputs[key1] = inputs[:, j*seqlen_onnx:(j+1)*seqlen_onnx]
        ort_inputs[key2] = state0
        ort_outs = model_pann_onnx.run(None, ort_inputs)[0]
        state0 = ort_outs[:, -1:]
        pred.append(ort_outs)
    pred = np.concatenate(pred, axis=1)
        
    pred, inputs = transform(inputs[:, -2*Tslen:], pred[:, -2*Tslen:], Vin,
                             convert_to_mean=convert_to_mean)
    if targets is None:
        return pred, inputs
    test_loss = np.abs(targets[:, 1:]-pred).mean()
    return pred, inputs, test_loss

from ..model_zoo.pann_dab_vars import Ts, dt, Tsim, Tslen, seqlen_onnx



def duty_cycle_mod(D0, Vin, dt, Tsim, Ts):
    """
        Modulation strategy for Buck converters.

        Return normalized switching signal s_pri in [0, 1].
        NOTE:
            EulerCell_Buck computes va = Vin * s_pri internally,
            so duty_cycle_mod must NOT multiply by Vin again.
    """
    t = np.linspace(0, Ts, round(Ts/dt), endpoint=False)
    s_pri = signal.square(2*np.pi/Ts*t, D0)
    vp = np.array(s_pri, dtype=np.float32).clip(0, 1)
    vp = np.tile(vp, (round(Tsim/Ts),))
    return vp

def get_inputs_buck(D0, Vin, dt, Tsim, Ts):
    """
        Generate switching waveform inputs for Buck converter.
        Analogous to get_inputs() for DAB converter.
        
        arguments:
            D0_list: list of duty cycles for each particle
            Vin: input voltage
            dt, Tsim, Ts: time parameters from pann_buck_vars
    """
    inputs = []
    for _D0 in D0:
        vp_ = duty_cycle_mod(_D0, Vin, dt, Tsim, Ts)
        _input = vp_[None, :, None]  # shape: (1, time_steps, 1)
        inputs.append(_input)
    return np.concatenate(inputs, axis=0)


def sync_buck(vp, Vin):
    """
        Synchronization for Buck converter.
        Find the rising edge of PWM signal.

        Works for both normalized PWM (0->1) and voltage-level PWM (0->Vin)
        by using a midpoint threshold of waveform levels.
    """
    if isinstance(vp, torch.Tensor):
        vp_arr = vp.detach().cpu().numpy()
    else:
        vp_arr = np.asarray(vp)

    idx = 0
    if vp_arr.size < 2:
        return idx

    threshold = (float(vp_arr.max()) + float(vp_arr.min())) / 2.0
    for i in range(vp_arr.shape[0] - 1):
        if (vp_arr[i] < threshold) and (vp_arr[i + 1] >= threshold):
            idx = i + 1
            break
    return idx


def transform_buck(input_, pred, Vin, Tslen_buck):
    """
        Perform synchronization for Buck converter waveforms.
        Analogous to transform() for DAB converter.
        
        Unlike DAB, Buck does NOT remove DC bias because:
        - iL DC component = load current (physically meaningful)
        - vo DC component = output voltage
    """
    if isinstance(input_, torch.Tensor):
        pred_o = torch.zeros(input_.shape[0], Tslen_buck,
                             pred.shape[-1]).to(input_.device)
        input_o = torch.zeros(input_.shape[0], Tslen_buck,
                              input_.shape[-1]).to(input_.device)
    elif isinstance(input_, np.ndarray):
        pred_o = np.zeros((input_.shape[0], Tslen_buck,
                           pred.shape[-1]), np.float32)
        input_o = np.zeros((input_.shape[0], Tslen_buck,
                            input_.shape[-1]), np.float32)

    for i in range(input_.shape[0]):
        vp = input_[i, :, 0]
        idx = sync_buck(vp, Vin)
        pred_o[i] = pred[i, idx:idx+Tslen_buck]
        input_o[i] = input_[i, idx:idx+Tslen_buck]
    return pred_o, input_o


def evaluate_buck(inputs, targets, model_pann_buck, 
                  Vin, Tslen_buck):
    """
        Evaluate PANN for Buck converter using PyTorch.
        
        Buck has 2 states: iL (inductor current) and vo (output voltage).
        Unlike DAB, DC bias is NOT removed.
    """
    model_pann_buck.eval()

    with torch.no_grad():
        if targets is None:
            state0 = torch.zeros((inputs.shape[0], 1, 2))  # 2 states: iL, vo
        else:
            state0 = targets[:, 0:1]
        pred = model_pann_buck.forward(inputs, state0)

        pred, inputs = transform_buck(inputs[:, -2*Tslen_buck:], 
                                      pred[:, -2*Tslen_buck:], 
                                      Vin, Tslen_buck)
        if targets is None:
            return pred, inputs
        test_loss = (targets[:, 1:]-pred).abs().mean().item()
        return pred, inputs, test_loss


def evaluate_buck_batched(inputs_1, Vin_val, Ro_val, dt, Lf_t, Cf_t, Tslen_buck, device):
    """
    Vectorized batch evaluation for Buck converter: simulate all N particles simultaneously.

    Instead of running the Euler cell N times sequentially, this function expands the
    shared input waveform to shape (N, T, 1) and unrolls the Euler equations with
    per-particle L and Co tensors — letting the GPU (or CPU) execute all particles in one pass.

    Parameters
    ----------
    inputs_1  : torch.Tensor (1, T, 1)  shared switching waveform (same D0 for all particles)
    Vin_val   : float                   input voltage
    Ro_val    : float                   load resistance  (Vref^2 / PL)
    dt        : float                   Euler time step
    Lf_t      : torch.Tensor (N,)       inductance values for each particle
    Cf_t      : torch.Tensor (N,)       capacitance values for each particle
    Tslen_buck: int                     samples per switching cycle to keep after sync
    device    : torch.device            target device (cuda or cpu)

    Returns
    -------
    pred_np   : np.ndarray (N, Tslen_buck, 2)   columns: [iL, vo]
    """
    N = Lf_t.shape[0]
    T = inputs_1.shape[1]

    inp = inputs_1.expand(N, -1, -1).to(device)   # (N, T, 1)
    Lf  = Lf_t.to(device)                          # (N,)
    Cf  = Cf_t.to(device)                          # (N,)

    iL = torch.zeros(N, device=device)
    vo = torch.zeros(N, device=device)

    outputs = []
    for t in range(T):
        s   = inp[:, t, 0]                              # (N,)
        va  = Vin_val * s                               # (N,)
        dcm = (s == 0) & (iL <= 0)
        va  = torch.where(dcm, vo, va)

        iL_next = torch.relu(iL + dt / Lf * (va - vo))
        vo_next = vo + dt / Cf * (iL - vo / Ro_val)    # uses OLD iL — matches EulerCell_Buck
        iL = iL_next
        vo = vo_next
        outputs.append(torch.stack([iL, vo], dim=1))   # (N, 2)

    pred_full = torch.stack(outputs, dim=1)             # (N, T, 2)

    # Sync + trim: all particles share the same input so sync_idx is computed once.
    last_inp  = inp[0, -2 * Tslen_buck:, 0].cpu()
    last_pred = pred_full[:, -2 * Tslen_buck:, :].cpu()
    sync_idx  = sync_buck(last_inp, Vin_val)
    pred_np   = last_pred[:, sync_idx: sync_idx + Tslen_buck, :].numpy()  # (N, Tslen_buck, 2)
    return pred_np
