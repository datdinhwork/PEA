# -*- coding: utf-8 -*-
"""
@reference: PE-GPT: a New Paradigm for Power Electronics Design, by Fanfan Lin, Xinze Li, et al.
@code-author: Xinze Li, Fanfan Lin, Weihao Lei
@modified-by: Tiến Đạt (2026), based on the original PE-GPT code
@github: https://github.com/XinzeLee/PE-GPT

@reference:
    Following references are related to power electronics GPT (PE-GPT)
    1: PE-GPT: a New Paradigm for Power Electronics Design
        Authors: Fanfan Lin, Xinze Li (corresponding), Weihao Lei, Juan J. Rodriguez-Andina, Josep M. Guerrero, Changyun Wen, Xin Zhang, and Hao Ma
        Paper DOI: 10.1109/TIE.2024.3454408
"""

import numpy as np
import matplotlib.pyplot as plt

from io import BytesIO
from ..optim.star_metric import locate




def plot_modulation(inputs, pred, Vin, 
                    Vref, PL, modulation):
    """
        plot the waveforms of the selected modulation with designed parameters
    """
    
    fig, ax1 = plt.subplots(figsize=(9, 6))
    ax2 = ax1.twinx() # dual axis
    ax1.plot(inputs[0, :, 0], label='Vp (V)', color='r')
    ax1.plot(inputs[0, :, 1], label='Vs (V)', color='g')
    index_p = locate(inputs[0, :, 0], Vin)
    index_s = locate(inputs[0, :, 1], Vref)
    ax1.scatter(index_p, inputs[0, index_p, 0])
    ax1.scatter(index_s, inputs[0, index_s, 1])
    
    ax2.plot(pred[0, :, 0], label='IL (A)', color='b')
    ax1.legend(loc='upper left')
    ax2.legend(loc='upper right')
    plt.title(f"{modulation}:Uin={Vin:.0f} V, Uo={Vref:.0f} V, PL={PL:.0f} W")
    #plt.show()
    
    buf = BytesIO()
    fig.savefig(buf, format='png')
    # Important: close the figure to prevent memory leakage
    plt.close(fig)
    # move the buffer pointer to the beginning
    buf.seek(0)

    # return the buffer
    return buf


def plot_buck(pred, Vin, Vref, PL, fs, n_cycles=7):
    """
        Plot Buck converter waveforms iL and vo for the optimized operating point.
        The current Buck objective returns one synchronized steady-state cycle,
        so we repeat that cycle to visualize multiple cycles.
    """
    n_samples_cycle = pred.shape[1]
    n_cycles = max(1, int(n_cycles))

    iL_cycle = pred[0, :, 0]
    vo_cycle = pred[0, :, 1]
    iL_plot = np.tile(iL_cycle, n_cycles)
    vo_plot = np.tile(vo_cycle, n_cycles)
    n_plot = iL_plot.shape[0]

    if fs > 0 and n_samples_cycle > 0:
        dt = 1.0 / fs / n_samples_cycle
        t_axis = np.arange(n_plot) * dt * 1e6
        x_label = "Time (us)"
    else:
        t_axis = np.arange(n_plot)
        x_label = "Sample"

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    ax1.plot(t_axis, iL_plot, label='iL', color='tab:blue')
    ax1.set_ylabel('Inductor Current iL (A)')
    ax1.grid(alpha=0.25)
    ax1.legend(loc='upper right')

    ax2.plot(t_axis, vo_plot, label='Vc', color='tab:orange')
    ax2.set_ylabel('Capacitance Voltage Vc (V)')
    ax2.set_xlabel(x_label)
    ax2.grid(alpha=0.25)
    ax2.legend(loc='upper right')

    fig.suptitle(
        f"Uin={Vin:.0f} V, Uo={Vref:.0f} V, PL={PL:.0f} W"
    )
    fig.tight_layout()

    buf = BytesIO()
    fig.savefig(buf, format='png')
    plt.close(fig)
    buf.seek(0)
    return buf



