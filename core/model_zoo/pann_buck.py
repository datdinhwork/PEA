"""
@author: Tiến Đạt (2026)
@based-on: PE-GPT (https://github.com/XinzeLee/PE-GPT) by Fanfan Lin, Xinze Li, et al.
@reference: PE-GPT: a New Paradigm for Power Electronics Design, DOI: 10.1109/TIE.2024.3454408
@license: GNU AGPLv3 (see LICENSE)
"""

import torch
import io
import os
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt

from torch.utils.data import DataLoader
from . import pann_train
from ..utils.pann_utils import evaluate
from .pann_net import PANN, EulerCell_Buck, WeightClamp




def train_data_buck():
    # Nếu chưa có trong session thì đọc từ file
    # Buck converter cần: s_pri (switching signal), iL (inductor current), vo (output voltage)
    if "s_buck" not in st.session_state:
        st.session_state.s_buck = np.loadtxt(
            "core/knowledge/train_data/s_buck.csv",
            skiprows=1,
            delimiter=","
        )

    if "iL_buck" not in st.session_state:
        st.session_state.iL_buck = np.loadtxt(
            "core/knowledge/train_data/iL_buck.csv",
            skiprows=1,
            delimiter=","
        )

    if "vo_buck" not in st.session_state:
        st.session_state.vo_buck = np.loadtxt(
            "core/knowledge/train_data/vo_buck.csv",
            skiprows=1,
            delimiter=","
        )

    # inputs: switching signal s_pri (1 input)
    inputs = st.session_state.s_buck.T[1:, :, None]

    # states: iL và vo (2 states)
    states = np.concatenate(
        (st.session_state.iL_buck.T[1:, :, None],
         st.session_state.vo_buck.T[1:, :, None]),
        axis=-1
    )

    return inputs, states

def train_buck():
    # training of the PANN model for Buck converter
    inputs, states = train_data_buck()
    
    # train-test-val split
    train_pct, test_pct = 0.1, 0.45 # train-test-val partition
    np.random.seed(888)
    idx = np.random.permutation(inputs.shape[0])
    train_inputs = inputs[idx[:round(train_pct * inputs.shape[0])]]
    test_inputs = inputs[idx[round(train_pct * inputs.shape[0]):
                             round((train_pct + test_pct) * inputs.shape[0])]]
    val_inputs = inputs[idx[round((train_pct + test_pct) * inputs.shape[0]):]]

    train_states = states[idx[:round(train_pct * inputs.shape[0])]]
    test_states = states[idx[round(train_pct * inputs.shape[0]):
                             round((train_pct + test_pct) * inputs.shape[0])]]
    val_states = states[idx[round((train_pct + test_pct) * inputs.shape[0]):]]
    
    # convert type to torch Tensor types
    train_inputs = torch.Tensor(train_inputs)
    test_inputs = torch.Tensor(test_inputs)
    val_inputs = torch.Tensor(val_inputs)
    train_states = torch.Tensor(train_states)
    test_states = torch.Tensor(test_states)
    val_states = torch.Tensor(val_states)
    
    # define data loader for training
    data_loader_train = DataLoader(
        dataset=pann_train.CustomDataset(train_states[:, :-1], train_inputs[:, 0:-1],
                                         train_states[:, 1:]),
        batch_size=10, shuffle=True, drop_last=False)
    
    test_data = (test_inputs, test_states) # specify the test data
    best_pann_states = pann_train.train(st.session_state.model_pann_buck, st.session_state.clamper_buck, 
                                 st.session_state.optimizer_pann_buck, data_loader_train, 
                                 test_data, convert_to_mean=False, epoch=50) # start training
    
    # update st.session_state
    scripted_EulerCell = torch.jit.script(EulerCell_Buck(Vin, dt, L, Co, Ro)) # initialize a new model
    best_pann = torch.jit.script(PANN(scripted_EulerCell))
    best_pann.load_state_dict(best_pann_states) # load the best states
    st.session_state.model_pann_buck = best_pann
    st.session_state.optimizer_pann_buck = init_optim_pann_buck(best_pann)


    # evaluate test and val datasets
    test_pred, test_inputs, test_loss = evaluate(test_inputs[:, 0:], test_states, 
                                                 best_pann, Vin, False) # Buck không cần scale Vin
    val_pred, val_inputs, val_loss = evaluate(val_inputs[:, 0:], val_states, 
                                              best_pann, Vin, False)
    
    selected_idx = 2
    fig, axes = plt.subplots(2, 1, figsize=(8, 6))
    
    # Plot iL (inductor current)
    axes[0].plot(val_pred[selected_idx, :, 0].detach().numpy(), label='Predicted iL')
    axes[0].plot(val_states[selected_idx, 1:, 0].detach().numpy(), label='Experimental iL')
    axes[0].set_ylabel('iL (A)')
    axes[0].legend()
    
    # Plot vo (output voltage)
    axes[1].plot(val_pred[selected_idx, :, 1].detach().numpy(), label='Predicted vo')
    axes[1].plot(val_states[selected_idx, 1:, 1].detach().numpy(), label='Experimental vo')
    axes[1].set_ylabel('vo (V)')
    axes[1].legend()
    
    plt.tight_layout()
    plt.show()
    
    # save the file and transmit through io
    buf = io.BytesIO()
    plt.savefig(buf, format='png')
    buf.seek(0)

    # return the buffer for plots
    return buf, test_loss, val_loss


def init_optim_pann_buck(model_pann):
    param_list = ['cell.L']
    params = list(filter(lambda kv: kv[0] in param_list, model_pann.named_parameters()))
    base_params = list(filter(lambda kv: kv[0] not in param_list, model_pann.named_parameters()))

    # define the optimizer of the PANN model
    optimizer_pann = torch.optim.Adam([{"params": [param[1] for param in params], "lr":5e-6},
                                       {"params": [base_param[1] for base_param in base_params]}], lr=1e-1)
    return optimizer_pann




################################################################################
from .pann_buck_vars import dt, Vin, L, Co, Ro


# Below uses pytorch and reveal all PANN codes
# define the PANN model for modeling Buck converters in time domain
scripted_EulerCell = torch.jit.script(EulerCell_Buck(Vin, dt, L, Co, Ro))
model_pann_buck = torch.jit.script(PANN(scripted_EulerCell))


optimizer_pann_buck = init_optim_pann_buck(model_pann_buck)

clamper_buck = WeightClamp(['cell.Vin', 'cell.L', 'cell.Co', 'cell.Ro'],
                           [(10, 100), (10e-6, 500e-6), (100e-6, 2000e-6), (1, 100)]) # clamp the weights of PA-RNN
    
# store these variables into st.session_state
st.session_state["model_pann_buck"] = model_pann_buck
st.session_state["optimizer_pann_buck"] = optimizer_pann_buck
st.session_state["clamper_buck"] = clamper_buck
