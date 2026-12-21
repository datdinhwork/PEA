"""
@functionality
    Mainly used for your custom design workflow.
    The design stages are defined in each individual function, 
    and another LLM agent is used to classify stage.
    Main hub to build GUI, LLM, interact with model zoo, simulation validation.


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

import re
import numpy as np
import streamlit as st

from ..simulation import load_plecs
from ..llm import custom_responses
from ..optim import optimizers
from ..optim.star_metric_buck import cal_harmonic_components
from ..llm.llm import get_msg_history
from ..model_zoo.pann_dab import train_dab
from ..utils.math_equations import equations_buck, cal_buck_equations

from llama_index.core.tools import FunctionTool
from llama_index.agent.openai import OpenAIAgent
from llama_index.llms.openai import OpenAI




# Task Indicators
# Task-0: Initialize the design process and provide guidance to users

# Khởi tạo quy trình thiết kế và cung cấp hướng dẫn các bước thiết kế cho người dùng
def init_design_():
    """
        Main purpose: Initialize the design process and provide general guidance on design steps to users.
        Usage: Call this when the user expresses a general intent to design (e.g. "I want to design", "can you help me design", "how do I design") WITHOUT providing any numerical specifications or values.
        Do NOT call this if the user already provides numbers such as voltages, power, ripple, or frequency.
    """
    return "Task 0" # just an indicator

def init_design(chat_engine, prompt, messages_history):
    """
        Executables of Task 0
    """
    with st.spinner("Thinking..."):
        response = chat_engine.chat(prompt, messages_history) # AGENT 1 for modulation recommendation
        st.write(response.response) # write the response into the GUI display
        return response.response


# Task Indicators
# Task-1: Understand user's requirements and Recommend modulation

# Khi người dùng hỏi về hiệu suất, dòng điện thấp nhất...
# Bắt chọn 1 trong 5 chiến lược SPS, DPS, EPS, TPS, 5DOF
# Hàm này dùng 2 lần gọi AI:
# 1 lần để phân tích,
# 1 lần để ra quyết định có kiểm soát,
# rồi lưu kết quả vào state cho hệ thống dùng tiếp.
def recommend_modulation_():
    """
        Main purpose: Understand user's requirements and recommend suitable modulation strategies.
                      The performances can be efficiency, power loss, current stress, soft switching, easy implementation, etc.
                      Pay attention: If the user mentions any modulation performances or objectives, this function should be called!!!
        Usage: User can modify their requirements anytime during the interactions with PA 
    """
    return "Task 1" # just an indicator

def recommend_modulation(chat_engine, prompt, messages_history):
    """
        Executables of Task 1
    """
    
    with st.spinner("Thinking..."):
        response = chat_engine.chat(prompt, messages_history) # AGENT 1 for modulation recommendation
        st.write(response.response)
        
        modulation_methods = ["SPS", "DPS", "EPS", "TPS", "5DOF"]
        prompt = f"""Based on your response quoted in '' below, which strategy in 
        the list {modulation_methods} do you recommend? 
        Attention: Only output the recommended strategy from the list, nothing else!!!
        """.replace("\n", "")+f"'{response.response}'"
        # ↑ f-string = string có thể chèn biến
        # ↑ {modulation_methods} = ['SPS', 'DPS', 'EPS', 'TPS', '5DOF']
        # ↑ "nothing else!!!" = Buộc LLM chỉ trả lời 1 chiến lược
        response2 = chat_engine.chat(prompt) # AGENT 1 for modulation recommendation
        
        recommended_mod = "TPS"
        # capture the recommended modulation and its location
        # ↑ Giá trị mặc định là TPS

        for method in modulation_methods:
        # ↑ Vòng lặp qua 5 chiến lược
        # ↑ method = "SPS", sau đó "DPS", "EPS", "TPS", "5DOF"    
            index = response2.response.lower().find(method.lower()) #viết hoa hay ko đều dc
            # index = response2.response.find(method)
            # ↑ Tìm vị trí của method trong response2
            if index != -1:
                recommended_mod = method
                break
        
        # set st.session_state.M if a recommendation has been given
        st.session_state.M = recommended_mod
        # Lưu vào bộ nhớ tạm thời của Streamlit để xài ở Task 2
        
        messages = [{"role": "assistant", "content": response.response},]
        # ↑ Tạo danh sách chứa 1 message
        # ↑ role = "assistant" → Đây là phản hồi của AI
        # ↑ content = response.response → Phân tích từ LLM lần 1
        # Vì response2.response chỉ là "TPS" - không có thông tin chi tiết. 
        # Phần chi tiết là response.response - đó mới là thứ người dùng cần thấy.
    return messages
    # ↑ Trả về danh sách messages
    # ↑ Danh sách này sẽ được thêm vào chat history


# Task Indicators
# Task-2: Evaluate the waveforms and various converter performances by interacting with Model Zoo 
# given the operating conditions specified by users
# Người dùng chỉ định Uin, Uo, P (điều kiện cụ thể)
# Tối ưu
def evaluate_dab_():
    """
        Main purpose: Evaluate the waveforms and various converter performances given the operating conditions specified by users
        Usage: Apply after user has provided the converter operating conditions, including input voltage Uin, output voltage Uo, power level PL
        Pay attention: If the user specifies the operating conditions (like input and output voltages, and power values), this function should be called!!!
    """
    return "Task 2" # just an indicator

def evaluate_dab(chat_engine, prompt, messages_history):
    """
        Executables of Task 2
    """
    re_specs = re.compile(r".*\[\D*(\d+)\D*\,\D*(\d+)\D*\,\D*(\d+)\D*\]")
    # ↑ Tìm kiếm thông số dc yêu cầu
    with st.spinner("Thinking..."):
        prompt = prompt+"\n Please be really careful about the response format for this request!!!! In the form of [Uin, Uo, PL]!!!"
        response = chat_engine.chat(prompt, messages_history)
        
        matched = re_specs.findall(response.response)
        # ↑ findall() tìm tất cả pattern trong response
        # ↑ matched = [('100', '200', '500'), ...]

        if len(matched):
        # ↑ Kiểm tra có tìm thấy không
            st.session_state.Uin, st.session_state.Uo, \
                st.session_state.P = map(float, matched[0])
            #     ↑ map(float, ...) chuyển từ string thành float
            #     ↑ Lưu vào session state
        
        Uins, Uos = [st.session_state.Uin]*2, [st.session_state.Uo]*2
        # ↑ [x]*2 = [x, x]
        # Uins = [100.0, 100.0]
        # Uos  = [200.0, 200.0]
        Ps = [st.session_state.P, st.session_state.P]
        # ↑ Ps = [500.0, 500.0]
        Ms = [st.session_state.M, "SPS"]
        # ↑ M = Chiến lược gợi ý (từ Task 1)
        # Ví dụ: M = "TPS"
        # Ms = ["TPS", "SPS"]
        # ↑ So sánh chiến lược gợi ý với SPS chuẩn
        messages = []
        
        # Vòng lặp tính toán cho từng bộ thông số (2 chiến lược)
        for Uin, Uo, P, M in zip(Uins, Uos, Ps, Ms):
            # ↓ Ghép lại:
            #(100.0, 200.0, 500.0, "TPS"),  ← Lần 1
            #(100.0, 200.0, 500.0, "SPS")   ← Lần 2

            *performances, plot, updated_M = optimizers.optimize_mod_dab(Uin, Uo, P, M)
            # ↑ Gọi hàm tối ưu từ optimizers
            # ↑ Trả về nhiều giá trị nên dùng dấu *trc performances

            if M == st.session_state.M:
                st.session_state["pos"] = performances[-1][1:] # get the optimized modulation parameters
                # performances[-1][1:] chứa các tham số điều chế đã tối ưu (duty cycle, phase shift...)
            response = custom_responses.response(performances, updated_M)
            # ↑ Gọi hàm tạo text từ kết quả tối ưu, thành dạng string
            # Input: performances (hiệu suất), updated_M (chiến lược)
            # Output: response = text phân tích (ví dụ: "Dòng tối đa: 45A, Hiệu suất: 94%")
            
            st.write(response)
            st.image(plot)
            messages.append({"role": "assistant", 
                             "content": response,
                             "images": [plot]})
            # Do ở đây có 2 chiến lược nên dùng append để lưa trữ từng phản hồi vào messages rỗng
            # Nếu ko có append thì messages sẽ bị ghi đè, chỉ còn lại phản hồi cuối cùng
    return messages

# Task Indicators
# Task-1_2: Task 1 + Task 2
def evaluate_dab_sum_():
    """
        Main purpose: Evaluate the waveforms and various converter performances given the operating conditions and modulation specified by users
        Usage: Apply after user has provided the converter operating conditions, including input voltage Uin, output voltage Uo, power level PL and one of 5 modulations SPS,EPS,DPS,TPS,5DOF
        Pay attention: If the user specifies the operating conditions (like input and output voltages, and power values) and one of 5 modulations SPS,EPS,DPS,TPS,5DOF, this function should be called!!!
    """
    return "Task 1_2" # just an indicator
def evaluate_dab_sum(chat_engine, prompt, messages_history):
    """
        Executables of Task 1_2
    """
    re_specs = re.compile(r".*\[(\w+)\D*\,\D*([\d.]+)\D*\,\D*([\d.]+)\D*\,\D*([\d.]+)\D*\]")
    with st.spinner("Thinking..."):
        prompt = prompt+"\n Please be really careful about the response format for this request!!!! In the form of [modulation,Uin, Uo, PL]!!!"
        response = chat_engine.chat(prompt, messages_history)
        
        matched = re_specs.findall(response.response)

        if len(matched):
        # ↑ Kiểm tra có tìm thấy không
            mod_str, uin_str, uo_str, p_str = matched[0]
            st.session_state.M = mod_str.upper()  # chuẩn hóa về chữ hoa để khớp với optimizer
            st.session_state.Uin, st.session_state.Uo, \
                st.session_state.P = float(uin_str), float(uo_str), float(p_str)

        Uins, Uos = [st.session_state.Uin]*2, [st.session_state.Uo]*2
        Ps = [st.session_state.P, st.session_state.P]
        Ms = [st.session_state.M, "SPS"]
        messages = []
        
        # Vòng lặp tính toán cho từng bộ thông số (2 chiến lược)
        for Uin, Uo, P, M in zip(Uins, Uos, Ps, Ms):
            # ↓ Ghép lại:
            #(100.0, 200.0, 500.0, "TPS"),  ← Lần 1
            #(100.0, 200.0, 500.0, "SPS")   ← Lần 2

            *performances, plot, updated_M = optimizers.optimize_mod_dab(Uin, Uo, P, M)
            # ↑ Gọi hàm tối ưu từ optimizers
            # ↑ Trả về nhiều giá trị nên dùng dấu *trc performances

            if M == st.session_state.M:
                st.session_state["pos"] = performances[-1][1:] # get the optimized modulation parameters
                # performances[-1][1:] chứa các tham số điều chế đã tối ưu (duty cycle, phase shift...)
            response = custom_responses.response(performances, updated_M)  
            st.write(response)
            st.image(plot)
            messages.append({"role": "assistant", 
                             "content": response,
                             "images": [plot]})
            # Do ở đây có 2 chiến lược nên dùng append để lưa trữ từng phản hồi vào messages rỗng
            # Nếu ko có append thì messages sẽ bị ghi đè, chỉ còn lại phản hồi cuối cùng
    return messages

# Task Indicators
# Task-3: Verify the designed modulation in commercial simulation tools
# Mô phỏng trong PLECS
def simulation_verification_():
    """
        Main purpose: Open the integrated simulation models and conduct simulation to validate the designed modulation for DAB converter
        Usage: User can choose to conduct simulation after the modulation strategy has been designed
        Attention: When user want to simulate or verify the design of DAB converter in PLECS, please call this function
    """
    return "Task 3" # just an indicator

def simulation_verification():
    """
        Executables of Task 3
    """
    with st.spinner("Waiting... PLECS is starting up..."):
        load_plecs.dab_plecs(st.session_state.M, st.session_state.Uin, st.session_state.Uo, 
                             st.session_state.P, *st.session_state.pos)
        # Lấy st.session.state.M từ Task 1
        # Lấy st.session.state.Uin, Uo, P từ Task 2
        # Lấy st.session.state.pos từ Task 2 (tham số điều chế tối ưu)
        reply = "The PLECS simulation is running... Complete! " \
        "You can now verify if the design is reasonable by observing the simulation waveforms."
        st.write(reply)
        messages = [{"role": "assistant", "content": reply}]
    return messages


# Task Indicators
# Task-4: Introduction to PEA
def pea_introduction_():
    """
        Main purpose: Understand user's requirements and recommend suitable modulation strategies. Give some 
        Usage: User can modify their requirements anytime during the interactions with PEA 
    """
    return "Task 4" # just an indicator

def pea_introduction(chat_engine, prompt):
    """
        Executables of Task 4
    """
    with st.spinner("Thinking..."):
        response = chat_engine.chat(prompt) # AGENT 2 for brief introduction to PEA
        st.write(response.response)
        messages = [{"role": "assistant", "content": response.response},]
    return messages


# Task Indicators
# Task-5: Fine-tune/train the PANN model
# Người dùng upload dữ liệu và muốn huấn luyện lại mô hình
def train_pann_():
    """
        Main purpose: Train or fine-tune the PANN models in model zoo
        Usage: After all the datasets are provided, the PANN model will be trained or fine-tuned
        Note: Do NOT call this if users only require for guidance or instruction or information
    """
    return "Task 5" # just an indicator

def train_pann():
    """
        Executables of Task 5
    """
    try:
        with st.spinner("Training... Please wait..."):
            plot, test_loss, val_loss = train_dab()
            # val_loss: sai số trên dữ liệu kiểm tra thử
            # test_loss: sai trên dữ liệu đánh giá cuối cùng
            reply= """Retraining is done. The mean absolute errors on test and val 
            datasets are {:.3f} and {:.3f}, respectively. The predicted waveform and 
            experimental waveform are shown below.""".replace('\n', '').format(test_loss,val_loss)
            st.write(reply)
            st.image(plot)
            messages = [{"role": "assistant", "content": reply,"images": [plot]}]
    except Exception as e:
        reply = f"The following error occurs during training. {e}"
        st.write(reply)
        messages = [{"role": "assistant", "content": reply},]
    return messages

# Task Indicators
# Task-6: Calculate optimal Lf and Cf for Buck converter
def evaluate_buck_():
    """
    Main purpose: Calculate the optimal filter inductor (Lr) and filter capacitor (Cf) for a Buck converter.
    Usage: ONLY call this when the user's message explicitly contains ALL SIX numerical values: ΔVout (output voltage ripple), ΔiL (inductor current ripple), Uin (input voltage), Uo (output voltage), PL (power), and fs (switching frequency).
    Do NOT call this if any of the six values is missing or if the user is only asking for guidance without numbers.
    """ 
    return "Task 6"

def evaluate_buck(chat_engine, prompt, messages_history):
    # Regex với 6 capture groups cho: ΔVout, ΔiL, Uin, Uo, PL, fs
    re_specs = re.compile(r".*\[\D*([\d.]+)\D*\,\D*([\d.]+)\D*\,\D*([\d.]+)\D*\,\D*([\d.]+)\D*\,\D*([\d.]+)\D*\,\D*([\d.]+)\D*\]")
    # ↑ Dùng [\d.]+ thay vì \d+ để hỗ trợ số thập phân (vd: 0.5, 1.2)
    with st.spinner("Thinking..."):
        prompt = prompt + "\n Please be really careful about the response format for this request!!!! In the form of [ΔVout, ΔiL, Uin, Uo, PL, fs]!!!"
        response = chat_engine.chat(prompt, messages_history)
        
        matched = re_specs.findall(response.response)
        # ↑ matched = [('0.5', '1.2', '48', '12', '100', '100000'), ...]

        if len(matched):
        # ↑ Kiểm tra có tìm thấy không
            (st.session_state.Vout_ripple, st.session_state.iL_ripple,
             st.session_state.Uin, st.session_state.Uo,
             st.session_state.P, st.session_state.fs) = map(float, matched[0])
            #     ↑ Lưu 6 thông số vào session state
        else:
            reply = "I could not extract Buck specifications in the required format [ΔVout, ΔiL, Uin, Uo, PL, fs]. Please provide them again."
            st.write(reply)
            messages = [{"role": "assistant", "content": reply}]
            return messages
        
        prompt_lower = prompt.lower()

        # Lấy giá trị từ session state
        Uin = st.session_state.Uin           # Điện áp đầu vào (V)
        Uo = st.session_state.Uo             # Điện áp đầu ra (V)
        P = st.session_state.P               # Công suất (W)
        fs_raw = st.session_state.fs
        # Heuristic: users often provide fs in kHz (e.g., 50), so auto-convert when unit is ambiguous.
        if fs_raw <= 1e3:
            fs = fs_raw * 1e3
            fs_display = f"{fs_raw:.2f} kHz (auto)"
        else:
            fs = fs_raw
            fs_display = f"{fs:.2f} Hz"

        # Persist normalized fs (Hz) so subsequent PLECS simulation uses the same unit.
        st.session_state.fs_hz = fs

        Vout_ripple = st.session_state.Vout_ripple   # Ripple điện áp đầu ra (%)
        iL_ripple = st.session_state.iL_ripple      # Ripple dòng cuộn cảm (%)

        buck_mode = "accurate" if any(k in prompt_lower for k in ["accurate", "precision", "precise", "chinh xac", "chính xác"]) else "fast"

        ipp, P_pred, Vout_ripple_pred, iL_ripple_pred, P_required, pos, plot = \
            optimizers.optimize_mod_buck(Uin, Uo, P, fs, Vout_ripple, iL_ripple, mode=buck_mode)
        # ↑ Buck optimizer trả về các metrics và bộ tham số [Lf, Cf]

        st.session_state["pos"] = pos
        Lr_uH = pos[0] * 1e6
        Cf_uF = pos[1] * 1e6
        st.session_state["iL_ripple_pred"] = iL_ripple_pred  
        st.session_state["Vout_ripple_pred"] = Vout_ripple_pred
        st.session_state["P_pred"] = P_pred
        st.session_state["ipp_pred"] = ipp
        reply = (
            "Buck filter design is completed. "
            f"For Uin={Uin:.2f} V, Uo={Uo:.2f} V, PL={P_required:.2f} W, fs={fs_display}, "
            f"with ripple constraints ΔVout={Vout_ripple:.2f} % and ΔiL={iL_ripple:.2f} %, "
            f"the optimized values are Lr={Lr_uH:.2f} uH and Cf={Cf_uF:.2f} uF. "
            f"Estimated current stress (ipp) is {ipp:.3f} A, predicted output ripple is "
            f"{Vout_ripple_pred:.2f} %, predicted inductor ripple is {iL_ripple_pred:.2f} %, "
            f"and predicted output power is {P_pred:.2f} W."
        )

        st.write(reply)
        st.image(plot)
        messages = [{"role": "assistant", "content": reply, "images": [plot]}]
         
    return messages

def simulation_verification_buck_():
    """
        Main purpose: Open the integrated simulation models and conduct simulation to validate the output LC filter for Buck converter
        Usage: User can choose to conduct simulation after calculating Lr and Cf
        Attention: If user want to simulate/verify the Buck converter in PLECS, please run this task!!!
    """
    return "Task 7" # just an indicator

def simulation_verification_buck():
    """
        Executables of Task 7
    """
    from ..model_zoo.pann_buck_vars import fs
    with st.spinner("Waiting... PLECS is starting up..."):
        load_plecs.buck_plecs(st.session_state.Uin, st.session_state.Uo, 
                             st.session_state.P, fs, *st.session_state.pos)
        reply = "The PLECS simulation is running... Complete! You can now verify if the design is reasonable by observing the simulation waveforms."
        st.write(reply)
        messages = [{"role": "assistant", "content": reply}]
    return messages

def harmonic_components_buck_():
    """
    Main purpose: Calculate the harmonic components of the inductor current and the capacitor voltage
    Attention: When user ask you to analyse the harmonic components of the inductor current and the capacitor voltage, please call this function!!!
    """
    return "Task 8"

def harmonic_components():
    """
        Executables of Task 8
    """
    from ..model_zoo.pann_buck_vars import fs
    with st.spinner("Thinking..."):
        iL_hmn_1, iL_hmn_2, iL_hmn_3, iL_hmn_4 = 0.0, 0.0, 0.0, 0.0
        Vout_hmn_1, Vout_hmn_2, Vout_hmn_3, Vout_hmn_4 = 0.0, 0.0, 0.0, 0.0
        harmonic_pairs = []

        iL = st.session_state.P / st.session_state.Uo
        iL_ripple_hmn = st.session_state.iL_ripple / 100 * iL

        for n in range(1, 5):
            iL_hmn, Vout_hmn = cal_harmonic_components(st.session_state.Uin, st.session_state.Uo,
                                                       st.session_state.P, fs,
                                                       st.session_state.pos[1], iL_ripple_hmn, n)
            harmonic_pairs.append((iL_hmn, Vout_hmn))

        iL_hmn_1, Vout_hmn_1 = harmonic_pairs[0]
        iL_hmn_2, Vout_hmn_2 = harmonic_pairs[1]
        iL_hmn_3, Vout_hmn_3 = harmonic_pairs[2]
        iL_hmn_4, Vout_hmn_4 = harmonic_pairs[3]

        reply = (
            f"The harmonics of inductor current are {iL:.1f} A (DC), {iL_hmn_1:.3f} A (1st), "
            f"{iL_hmn_2:4f} A (2nd), {iL_hmn_3:.5f} A (3rd)... The harmonic of capacitor voltage are {st.session_state.Uo:.1f} V (DC), "
            f"{Vout_hmn_1:.3f} V (1st), {Vout_hmn_2:.4f} V (2nd), {Vout_hmn_3:.5f} V (3rd)..."
        )
        st.write(reply)
        messages = [{"role": "assistant", "content": reply}]
    return messages


# Task Indicators
# Task-9: Show Buck design equations
def equations_buck_():
    """
    Main purpose: Display Buck converter design equations on screen.
    Attention: If user asks for Buck equations/formulas, call this function.
    """
    return "Task 9"

def equations_buck_task():
    """
        Executables of Task 9
    """
    with st.spinner("Thinking..."):
        reply = "Here are some equations used to calculate the circuit parameters of the Buck converter."
        st.write(reply)
        equations_buck()
        messages = [{"role": "assistant", "content": reply}]
    return messages


def cal_buck_():
    """
    Main purpose: When user don't want to use PSO and PANN to calculate L and C of Buck converter
    but they want to use formula to calculate L and C, please call this function
    """
    return "Task 10"
def cal_buck():
    """
        Executables of Task 10
    """
    from ..model_zoo.pann_buck_vars import fs
    with st.spinner("Thinking...:"):
        ipp, Lr, Cf = cal_buck_equations(st.session_state.Uin, st.session_state.Uo,
                                     st.session_state.P, fs, 
                                     st.session_state.Vout_ripple, st.session_state.iL_ripple)
        reply = (
        f"With the conditions are Uin = {st.session_state.Uin:.2f} V, Uo = {st.session_state.Uo:.2f} V, PL = {st.session_state.P:.2f} W, fs={fs:.2f} Hz, "
        f"ripple constraints ΔVout={st.session_state.Vout_ripple:.2f} % and ΔiL={st.session_state.iL_ripple:.2f} %, "
        f"by using the formula, the current stress (ipp) is {ipp:.2f} A, "
        f"the inductor value Lr = {Lr*1e6:.2f} µH, and the capacitor value Cf = {Cf*1e6:.2f} µF"
        )
        st.write(reply)
        messages = [{"role": "assistant", "content": reply}]
    return messages



# Task Indicators
# Other tasks to be defined
# Mấy nhiệm vụ ko liên quan, dùng OpenAI client xử lí
def other_tasks_(*args, **kwargs):
    """
        Main purpose: Perform all other tasks through a general LLM
        Usage: If tasks not defined in all the above tasks, use a general LLM
    """
    return None # just an indicator

def other_tasks(client):
    """
        Executables of Other Tasks
    """
    with st.spinner("Loading..."):
        st.write("Entering the last block")
        response = client.chat.completions.create(
            model=st.session_state["openai_model"],
            messages=[
                {"role": "system", "content": """You are now an expert in the power electronics industry, 
                                             and you are proficient in optimal design of buck converter. Please answer the questions 
                                             in a warm, positive and friendly manner. Keep your answer less than 150 words! Make sure 
                                             your answers are professional and accurate -- don't hallucinate."""},
                *[{"role": msg["role"], "content": msg["content"]} 
                  for msg in st.session_state.messages] # provide all historical chat messages
                    ], stream=False,)
        st.write(response.choices[0].message.content) # get the first choice
        messages = [{"role": "assistant", "content": response.choices[0].message.content}]
        return messages


# Task Indicators
# Your customized tasks to be defined
def custom_tasks_():
    """
        Your customized tasks can be defined here.
        Please follow the template above.
    """
    pass

def custom_tasks():
    pass


# Gọi hàm xử lí phù hợp
def design_flow(agents, general_client, FlexRes=True):
    """
        This is your customized design workflow
    """
    
    chat_engine0, chat_engine1, chat_engine2, chat_engine3, agent_intent = agents
    
    # User textual input block for queries
    # Lắng nghe yêu cầu từ người dùng
    if prompt := st.chat_input("Your request:"):  # Prompt of user inputs and save to chat history
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        # Nhận và hiển thị yêu cầu từ người dùng trong GUI phía người dùng

        # save the historical messages into a list, to ensure that PE-GPT knows the chat history (LLM is memoryless in nature)
        messages_history = get_msg_history()
        # messages_history = [] # if no historical messages are used
        
        
        # The LLM agents are responsible for the following defined design tasks
        # Bắt đầu trả lời phía AI
        with st.chat_message("assistant"):
            
            has_numbers = bool(re.search(r'\d', prompt))
            number_hint = (
                " CRITICAL RULE: The user's request contains NO numerical values, "
                "so do NOT call any calculation or optimization function (such as evaluate_buck_, evaluate_dab_, cal_buck_, etc.). "
                "If the user is only asking for help, guidance, or expressing intent to design without providing numbers, call init_design_ instead."
                if not has_numbers else ""
            )
            response = agent_intent.chat((
                f"Please call the corresponding function based the user's Request given in square brackets '[]'. "
                f"Listen Carefully!! Only ONE function closest to the function descriptions should be called!!!!"
                f"{number_hint} "
                f"User's Request: [{prompt}]"
            ))
                                         # +"\n\nThe detailed function descriptions are defined below."
                                         # +"\n".join([description_task0, description_task1, description_task2,
                                         #             description_task3, description_task4, description_other_tasks])
            
            #Ktra xem có Task nào được gọi ko
            if len(response.sources) >= 1: # if any function has been triggered
                if None in [item.raw_output for item in response.sources]: messages = other_tasks(general_client)
                else:
                    task = response.sources[0].raw_output # conduct the first matched task
                    
                    args = ()
                    if task == "Task 0":
                        kwargs = {"chat_engine": chat_engine1, "prompt": prompt, 
                                  "messages_history": messages_history}
                        response_pe = init_design(*args, **kwargs)
                        messages = [{"role": "assistant", "content": response_pe},]
                        
                    elif task == "Task 1":
                        kwargs = {"chat_engine": chat_engine1, "prompt": prompt, 
                                  "messages_history": messages_history}
                        messages = recommend_modulation(*args, **kwargs)
                        
                    elif task == "Task 2":
                        #Chuẩn bị tham số
                        kwargs = {"chat_engine": chat_engine0, "prompt": prompt, 
                                  "messages_history": messages_history}
                        messages = evaluate_dab(*args, **kwargs) # these messages are predefined
                        # FlexRes: 2nd LLM call để viết lại kết quả chi tiết hơn
                        if FlexRes:
                            prompt = """Attention!!! Now I have evaluated the current stress and soft switching
                            performances of the recommended modulation and the conventional SPS strategy, as the contents 
                            shown below. Please refer to your expertise for DAB modulations, completely rewrite the 
                            contents and provide more power electronics insights.""".replace("\n", "") + "\n" +\
                                "'"+"\n".join(item["content"] for item in messages)+"'"
                            response = chat_engine0.chat(prompt, messages_history)
                            st.write(response.response)
                            messages.append({"role": "assistant", "content": response.response})
                    
                    elif task == "Task 1_2":
                        #Chuẩn bị tham số
                        kwargs = {"chat_engine": chat_engine3, "prompt": prompt, 
                                  "messages_history": messages_history}
                        messages = evaluate_dab_sum(*args, **kwargs) # these messages are predefined
                        
                    elif task == "Task 3":
                        kwargs = {}
                        messages = simulation_verification(*args, **kwargs)
                        
                    elif task == "Task 4":
                        kwargs = {"chat_engine": chat_engine2, "prompt": prompt}
                        messages = pea_introduction(*args, **kwargs)
                        
                    elif task == "Task 5":
                        kwargs = {}
                        messages = train_pann(*args, **kwargs)

                    elif task == "Task 6":
                        kwargs = {"chat_engine": chat_engine0, "prompt": prompt,
                                  "messages_history": messages_history}
                        messages = evaluate_buck(*args, **kwargs)
                    
                    elif task == "Task 7":
                        kwargs = {}
                        messages = simulation_verification_buck(*args, **kwargs)

                    elif task == "Task 8":
                        kwargs = {}
                        messages = harmonic_components(*args, **kwargs)

                    elif task == "Task 9":
                        kwargs = {}
                        messages = equations_buck_task(*args, **kwargs)

                    elif task == "Task 10":
                        kwargs = {}
                        messages = cal_buck(*args, **kwargs)

                    
            else: # no function has been triggered
                messages = other_tasks(general_client)

        # Lưu lại lịch sử trò chuyện            
        for msg in messages:
            st.session_state.messages.append(msg) # Append the response to the message history


# Hàm tạo ra một LLM agent để tự động phân loại nhiệm vụ
# Xác định task 0,1,2,3,4,5 hoặc other tasks
# Hàm này không nhận tham số - chỉ chạy 1 lần khi khởi động ứng dụng
def task_agent():
    """
        Define an LLM agent to judge and keep track of the design stage/task
    """
    
    init_design_tool = FunctionTool.from_defaults(fn=init_design_)
    recommend_modulation_tool = FunctionTool.from_defaults(fn=recommend_modulation_)
    evalualte_dab_tool = FunctionTool.from_defaults(fn=evaluate_dab_)
    evalualte_dab_sum_tool = FunctionTool.from_defaults(fn=evaluate_dab_sum_)
    simulation_verification_tool = FunctionTool.from_defaults(fn=simulation_verification_)
    pea_introduction_tool = FunctionTool.from_defaults(fn=pea_introduction_)
    train_pann_tool = FunctionTool.from_defaults(fn=train_pann_)
    evaluate_buck_tool = FunctionTool.from_defaults(fn=evaluate_buck_)
    simulation_verification_buck_tool = FunctionTool.from_defaults(fn=simulation_verification_buck_)
    harmonic_components_buck_tool = FunctionTool.from_defaults(fn=harmonic_components_buck_)
    equations_buck_tool = FunctionTool.from_defaults(fn=equations_buck_)
    cal_buck_tool = FunctionTool.from_defaults(fn=cal_buck_)
    other_tasks_tool = FunctionTool.from_defaults(fn=other_tasks_)

    llm = OpenAI(model="gpt-4o-mini")
    agent = OpenAIAgent.from_tools(
        [init_design_tool, recommend_modulation_tool, evalualte_dab_tool, evalualte_dab_sum_tool,
         simulation_verification_tool, pea_introduction_tool, train_pann_tool,
         evaluate_buck_tool, simulation_verification_buck_tool,
         harmonic_components_buck_tool, equations_buck_tool, cal_buck_tool,
          other_tasks_tool], llm=llm, verbose=True)
    
    return agent



