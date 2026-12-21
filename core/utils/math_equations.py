"""
@author: Tiến Đạt (2026)
@based-on: PE-GPT (https://github.com/XinzeLee/PE-GPT) by Fanfan Lin, Xinze Li, et al.
@reference: PE-GPT: a New Paradigm for Power Electronics Design, DOI: 10.1109/TIE.2024.3454408
@license: GNU AGPLv3 (see LICENSE)
"""
import streamlit as st

def equations_buck():
    """
    Render key Buck converter sizing equations in Streamlit.
    """
    st.markdown("##### Duty cycle:")
    st.latex(r"D = \frac{U_{o}}{U_{in}}")
    st.markdown("##### Inductor Current:")
    st.latex(r"I_{L} = I_{out} = \frac{P_{L}}{U_{o}}")
    st.latex(r"I_{L,max} = I_{L} + \frac{\Delta i_L}{2}")
    st.latex(r"I_{L,min} = I_{L} - \frac{\Delta i_L}{2}")
    st.markdown("##### Calculate Lr and Cf:")
    st.latex(r"L = \frac{(U_{in} - U_{o})D}{\Delta i_L f_s}")
    st.latex(r"C = \frac{\Delta i_L}{8 f_s \Delta U_{o}}")
    st.markdown("###### Where: ")
    
    st.markdown("###### Where: ")
    st.markdown(r"###### $U_{in}$: Input voltage (V)")
    st.markdown(r"###### $U_{o}$: Output voltage (V)")
    st.markdown(r"###### $P_{L}$: Output power (W)")
    st.markdown(r"###### $\Delta i_L$: Inductor current ripple (A)")
    st.markdown(r"###### $\Delta U_o$: Output voltage ripple (V)")
    st.markdown(r"###### $f_s$: Switching frequency (Hz)")
    st.markdown(r"###### $L$: Inductance (H)")
    st.markdown(r"###### $C$: Output Capacitor (F)")


def cal_buck_equations(Uin, Uo, P, fs, Vout_ripple, iL_ripple):
    D = Uo/Uin
    iL = P/Uo
    iL_ripple_A = iL_ripple/100 * iL
    Vout_ripple_V = Vout_ripple/100 * Uo
    iL_max = iL + iL_ripple_A/2
    iL_min = iL - iL_ripple_A/2
    L = ((Uin - Uo) * D)/(iL_ripple_A * fs)
    C = iL_ripple_A/(8*fs*Vout_ripple_V)
    return iL_ripple_A, L, C 

