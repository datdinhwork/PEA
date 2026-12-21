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
import streamlit as st
import numpy as np
from io import StringIO

def build_gui():
    """
        Design GUI 
    """

    st.set_page_config(page_title = "PEA",
                       page_icon = "🦉",
                       layout = "centered",
                       initial_sidebar_state = "auto", 
                       menu_items = None)
    st.title("Chat with the Power Electronics Assistant 🦉")
    st.info("Hello, I'm PEA — your Assistant for Power Electronics Design and Analysis.", icon="🧠")

    with st.sidebar:
        st.markdown("<h1 style='color:33DBFF'>PEA (v1.0)</h1>", unsafe_allow_html=True)
        st.markdown("---")
        st.markdown("\n- PEA (v1.0) supports the design of modulation strategies for DAB (Dual-Active-Bridge)")
        st.markdown("\n- Reference: PE-GPT: a New Paradigm for Power Electronics Design")
        st.markdown("\n- Original authors: Fanfan Lin, Xinze Li et al. ([PE-GPT](https://github.com/XinzeLee/PE-GPT))")
        st.markdown("\n- Modified by: Tiến Đạt")
        st.markdown("---")
    
    clear_button = st.sidebar.button("Clear Conversation", key="clear")
    file_type = st.sidebar.selectbox("Select file type", ("vp","vs","iL"))
    uploaded_file = st.sidebar.file_uploader("Upload file", key="file_uploader")
    
    if st.sidebar.button("Confirm Upload"):
        if uploaded_file is not None:
            upload_func(uploaded_file,file_type)
            st.sidebar.write(f"{file_type} file uploaded successfully")
    
    with open("core/knowledge/prompts/prompt.txt", "r") as file:
        content1 = file.read()
    with open("core/knowledge/prompts/init_reply.txt", "r") as file:
        reply = file.read()
    
    if clear_button or ("messages" not in st.session_state):
        st.session_state.messages = [{"role": "user", "content": content1},
                                     {"role": "assistant", "content": reply}]
        

def upload_func(uploaded_file, file_type):
    """
        A function linked to the Confirm Upload button
    """
        
    if file_type == "vp":
        st.session_state.vp = np.loadtxt(uploaded_file,    # File được upload
                                         skiprows=1,       # Bỏ qua dòng đầu tiên (header)
                                         delimiter=',')    # Dữ liệu cách nhau bằng dấu phẩy
    elif file_type == "vs":
        st.session_state.vs = np.loadtxt(uploaded_file, skiprows=1, delimiter=',')
    elif file_type == "iL":
        st.session_state.iL = np.loadtxt(uploaded_file, skiprows=1, delimiter=',')
    # ↑ Nếu loại file là "vp", đọc nó vào numpy array và lưu vào st.session_state.vp


def init_states(initial_values):
    """
        Send values to st.session.state
    """
    for key, value in initial_values.items():
        if key not in st.session_state:
            st.session_state[key] = value

def display_history():
    """
        Display the historical chat messages
    """
    for msg in st.session_state.messages[2:]:
        with st.chat_message(msg["role"]):
            st.write(msg["content"])
            
            if "images" in msg:
                st.image(msg["images"])

