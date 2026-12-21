"""
@reference: Temporal Modeling for Power Converters With Physics-in-Architecture Recurrent Neural Network, by Xinze Li, Fanfan Lin, et al.
@code-author: Xinze Li, Fanfan Lin
@modified-by: Tiến Đạt (2026), based on the original PE-GPT code
@github: https://github.com/XinzeLee/PE-GPT
"""

# Define global variables for PA-RNN of DAB
# Define variables for PA-RNN of DAB
# Tham số thời gian
Tslen = 250     # Độ dài chu kỳ mẫu = Số lượng bước thời gian nhỏ trong 1 chu kỳ switching
                # Ví dụ: 1 chu kỳ switching được chia thành 250 bước nhỏ

fs = 5e4        # Tần số sampling = 50 kHz
                # phụ thuộc vào tần số công tác của DAB (switching frequency)

Ts = 1/fs       # Chu kỳ mẫu = 20 μs (Sampling period)
                # Nghĩa là cứ 20 μs lấy 1 mẫu dữ liệu

dt = Ts/Tslen   # Bước thời gian mô phỏng = 0.08 μs = 80 ns

Tsim = Ts*10    # Thời gian mô phỏng = 200 μs
                # Mỗi đầu vào (input) được mô phỏng trong 200 μs (tức 10 chu kỳ switching)

seqlen_onnx = 1 # sequence length of the pann model deployed in ONNX
                # dự đoán 1 bước tiếp theo


# Tham số mạch DAB
# (Initial) Circuit parameters of DAB
n = 1          # Tỉ số biến áp (Transformer turns ratio)
               # Tỉ số biến áp giữa primary và secondary winding của biến áp DAB
RL = 500e-3    # Điện trở  = 0.5 Ω 
Lr = 60e-6     # Độ tự cảm = 60 μH