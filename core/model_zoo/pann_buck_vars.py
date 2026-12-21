"""
@author: Tiến Đạt (2026)
@based-on: PE-GPT (https://github.com/XinzeLee/PE-GPT) by Fanfan Lin, Xinze Li, et al.
@reference: PE-GPT: a New Paradigm for Power Electronics Design, DOI: 10.1109/TIE.2024.3454408
@license: GNU AGPLv3 (see LICENSE)
"""

# Define global variables for PA-RNN of Buck converter
# Tham số thời gian
Tslen = 200     # Độ dài chu kỳ mẫu = Số lượng bước thời gian nhỏ trong 1 chu kỳ switching
                # Ví dụ: 1 chu kỳ switching được chia thành 200 bước nhỏ

fs = 5e4        # Tần số sampling = 50 kHz
                # phụ thuộc vào tần số công tác của Buck (switching frequency)

Ts = 1/fs       # Chu kỳ mẫu = 20 μs (Sampling period)
                # Nghĩa là cứ 20 μs lấy 1 mẫu dữ liệu

dt = Ts/Tslen   # Bước thời gian mô phỏng = 0.08 μs = 80 ns

Tsim = Ts*200   # Thời gian mô phỏng = 20 x 200 μs
                # Mỗi đầu vào (input) được mô phỏng trong 20 x 200 μs (tức 200 chu kỳ switching)

seqlen_onnx = 1 # sequence length of the pann model deployed in ONNX
                # dự đoán 1 bước tiếp theo


# Tham số mạch Buck
# (Initial) Circuit parameters of Buck converter
Vin = 48        # Điện áp đầu vào = 28 V (Input voltage)
L = 1000e-6      # Độ tự cảm cuộn cảm = 1000 μH (Inductance)
Co = 100e-6     # Tụ đầu ra = 100 μF (Output capacitance)
Ro = 3        # Điện trở tải = 3 Ω (Load resistance)

# Lí tưởng là Tslen = 200, Tsim = Ts*200, n_particles = 30, num_iter = 10