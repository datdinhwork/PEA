
# Thư viện Deep Learning
import torch
from torch import nn   # Neural Network



# Class này ép buộc (clamp) trọng số trong mạng neural nằm trong giới hạn nhất định
class WeightClamp(object):
    """
    A simple calculator class to perform basic arithmetic operations.

    Attributes:
    -----------
    last_result : float
        Stores the result of the last operation.

    Methods:
    --------
    add(a, b):
        Returns the sum of two numbers.
    subtract(a, b):
        Returns the difference between two numbers.
    """
    
    
    """
        Clamp the weights to specified limits
        arguments: 
            arg::attrs -> a list of attributes in 'str' format for the respective modules
            arg::limits -> a list of limits for the respective modules, 
                            where limits[idx] follows [lower bound, upper bound]
    """
    
    def __init__(self, attrs, limits):
        """
        Initializes the Calculator with a default last_result of 0.0.
        """
        
        self.attrs = attrs    # Danh sách tên tham số cần ép
        self.limits = limits  # Danh sách [min, max] cho từng tham số
    
    # Hàm thực thi clamp 
    def __call__(self, module):
        for i, (attr, limit) in enumerate(zip(self.attrs, self.limits)):
        # zip(self.attrs, self.limits)
        # Gộp 2 danh sách thành từng cặp (pair)
        # ['Lr', 'RL'] + [[0.1, 1.0], [0.01, 0.5]]
        # →  [('Lr', [0.1, 1.0]), ('RL', [0.01, 0.5])]

        # enumerate(...)
        # Thêm chỉ số vào từng item
        # → [(0, ('Lr', [0.1, 1.0])), (1, ('RL', [0.01, 0.5]))]

        # for i, (attr, limit) in ...
        # i = 0, 1, 2, ... (chỉ số)
        # attr = 'Lr', 'RL', ... (tên tham số)
        # limit = [0.1, 1.0], [0.01, 0.5], ... (khoảng giới hạn)

            w = getattr_(module, attr).data
            # Lấy giá trị hiện tại của tham số
            # Ví dụ: getattr_(model, 'Lr') → lấy model.Lr
         
            w = w.clamp(limit[0], limit[1])
            # Ép giá trị w vào khoảng [limit[0], limit[1]]
            # Nếu w < min → w = min
            # Nếu w > max → w = max
            # Nếu min ≤ w ≤ max → w giữ nguyên
            getattr_(module, attr).data = w
            # Gán giá trị đã ép trở lại cho tham số
            
# Hàm lấy tham số             
def getattr_(module, attr):
    # recurrence to the final layer of attributes
    attrs = attr.split('.')
    # Ví dụ: Tách string 'cell.Lr' thành ['cell', 'Lr']

    if len(attrs) == 1: return getattr(module, attrs[0])
    else: return getattr_(getattr(module, attrs[0]), ".".join(attrs[1:]))
    # getattr_(model, 'cell.Lr')
    # Bước 1: Tách 'cell.Lr' → ['cell', 'Lr']
    # Bước 2: len=['cell', 'Lr'] = 2 (không phải 1)
    # Bước 3: Gọi lại getattr_(model.cell, 'Lr')
    # Bước 4: Tách 'Lr' → ['Lr']
    # Bước 5: len=['Lr'] = 1 ✓
    # Bước 6: return getattr(model.cell, 'Lr') = model.cell.Lr
        
    
class PANN(nn.Module):
    """
        Define the generic physics-in-architecture recurrent neural network (PA-RNN) structure
        
        References:
            1: Temporal Modeling for Power Converters With Physics-in-Architecture Recurrent Neural Network
                Paper DOI: 10.1109/TIE.2024.3352119
            2: Data-Light Physics-Informed Modeling for the Modulation Optimization of a Dual-Active-Bridge Converter
                Paper DOI: 10.1109/TPEL.2024.3378184
    """
    
    def __init__(self, cell, **kwargs):
        super(PANN, self).__init__(**kwargs)
        self.cell = cell  # Lưu cell (bộ xử lý từng bước thời gian)

    def forward(self, inputs, x):
        outputs = []
        _x = x[:, 0]    # Trạng thái ban đầu
        for t in range(inputs.shape[1]):                            # Duyệt qua từng bước thời gian
            state_next = self.cell.forward(inputs[:, t, :], _x)     # Tính trạng thái tiếp theo
            _x = state_next                                         # Cập nhật trạng thái hiện tại 
            outputs.append(_x)                                      # Lưu trạng thái hiện tại vào danh sách outputs
        return torch.stack(outputs, dim=1)                          # Gộp danh sách outputs thành tensor và trả về
    
    
class EulerCell_DAB(nn.Module):
    """
        Define Implicit Euler Recurrent Cell of PANN for Conventional DAB with Single Inductance L
    """
    
    def __init__(self, dt, Lr, RL, n, **kwargs):
        super(EulerCell_DAB, self).__init__(**kwargs)
        self.dt = dt
        self.Lr = nn.Parameter(torch.Tensor([Lr]))
        self.RL = nn.Parameter(torch.Tensor([RL]))
        self.n = nn.Parameter(torch.Tensor([n]))
        
    def forward(self, inputs, states):
        iL_next = (self.Lr/(self.Lr+self.RL*self.dt))*states[:, 0]+\
                    (self.dt/(self.Lr+self.RL*self.dt))*(inputs[:, 0]-self.n*inputs[:, 1])
        return iL_next[:, None]
    
    
class EulerCell_Buck(nn.Module):
    """
        Define Explicit Euler Recurrent Cell of PANN for Conventional Buck
    """
    
    def __init__(self, Vin, dt, L, Co, Ro, **kwargs):
        super(EulerCell_Buck, self).__init__(**kwargs)
        self.Vin = nn.Parameter(torch.Tensor([Vin]))
        self.dt = dt
        self.L = nn.Parameter(torch.Tensor([L]))
        self.Co = nn.Parameter(torch.Tensor([Co]))
        self.Ro = nn.Parameter(torch.Tensor([Ro]))

    def forward(self, inputs, states):
        # explict Euler method
        # inputs : represent s_pri, respectively
        # states : represent iL, vo, respectively
        vo = states[:, 1]
        va = self.Vin * inputs[:, 0] # terminal voltage
        idx = (inputs[:, 0] == 0) & (states[:, 0] <= 0) # evaluate discrete conduction mode
        va[idx] = vo[idx]
        iL_next = states[:, 0] + self.dt / self.L * (va - vo) # physics of iL
        iL_next = torch.relu(iL_next) # torch.relu to consider DCM
        vC_next = states[:, 1] + self.dt / self.Co * (states[:, 0] - vo / self.Ro) # physics of vC
        return torch.stack((iL_next, vC_next), dim=1)
