"""
FlowFieldPINN - 物理信息神经网络用于3D不可压缩流场预测

核心思想:
- 输入: 时空坐标 (x, y, z, t)
- 输出: 流场变量 (u, v, w, p) - 三分量速度 + 压力
- 约束: Navier-Stokes方程 + 连续性方程

架构特点:
- 深度全连接网络 + Tanh激活
- 支持自动微分计算PDE残差
- 可选流梯度输出（用于高阶RL状态）

参考:
- Raissi et al. (2019) "Physics-informed neural networks"
- 项目文档: documents/paper/PINN_AUV_Implementation_Guide.md
"""

from typing import Dict, Optional, Tuple, Union
import torch
import torch.nn as nn
import numpy as np


class FlowFieldPINN(nn.Module):
    """
    物理信息神经网络 - 3D不可压缩流场重建
    
    输入维度: 4 (x, y, z, t)
    输出维度: 4 (u, v, w, p) - 速度三分量 + 压力
    
    物理约束:
    - Navier-Stokes动量方程（3个分量）
    - 连续性方程（不可压缩）
    
    示例:
        >>> pinn = FlowFieldPINN(hidden_dim=256, num_layers=5)
        >>> x = torch.rand(100, 1, requires_grad=True)
        >>> y = torch.rand(100, 1, requires_grad=True)
        >>> z = torch.rand(100, 1, requires_grad=True)
        >>> t = torch.rand(100, 1, requires_grad=True)
        >>> u, v, w, p = pinn(x, y, z, t)
    """
    
    def __init__(
        self,
        input_dim: int = 4,
        output_dim: int = 4,
        hidden_dim: int = 256,
        num_layers: int = 5,
        activation: str = "tanh",
        use_fourier_features: bool = False,
        fourier_scale: float = 1.0,
    ):
        """
        初始化PINN网络
        
        Args:
            input_dim: 输入维度，默认4 (x, y, z, t)
            output_dim: 输出维度，默认4 (u, v, w, p)
            hidden_dim: 隐藏层宽度
            num_layers: 网络深度（包含输入输出层）
            activation: 激活函数类型 ("tanh", "gelu", "silu")
            use_fourier_features: 是否使用傅里叶特征编码（增强高频学习）
            fourier_scale: 傅里叶特征缩放系数
        """
        super().__init__()
        
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.use_fourier_features = use_fourier_features
        self.fourier_scale = fourier_scale
        
        # 傅里叶特征编码（可选）
        if use_fourier_features:
            self.fourier_dim = hidden_dim // 2
            self.register_buffer(
                'fourier_B',
                torch.randn(input_dim, self.fourier_dim) * fourier_scale
            )
            actual_input_dim = self.fourier_dim * 2
        else:
            actual_input_dim = input_dim
        
        # 激活函数
        activations = {
            "tanh": nn.Tanh,
            "gelu": nn.GELU,
            "silu": nn.SiLU,
        }
        activation_fn = activations.get(activation, nn.Tanh)
        
        # 构建网络层
        layers = []
        
        # 输入层
        layers.append(nn.Linear(actual_input_dim, hidden_dim))
        layers.append(activation_fn())
        
        # 隐藏层
        for _ in range(num_layers - 2):
            layers.append(nn.Linear(hidden_dim, hidden_dim))
            layers.append(activation_fn())
        
        # 输出层
        layers.append(nn.Linear(hidden_dim, output_dim))
        
        self.net = nn.Sequential(*layers)
        
        # 初始化权重（Xavier初始化适合Tanh）
        self._init_weights()
    
    def _init_weights(self) -> None:
        """Xavier初始化网络权重"""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
    
    def _fourier_features(self, inputs: torch.Tensor) -> torch.Tensor:
        """
        计算傅里叶特征编码
        
        γ(v) = [sin(2π B^T v), cos(2π B^T v)]
        
        Args:
            inputs: 输入张量 (N, input_dim)
        
        Returns:
            傅里叶特征 (N, fourier_dim * 2)
        """
        proj = 2 * np.pi * inputs @ self.fourier_B
        return torch.cat([torch.sin(proj), torch.cos(proj)], dim=-1)
    
    def forward(
        self, 
        x: torch.Tensor, 
        y: torch.Tensor, 
        z: torch.Tensor, 
        t: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        前向传播
        
        Args:
            x, y, z: 空间坐标 (N,) 或 (N, 1)
            t: 时间坐标 (N,) 或 (N, 1)
        
        Returns:
            u, v, w, p: 流场变量，形状均为 (N,)
        """
        # 确保输入形状一致
        x = x.view(-1, 1) if x.dim() == 1 else x
        y = y.view(-1, 1) if y.dim() == 1 else y
        z = z.view(-1, 1) if z.dim() == 1 else z
        t = t.view(-1, 1) if t.dim() == 1 else t
        
        # 拼接输入
        inputs = torch.cat([x, y, z, t], dim=1)  # (N, 4)
        
        # 可选傅里叶特征
        if self.use_fourier_features:
            inputs = self._fourier_features(inputs)
        
        # 网络推理
        output = self.net(inputs)  # (N, 4)
        
        # 分离输出
        u = output[:, 0]
        v = output[:, 1]
        w = output[:, 2]
        p = output[:, 3]
        
        return u, v, w, p
    
    def forward_with_inputs(
        self, 
        inputs: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        使用拼接输入的前向传播
        
        Args:
            inputs: 拼接的输入张量 (N, 4) [x, y, z, t]
        
        Returns:
            u, v, w, p: 流场变量
        """
        x = inputs[:, 0:1]
        y = inputs[:, 1:2]
        z = inputs[:, 2:3]
        t = inputs[:, 3:4]
        return self.forward(x, y, z, t)
    
    def compute_derivatives(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        z: torch.Tensor,
        t: torch.Tensor,
        compute_second_order: bool = True,
    ) -> Dict[str, torch.Tensor]:
        """
        计算网络输出对输入的偏导数
        
        用于:
        1. 计算PDE残差（Navier-Stokes方程）
        2. 提取流梯度特征（用于RL状态）
        
        Args:
            x, y, z, t: 时空坐标，需要 requires_grad=True
            compute_second_order: 是否计算二阶导数
        
        Returns:
            包含所有导数的字典:
            - 速度和压力: u, v, w, p
            - 一阶导数: u_x, u_y, u_z, u_t, v_x, ...
            - 二阶导数（可选）: u_xx, u_yy, u_zz, ...
        """
        # 确保输入可求导
        x = x.requires_grad_(True)
        y = y.requires_grad_(True)
        z = z.requires_grad_(True)
        t = t.requires_grad_(True)
        
        # 前向传播
        u, v, w, p = self.forward(x, y, z, t)
        
        derivs = {
            'u': u, 'v': v, 'w': w, 'p': p,
        }
        
        # ========== 一阶导数 ==========
        # u的偏导
        u_x = torch.autograd.grad(u.sum(), x, create_graph=True)[0]
        u_y = torch.autograd.grad(u.sum(), y, create_graph=True)[0]
        u_z = torch.autograd.grad(u.sum(), z, create_graph=True)[0]
        u_t = torch.autograd.grad(u.sum(), t, create_graph=True)[0]
        
        # v的偏导
        v_x = torch.autograd.grad(v.sum(), x, create_graph=True)[0]
        v_y = torch.autograd.grad(v.sum(), y, create_graph=True)[0]
        v_z = torch.autograd.grad(v.sum(), z, create_graph=True)[0]
        v_t = torch.autograd.grad(v.sum(), t, create_graph=True)[0]
        
        # w的偏导
        w_x = torch.autograd.grad(w.sum(), x, create_graph=True)[0]
        w_y = torch.autograd.grad(w.sum(), y, create_graph=True)[0]
        w_z = torch.autograd.grad(w.sum(), z, create_graph=True)[0]
        w_t = torch.autograd.grad(w.sum(), t, create_graph=True)[0]
        
        # p的偏导
        p_x = torch.autograd.grad(p.sum(), x, create_graph=True)[0]
        p_y = torch.autograd.grad(p.sum(), y, create_graph=True)[0]
        p_z = torch.autograd.grad(p.sum(), z, create_graph=True)[0]
        
        derivs.update({
            'u_x': u_x, 'u_y': u_y, 'u_z': u_z, 'u_t': u_t,
            'v_x': v_x, 'v_y': v_y, 'v_z': v_z, 'v_t': v_t,
            'w_x': w_x, 'w_y': w_y, 'w_z': w_z, 'w_t': w_t,
            'p_x': p_x, 'p_y': p_y, 'p_z': p_z,
        })
        
        # ========== 二阶导数 ==========
        if compute_second_order:
            u_xx = torch.autograd.grad(u_x.sum(), x, create_graph=True)[0]
            u_yy = torch.autograd.grad(u_y.sum(), y, create_graph=True)[0]
            u_zz = torch.autograd.grad(u_z.sum(), z, create_graph=True)[0]
            
            v_xx = torch.autograd.grad(v_x.sum(), x, create_graph=True)[0]
            v_yy = torch.autograd.grad(v_y.sum(), y, create_graph=True)[0]
            v_zz = torch.autograd.grad(v_z.sum(), z, create_graph=True)[0]
            
            w_xx = torch.autograd.grad(w_x.sum(), x, create_graph=True)[0]
            w_yy = torch.autograd.grad(w_y.sum(), y, create_graph=True)[0]
            w_zz = torch.autograd.grad(w_z.sum(), z, create_graph=True)[0]
            
            derivs.update({
                'u_xx': u_xx, 'u_yy': u_yy, 'u_zz': u_zz,
                'v_xx': v_xx, 'v_yy': v_yy, 'v_zz': v_zz,
                'w_xx': w_xx, 'w_yy': w_yy, 'w_zz': w_zz,
            })
        
        return derivs
    
    def get_flow_gradient_features(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        z: torch.Tensor,
        t: torch.Tensor,
    ) -> torch.Tensor:
        """
        获取流梯度特征向量（用于RL状态空间扩展）
        
        包含:
        - 速度: u, v, w (3维)
        - 速度梯度: ∂u/∂x, ∂u/∂y, ..., ∂w/∂z (9维)
        - 涡度: ωx, ωy, ωz (3维)
        
        Returns:
            特征向量 (N, 15)
        """
        derivs = self.compute_derivatives(x, y, z, t, compute_second_order=False)
        
        # 速度 - 使用view(-1)确保是1D再stack成2D (N, 3)
        velocity = torch.stack([
            derivs['u'].view(-1), 
            derivs['v'].view(-1), 
            derivs['w'].view(-1)
        ], dim=1)
        
        # 速度梯度（雅可比矩阵的主要分量）- 确保是2D (N, 9)
        gradient = torch.stack([
            derivs['u_x'].view(-1), derivs['u_y'].view(-1), derivs['u_z'].view(-1),
            derivs['v_x'].view(-1), derivs['v_y'].view(-1), derivs['v_z'].view(-1),
            derivs['w_x'].view(-1), derivs['w_y'].view(-1), derivs['w_z'].view(-1),
        ], dim=1)
        
        # 涡度 ω = ∇ × u
        omega_x = derivs['w_y'].view(-1) - derivs['v_z'].view(-1)  # ∂w/∂y - ∂v/∂z
        omega_y = derivs['u_z'].view(-1) - derivs['w_x'].view(-1)  # ∂u/∂z - ∂w/∂x
        omega_z = derivs['v_x'].view(-1) - derivs['u_y'].view(-1)  # ∂v/∂x - ∂u/∂y
        vorticity = torch.stack([omega_x, omega_y, omega_z], dim=1)
        
        return torch.cat([velocity, gradient, vorticity], dim=1)
    
    def predict_numpy(
        self,
        x: np.ndarray,
        y: np.ndarray,
        z: np.ndarray,
        t: np.ndarray,
        device: str = 'cpu',
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        NumPy接口的预测（用于与gym环境集成）
        
        Args:
            x, y, z, t: NumPy坐标数组
            device: 计算设备
        
        Returns:
            u, v, w, p: NumPy数组
        """
        self.eval()
        
        x_t = torch.from_numpy(x.astype(np.float32)).to(device)
        y_t = torch.from_numpy(y.astype(np.float32)).to(device)
        z_t = torch.from_numpy(z.astype(np.float32)).to(device)
        t_t = torch.from_numpy(t.astype(np.float32)).to(device)
        
        with torch.no_grad():
            u, v, w, p = self.forward(x_t, y_t, z_t, t_t)
        
        return (
            u.cpu().numpy(),
            v.cpu().numpy(),
            w.cpu().numpy(),
            p.cpu().numpy(),
        )
    
    def get_num_parameters(self) -> int:
        """返回模型参数总数"""
        return sum(p.numel() for p in self.parameters())
    
    def __repr__(self) -> str:
        return (
            f"FlowFieldPINN("
            f"hidden_dim={self.hidden_dim}, "
            f"num_layers={self.num_layers}, "
            f"params={self.get_num_parameters():,})"
        )
