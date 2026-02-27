"""
PINN损失函数模块

包含Navier-Stokes方程相关的物理损失函数:
- NavierStokesLoss: Navier-Stokes动量方程残差
- ContinuityLoss: 连续性方程（不可压缩）
- DataLoss: 观测数据拟合损失
- BoundaryLoss: 边界条件损失

数学背景:
对于不可压缩牛顿流体，Navier-Stokes方程为:
    ∂u/∂t + (u·∇)u = -∇p/ρ + ν∇²u + f
    ∇·u = 0 (连续性方程)
"""

from typing import Dict, Optional, Tuple
import torch
import torch.nn as nn


class NavierStokesLoss(nn.Module):
    """
    Navier-Stokes动量方程残差损失
    
    三个分量的方程:
    x: ∂u/∂t + u·∂u/∂x + v·∂u/∂y + w·∂u/∂z = -∂p/∂x + (1/Re)(∂²u/∂x² + ∂²u/∂y² + ∂²u/∂z²)
    y: ∂v/∂t + u·∂v/∂x + v·∂v/∂y + w·∂v/∂z = -∂p/∂y + (1/Re)(∂²v/∂x² + ∂²v/∂y² + ∂²v/∂z²)
    z: ∂w/∂t + u·∂w/∂x + v·∂w/∂y + w·∂w/∂z = -∂p/∂z + (1/Re)(∂²w/∂x² + ∂²w/∂y² + ∂²w/∂z²)
    
    Args:
        reynolds: 雷诺数（控制粘性项权重）
    """
    
    def __init__(self, reynolds: float = 100.0):
        super().__init__()
        self.reynolds = reynolds
    
    def forward(self, derivs: Dict[str, torch.Tensor]) -> torch.Tensor:
        """
        计算Navier-Stokes残差的MSE损失
        
        Args:
            derivs: 包含所有必要导数的字典，由FlowFieldPINN.compute_derivatives()返回
        
        Returns:
            标量损失值
        """
        u, v, w = derivs['u'], derivs['v'], derivs['w']
        Re = self.reynolds
        
        # X方向动量方程残差
        ns_x = (
            derivs['u_t'].squeeze() +
            u * derivs['u_x'].squeeze() +
            v * derivs['u_y'].squeeze() +
            w * derivs['u_z'].squeeze() +
            derivs['p_x'].squeeze() -
            (1.0 / Re) * (
                derivs['u_xx'].squeeze() +
                derivs['u_yy'].squeeze() +
                derivs['u_zz'].squeeze()
            )
        )
        
        # Y方向动量方程残差
        ns_y = (
            derivs['v_t'].squeeze() +
            u * derivs['v_x'].squeeze() +
            v * derivs['v_y'].squeeze() +
            w * derivs['v_z'].squeeze() +
            derivs['p_y'].squeeze() -
            (1.0 / Re) * (
                derivs['v_xx'].squeeze() +
                derivs['v_yy'].squeeze() +
                derivs['v_zz'].squeeze()
            )
        )
        
        # Z方向动量方程残差
        ns_z = (
            derivs['w_t'].squeeze() +
            u * derivs['w_x'].squeeze() +
            v * derivs['w_y'].squeeze() +
            w * derivs['w_z'].squeeze() +
            derivs['p_z'].squeeze() -
            (1.0 / Re) * (
                derivs['w_xx'].squeeze() +
                derivs['w_yy'].squeeze() +
                derivs['w_zz'].squeeze()
            )
        )
        
        # MSE损失
        loss = (
            torch.mean(ns_x ** 2) +
            torch.mean(ns_y ** 2) +
            torch.mean(ns_z ** 2)
        )
        
        return loss


class ContinuityLoss(nn.Module):
    """
    连续性方程损失（不可压缩流）
    
    ∇·u = ∂u/∂x + ∂v/∂y + ∂w/∂z = 0
    """
    
    def forward(self, derivs: Dict[str, torch.Tensor]) -> torch.Tensor:
        """
        计算连续性方程残差的MSE损失
        
        Args:
            derivs: 导数字典
        
        Returns:
            标量损失值
        """
        divergence = (
            derivs['u_x'].squeeze() +
            derivs['v_y'].squeeze() +
            derivs['w_z'].squeeze()
        )
        
        return torch.mean(divergence ** 2)


class DataLoss(nn.Module):
    """
    观测数据拟合损失
    
    适用于:
    - 使用仿真数据训练PINN
    - 使用真实传感器数据（DVL/ADCP）进行在线微调
    
    L_data = ||u_pred - u_obs||² + ||v_pred - v_obs||² + ||w_pred - w_obs||²
    """
    
    def __init__(self, include_pressure: bool = False):
        """
        Args:
            include_pressure: 是否包含压力误差（通常传感器无法测量）
        """
        super().__init__()
        self.include_pressure = include_pressure
    
    def forward(
        self,
        u_pred: torch.Tensor,
        v_pred: torch.Tensor,
        w_pred: torch.Tensor,
        u_obs: torch.Tensor,
        v_obs: torch.Tensor,
        w_obs: torch.Tensor,
        p_pred: Optional[torch.Tensor] = None,
        p_obs: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        计算数据拟合损失
        
        Args:
            u_pred, v_pred, w_pred: PINN预测值
            u_obs, v_obs, w_obs: 观测值
            p_pred, p_obs: 可选的压力值
        
        Returns:
            标量损失值
        """
        loss = (
            torch.mean((u_pred - u_obs) ** 2) +
            torch.mean((v_pred - v_obs) ** 2) +
            torch.mean((w_pred - w_obs) ** 2)
        )
        
        if self.include_pressure and p_pred is not None and p_obs is not None:
            loss = loss + torch.mean((p_pred - p_obs) ** 2)
        
        return loss


class BoundaryLoss(nn.Module):
    """
    边界条件损失
    
    支持:
    - Dirichlet边界: 指定边界速度值
    - 无滑移边界: u = v = w = 0
    - 入流边界: 指定入射流速度
    """
    
    def forward(
        self,
        u_pred: torch.Tensor,
        v_pred: torch.Tensor,
        w_pred: torch.Tensor,
        u_bc: torch.Tensor,
        v_bc: torch.Tensor,
        w_bc: torch.Tensor,
    ) -> torch.Tensor:
        """
        计算边界条件损失
        
        Args:
            u_pred, v_pred, w_pred: 边界点的PINN预测值
            u_bc, v_bc, w_bc: 边界条件目标值
        
        Returns:
            标量损失值
        """
        loss = (
            torch.mean((u_pred - u_bc) ** 2) +
            torch.mean((v_pred - v_bc) ** 2) +
            torch.mean((w_pred - w_bc) ** 2)
        )
        
        return loss


class CompositeLoss(nn.Module):
    """
    复合损失函数
    
    L_total = α1·L_ns + α2·L_cont + α3·L_bc + α4·L_data
    
    支持动态权重调整策略。
    """
    
    def __init__(
        self,
        reynolds: float = 100.0,
        alpha_ns: float = 1.0,
        alpha_continuity: float = 1.0,
        alpha_bc: float = 10.0,
        alpha_data: float = 10.0,
    ):
        """
        Args:
            reynolds: 雷诺数
            alpha_ns: Navier-Stokes损失权重
            alpha_continuity: 连续性损失权重
            alpha_bc: 边界条件损失权重
            alpha_data: 数据损失权重
        """
        super().__init__()
        
        self.ns_loss = NavierStokesLoss(reynolds)
        self.continuity_loss = ContinuityLoss()
        self.data_loss = DataLoss()
        self.bc_loss = BoundaryLoss()
        
        # 可学习权重（可选）
        self.alpha_ns = alpha_ns
        self.alpha_continuity = alpha_continuity
        self.alpha_bc = alpha_bc
        self.alpha_data = alpha_data
    
    def forward(
        self,
        derivs: Dict[str, torch.Tensor],
        data_pred: Optional[Tuple[torch.Tensor, ...]] = None,
        data_obs: Optional[Tuple[torch.Tensor, ...]] = None,
        bc_pred: Optional[Tuple[torch.Tensor, ...]] = None,
        bc_target: Optional[Tuple[torch.Tensor, ...]] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        计算总损失
        
        Args:
            derivs: PDE相关的导数字典
            data_pred: (u, v, w) 数据点预测值
            data_obs: (u, v, w) 数据点观测值
            bc_pred: (u, v, w) 边界点预测值
            bc_target: (u, v, w) 边界条件值
        
        Returns:
            total_loss: 加权总损失
            loss_dict: 各分项损失值
        """
        loss_dict = {}
        total = 0.0
        
        # PDE损失
        l_ns = self.ns_loss(derivs)
        l_cont = self.continuity_loss(derivs)
        
        loss_dict['L_ns'] = l_ns.item()
        loss_dict['L_continuity'] = l_cont.item()
        
        total = self.alpha_ns * l_ns + self.alpha_continuity * l_cont
        
        # 数据损失
        if data_pred is not None and data_obs is not None:
            l_data = self.data_loss(
                data_pred[0], data_pred[1], data_pred[2],
                data_obs[0], data_obs[1], data_obs[2],
            )
            loss_dict['L_data'] = l_data.item()
            total = total + self.alpha_data * l_data
        
        # 边界损失
        if bc_pred is not None and bc_target is not None:
            l_bc = self.bc_loss(
                bc_pred[0], bc_pred[1], bc_pred[2],
                bc_target[0], bc_target[1], bc_target[2],
            )
            loss_dict['L_bc'] = l_bc.item()
            total = total + self.alpha_bc * l_bc
        
        loss_dict['L_total'] = total.item()
        
        return total, loss_dict
