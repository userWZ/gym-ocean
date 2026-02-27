"""
OceanPredictor - PINN洋流预测统一接口

提供与gym_ocean环境集成的高层接口:
- 加载预训练PINN模型
- 预测任意时空点的流速
- 提取流梯度特征（用于RL状态空间扩展）
- 在线适应（用DVL/ADCP测量值微调）

此类是PINN与RL集成的核心桥梁。

示例:
    >>> predictor = OceanPredictor.from_pretrained("path/to/model.pt")
    >>> position = np.array([100, 200, -30])
    >>> velocity = predictor.predict_velocity(position, time=50.0)
    >>> features = predictor.get_flow_features(position, time=50.0)
"""

from typing import Dict, Optional, Tuple, Union
import numpy as np
import torch
import torch.nn as nn

from .models import FlowFieldPINN
from .data.preprocessor import DataPreprocessor


class OceanPredictor:
    """
    PINN洋流预测器 - 统一高层接口
    
    功能:
    1. 流速预测: predict_velocity()
    2. 流梯度特征: get_flow_features() - 用于RL状态扩展
    3. 在线适应: online_adapt() - 使用传感器测量值微调
    4. 批量预测: predict_velocity_batch()
    """
    
    def __init__(
        self,
        model: FlowFieldPINN,
        preprocessor: Optional[DataPreprocessor] = None,
        device: str = 'cpu',
    ):
        """
        Args:
            model: 训练好的FlowFieldPINN模型
            preprocessor: 数据预处理器（归一化）
            device: 计算设备
        """
        self.model = model.to(device)
        self.model.eval()
        self.preprocessor = preprocessor
        self.device = device
        
        # 在线适应配置
        self.adapt_optimizer = None
        self.adapt_lr = 0.0001
    
    @classmethod
    def from_pretrained(
        cls,
        checkpoint_path: str,
        device: str = 'cpu',
        **model_kwargs,
    ) -> 'OceanPredictor':
        """
        从预训练检查点加载
        
        Args:
            checkpoint_path: 检查点文件路径
            device: 计算设备
            **model_kwargs: FlowFieldPINN参数
        
        Returns:
            OceanPredictor实例
        """
        checkpoint = torch.load(checkpoint_path, map_location=device)
        
        # 创建模型
        model = FlowFieldPINN(**model_kwargs)
        model.load_state_dict(checkpoint['model_state'])
        
        # 加载预处理器配置（如果存在）
        preprocessor = None
        if 'preprocessor_config' in checkpoint:
            cfg = checkpoint['preprocessor_config']
            preprocessor = DataPreprocessor(**cfg)
        
        return cls(model, preprocessor, device)
    
    @classmethod
    def create_untrained(
        cls,
        x_range: Tuple[float, float],
        y_range: Tuple[float, float],
        z_range: Tuple[float, float],
        t_range: Tuple[float, float],
        hidden_dim: int = 256,
        num_layers: int = 5,
        device: str = 'cpu',
    ) -> 'OceanPredictor':
        """
        创建未训练的预测器（用于测试或从头训练）
        
        Args:
            x_range, y_range, z_range, t_range: 坐标范围
            hidden_dim: 网络隐层宽度
            num_layers: 网络深度
            device: 计算设备
        
        Returns:
            OceanPredictor实例
        """
        model = FlowFieldPINN(hidden_dim=hidden_dim, num_layers=num_layers)
        preprocessor = DataPreprocessor(x_range, y_range, z_range, t_range)
        return cls(model, preprocessor, device)
    
    def predict_velocity(
        self,
        position: np.ndarray,
        time: float,
    ) -> np.ndarray:
        """
        预测单点流速
        
        Args:
            position: 位置 [x, y, z] (NED坐标系)
            time: 时间
        
        Returns:
            流速 [u, v, w] (m/s)
        """
        x = np.array([position[0]])
        y = np.array([position[1]])
        z = np.array([position[2]])
        t = np.array([time])
        
        u, v, w, _ = self.model.predict_numpy(x, y, z, t, self.device)
        
        return np.array([u[0], v[0], w[0]])
    
    def predict_velocity_batch(
        self,
        positions: np.ndarray,
        times: Union[float, np.ndarray],
    ) -> np.ndarray:
        """
        批量预测流速
        
        Args:
            positions: 位置数组 (N, 3)
            times: 时间，标量或数组 (N,)
        
        Returns:
            流速数组 (N, 3)
        """
        n_points = positions.shape[0]
        
        x = positions[:, 0]
        y = positions[:, 1]
        z = positions[:, 2]
        
        if isinstance(times, float):
            t = np.full(n_points, times)
        else:
            t = times
        
        u, v, w, _ = self.model.predict_numpy(x, y, z, t, self.device)
        
        return np.stack([u, v, w], axis=1)
    
    def get_flow_features(
        self,
        position: np.ndarray,
        time: float,
        include_gradient: bool = True,
        include_vorticity: bool = True,
    ) -> np.ndarray:
        """
        获取用于RL状态空间的流场特征向量
        
        Args:
            position: 位置 [x, y, z]
            time: 时间
            include_gradient: 是否包含速度梯度（9维）
            include_vorticity: 是否包含涡度（3维）
        
        Returns:
            特征向量:
            - 基础: [u, v, w] (3维)
            - +梯度: [u, v, w, ∂u/∂x, ..., ∂w/∂z] (12维)
            - +涡度: [u, v, w, 梯度, ωx, ωy, ωz] (15维)
        """
        x = torch.tensor([[position[0]]], dtype=torch.float32, device=self.device)
        y = torch.tensor([[position[1]]], dtype=torch.float32, device=self.device)
        z = torch.tensor([[position[2]]], dtype=torch.float32, device=self.device)
        t = torch.tensor([[time]], dtype=torch.float32, device=self.device)
        
        if include_gradient or include_vorticity:
            # 需要计算梯度
            features = self.model.get_flow_gradient_features(x, y, z, t)
            features = features.squeeze().detach().cpu().numpy()
            
            if not include_gradient and not include_vorticity:
                return features[:3]  # 仅速度
            elif not include_vorticity:
                return features[:12]  # 速度 + 梯度
            else:
                return features  # 完整15维
        else:
            # 仅速度
            with torch.no_grad():
                u, v, w, _ = self.model(x, y, z, t)
            return np.array([u.item(), v.item(), w.item()])
    
    def get_flow_features_batch(
        self,
        positions: np.ndarray,
        times: Union[float, np.ndarray],
    ) -> np.ndarray:
        """
        批量获取流场特征
        
        Args:
            positions: (N, 3) 位置数组
            times: 时间
        
        Returns:
            (N, 15) 特征数组
        """
        n_points = positions.shape[0]
        
        x = torch.tensor(positions[:, 0:1], dtype=torch.float32, device=self.device)
        y = torch.tensor(positions[:, 1:2], dtype=torch.float32, device=self.device)
        z = torch.tensor(positions[:, 2:3], dtype=torch.float32, device=self.device)
        
        if isinstance(times, float):
            t = torch.full((n_points, 1), times, dtype=torch.float32, device=self.device)
        else:
            t = torch.tensor(times.reshape(-1, 1), dtype=torch.float32, device=self.device)
        
        features = self.model.get_flow_gradient_features(x, y, z, t)
        return features.detach().cpu().numpy()
    
    def online_adapt(
        self,
        position: np.ndarray,
        time: float,
        measured_velocity: np.ndarray,
        n_steps: int = 1,
    ) -> float:
        """
        使用传感器测量值进行在线适应
        
        这是PINN-RL集成的核心创新点：
        - AUV运行时用DVL/ADCP测量值微调PINN
        - 使得PINN能适应新的流场条件
        
        Args:
            position: 测量位置 [x, y, z]
            time: 测量时间
            measured_velocity: 测量的流速 [u, v, w]
            n_steps: 梯度更新步数
        
        Returns:
            适应损失值
        """
        if self.adapt_optimizer is None:
            # 只微调最后一层（避免灾难性遗忘）
            # 或使用LoRA等参数高效微调方法
            self.adapt_optimizer = torch.optim.Adam(
                self.model.net[-1].parameters(),  # 仅最后一层
                lr=self.adapt_lr
            )
        
        self.model.train()
        
        x = torch.tensor([[position[0]]], dtype=torch.float32, device=self.device)
        y = torch.tensor([[position[1]]], dtype=torch.float32, device=self.device)
        z = torch.tensor([[position[2]]], dtype=torch.float32, device=self.device)
        t = torch.tensor([[time]], dtype=torch.float32, device=self.device)
        
        u_meas = torch.tensor([measured_velocity[0]], dtype=torch.float32, device=self.device)
        v_meas = torch.tensor([measured_velocity[1]], dtype=torch.float32, device=self.device)
        w_meas = torch.tensor([measured_velocity[2]], dtype=torch.float32, device=self.device)
        
        total_loss = 0.0
        for _ in range(n_steps):
            self.adapt_optimizer.zero_grad()
            
            u_pred, v_pred, w_pred, _ = self.model(x, y, z, t)
            
            loss = (
                (u_pred - u_meas) ** 2 +
                (v_pred - v_meas) ** 2 +
                (w_pred - w_meas) ** 2
            ).mean()
            
            loss.backward()
            self.adapt_optimizer.step()
            
            total_loss = loss.item()
        
        self.model.eval()
        return total_loss
    
    def reset_adaptation(self) -> None:
        """重置在线适应状态"""
        self.adapt_optimizer = None
    
    def save(self, path: str) -> None:
        """保存模型和配置"""
        state = {
            'model_state': self.model.state_dict(),
            'model_config': {
                'hidden_dim': self.model.hidden_dim,
                'num_layers': self.model.num_layers,
            },
        }
        
        if self.preprocessor:
            state['preprocessor_config'] = {
                'x_range': self.preprocessor.x_range,
                'y_range': self.preprocessor.y_range,
                'z_range': self.preprocessor.z_range,
                't_range': self.preprocessor.t_range,
                'velocity_scale': self.preprocessor.velocity_scale,
            }
        
        torch.save(state, path)
    
    def __call__(
        self,
        position: np.ndarray,
        time: float,
    ) -> np.ndarray:
        """调用接口，等同于predict_velocity"""
        return self.predict_velocity(position, time)
    
    def __repr__(self) -> str:
        return f"OceanPredictor(model={self.model}, device={self.device})"
