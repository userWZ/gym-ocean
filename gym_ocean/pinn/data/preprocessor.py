"""
数据预处理模块

包含:
- DataPreprocessor: 数据归一化/反归一化
- SimulationDataGenerator: 从OceanEnvironment生成训练数据集
"""

from typing import Dict, Optional, Tuple
import numpy as np
import torch


class DataPreprocessor:
    """
    PINN数据预处理器
    
    功能:
    - 输入归一化（坐标映射到[-1, 1]或[0, 1]）
    - 输出归一化（速度和压力标准化）
    - 反归一化（推理时转回原始量纲）
    
    归一化对PINN训练至关重要，能加速收敛并提升稳定性。
    """
    
    def __init__(
        self,
        x_range: Tuple[float, float],
        y_range: Tuple[float, float],
        z_range: Tuple[float, float],
        t_range: Tuple[float, float],
        velocity_scale: float = 1.0,
        pressure_scale: float = 1.0,
        normalize_method: str = 'minmax',  # 'minmax' 或 'zscore'
    ):
        """
        Args:
            x_range, y_range, z_range, t_range: 各维度范围
            velocity_scale: 速度缩放因子（通常为最大速度量级）
            pressure_scale: 压力缩放因子
            normalize_method: 归一化方法
        """
        self.x_range = x_range
        self.y_range = y_range
        self.z_range = z_range
        self.t_range = t_range
        self.velocity_scale = velocity_scale
        self.pressure_scale = pressure_scale
        self.normalize_method = normalize_method
        
        # 计算各维度范围
        self.x_span = x_range[1] - x_range[0]
        self.y_span = y_range[1] - y_range[0]
        self.z_span = z_range[1] - z_range[0]
        self.t_span = t_range[1] - t_range[0]
    
    def normalize_inputs(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        z: torch.Tensor,
        t: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """将输入归一化到[-1, 1]"""
        x_norm = 2 * (x - self.x_range[0]) / self.x_span - 1
        y_norm = 2 * (y - self.y_range[0]) / self.y_span - 1
        z_norm = 2 * (z - self.z_range[0]) / self.z_span - 1
        t_norm = 2 * (t - self.t_range[0]) / self.t_span - 1
        return x_norm, y_norm, z_norm, t_norm
    
    def denormalize_inputs(
        self,
        x_norm: torch.Tensor,
        y_norm: torch.Tensor,
        z_norm: torch.Tensor,
        t_norm: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """反归一化输入"""
        x = (x_norm + 1) * self.x_span / 2 + self.x_range[0]
        y = (y_norm + 1) * self.y_span / 2 + self.y_range[0]
        z = (z_norm + 1) * self.z_span / 2 + self.z_range[0]
        t = (t_norm + 1) * self.t_span / 2 + self.t_range[0]
        return x, y, z, t
    
    def normalize_outputs(
        self,
        u: torch.Tensor,
        v: torch.Tensor,
        w: torch.Tensor,
        p: Optional[torch.Tensor] = None,
    ) -> Tuple:
        """归一化输出（速度和压力）"""
        u_norm = u / self.velocity_scale
        v_norm = v / self.velocity_scale
        w_norm = w / self.velocity_scale
        
        if p is not None:
            p_norm = p / self.pressure_scale
            return u_norm, v_norm, w_norm, p_norm
        return u_norm, v_norm, w_norm
    
    def denormalize_outputs(
        self,
        u_norm: torch.Tensor,
        v_norm: torch.Tensor,
        w_norm: torch.Tensor,
        p_norm: Optional[torch.Tensor] = None,
    ) -> Tuple:
        """反归一化输出"""
        u = u_norm * self.velocity_scale
        v = v_norm * self.velocity_scale
        w = w_norm * self.velocity_scale
        
        if p_norm is not None:
            p = p_norm * self.pressure_scale
            return u, v, w, p
        return u, v, w


class SimulationDataGenerator:
    """
    从OceanEnvironment生成PINN训练数据集
    
    支持:
    - 网格采样（固定分辨率）
    - 随机采样
    - 轨迹采样（沿AUV轨迹）
    """
    
    def __init__(
        self,
        ocean_env,
        bounds: Dict[str, Tuple[float, float]],
        time_range: Tuple[float, float] = (0, 100),
    ):
        """
        Args:
            ocean_env: OceanEnvironment实例
            bounds: 空间边界 {'x': (min, max), 'y': ..., 'z': ...}
            time_range: 时间范围
        """
        self.ocean_env = ocean_env
        self.bounds = bounds
        self.time_range = time_range
    
    def generate_grid_dataset(
        self,
        resolution: Tuple[int, int, int, int] = (20, 20, 10, 10),
    ) -> Dict[str, np.ndarray]:
        """
        生成网格数据集
        
        Args:
            resolution: (nx, ny, nz, nt) 各维度采样数
        
        Returns:
            包含坐标和流速的字典
        """
        nx, ny, nz, nt = resolution
        
        x_vals = np.linspace(self.bounds['x'][0], self.bounds['x'][1], nx)
        y_vals = np.linspace(self.bounds['y'][0], self.bounds['y'][1], ny)
        z_vals = np.linspace(self.bounds['z'][0], self.bounds['z'][1], nz)
        t_vals = np.linspace(self.time_range[0], self.time_range[1], nt)
        
        # 生成网格
        X, Y, Z, T = np.meshgrid(x_vals, y_vals, z_vals, t_vals, indexing='ij')
        
        # 展平
        x_flat = X.flatten()
        y_flat = Y.flatten()
        z_flat = Z.flatten()
        t_flat = T.flatten()
        
        # 获取流速
        n_points = len(x_flat)
        u_flat = np.zeros(n_points)
        v_flat = np.zeros(n_points)
        w_flat = np.zeros(n_points)
        
        for i in range(n_points):
            pos = np.array([x_flat[i], y_flat[i], z_flat[i]])
            vel = self.ocean_env.get_velocity(pos, time=t_flat[i])
            u_flat[i] = vel[0]
            v_flat[i] = vel[1]
            w_flat[i] = vel[2]
        
        return {
            'x': x_flat,
            'y': y_flat,
            'z': z_flat,
            't': t_flat,
            'u': u_flat,
            'v': v_flat,
            'w': w_flat,
        }
    
    def generate_random_dataset(
        self,
        n_samples: int,
        noise_std: float = 0.0,
    ) -> Dict[str, np.ndarray]:
        """
        生成随机采样数据集
        
        Args:
            n_samples: 采样点数量
            noise_std: 测量噪声标准差
        
        Returns:
            包含坐标和流速的字典
        """
        x = np.random.uniform(self.bounds['x'][0], self.bounds['x'][1], n_samples)
        y = np.random.uniform(self.bounds['y'][0], self.bounds['y'][1], n_samples)
        z = np.random.uniform(self.bounds['z'][0], self.bounds['z'][1], n_samples)
        t = np.random.uniform(self.time_range[0], self.time_range[1], n_samples)
        
        u = np.zeros(n_samples)
        v = np.zeros(n_samples)
        w = np.zeros(n_samples)
        
        for i in range(n_samples):
            pos = np.array([x[i], y[i], z[i]])
            vel = self.ocean_env.get_velocity(pos, time=t[i])
            u[i] = vel[0]
            v[i] = vel[1]
            w[i] = vel[2]
        
        # 添加噪声
        if noise_std > 0:
            u += np.random.randn(n_samples) * noise_std
            v += np.random.randn(n_samples) * noise_std
            w += np.random.randn(n_samples) * noise_std
        
        return {'x': x, 'y': y, 'z': z, 't': t, 'u': u, 'v': v, 'w': w}
    
    def to_tensors(
        self,
        data: Dict[str, np.ndarray],
        device: str = 'cpu',
    ) -> Dict[str, torch.Tensor]:
        """将NumPy数据转换为PyTorch张量"""
        return {
            k: torch.tensor(v, dtype=torch.float32).view(-1, 1).to(device)
            for k, v in data.items()
        }
    
    def save_dataset(self, data: Dict[str, np.ndarray], path: str) -> None:
        """保存数据集到文件"""
        np.savez_compressed(path, **data)
    
    @staticmethod
    def load_dataset(path: str) -> Dict[str, np.ndarray]:
        """从文件加载数据集"""
        loaded = np.load(path)
        return {k: loaded[k] for k in loaded.files}
