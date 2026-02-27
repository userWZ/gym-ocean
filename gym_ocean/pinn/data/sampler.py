"""
PINN训练采样器

生成PINN训练所需的各类采样点:
- PDE域内点（计算Navier-Stokes残差）
- 边界点（满足边界条件）
- 初值点（时间初始条件）
- 观测数据点（仿真或真实数据）

采样策略:
- 均匀随机采样
- 拉丁超立方采样（LHS）
- 自适应采样（高残差区域加密）
"""

from typing import Dict, List, Optional, Tuple, Union
import numpy as np
import torch


class TrainingSampler:
    """
    PINN训练采样点生成器
    
    负责生成三类采样点:
    1. PDE采样点: 域内随机点，用于计算PDE残差
    2. 边界采样点: 边界面上的点，用于满足边界条件
    3. 数据采样点: 来自仿真或观测的数据点
    """
    
    def __init__(
        self,
        x_range: Tuple[float, float],
        y_range: Tuple[float, float],
        z_range: Tuple[float, float],
        t_range: Tuple[float, float],
        device: str = 'cpu',
    ):
        """
        初始化采样器
        
        Args:
            x_range: x坐标范围 (min, max)
            y_range: y坐标范围 (min, max)
            z_range: z坐标范围 (min, max)
            t_range: 时间范围 (min, max)
            device: 计算设备
        """
        self.x_range = x_range
        self.y_range = y_range
        self.z_range = z_range
        self.t_range = t_range
        self.device = device
    
    def sample_pde_points(
        self,
        n_points: int,
        method: str = 'uniform',
    ) -> Dict[str, torch.Tensor]:
        """
        生成PDE域内采样点
        
        Args:
            n_points: 采样点数量
            method: 采样方法 ('uniform', 'lhs')
        
        Returns:
            包含 x, y, z, t 坐标的字典
        """
        if method == 'lhs':
            points = self._latin_hypercube_sample(n_points, 4)
            # 缩放到目标范围
            x = points[:, 0] * (self.x_range[1] - self.x_range[0]) + self.x_range[0]
            y = points[:, 1] * (self.y_range[1] - self.y_range[0]) + self.y_range[0]
            z = points[:, 2] * (self.z_range[1] - self.z_range[0]) + self.z_range[0]
            t = points[:, 3] * (self.t_range[1] - self.t_range[0]) + self.t_range[0]
        else:
            # 均匀随机采样
            x = torch.rand(n_points, 1) * (self.x_range[1] - self.x_range[0]) + self.x_range[0]
            y = torch.rand(n_points, 1) * (self.y_range[1] - self.y_range[0]) + self.y_range[0]
            z = torch.rand(n_points, 1) * (self.z_range[1] - self.z_range[0]) + self.z_range[0]
            t = torch.rand(n_points, 1) * (self.t_range[1] - self.t_range[0]) + self.t_range[0]
        
        return {
            'x': x.to(self.device),
            'y': y.to(self.device),
            'z': z.to(self.device),
            't': t.to(self.device),
        }
    
    def sample_boundary_points(
        self,
        n_points: int,
        boundary_type: str = 'box',
    ) -> Dict[str, torch.Tensor]:
        """
        生成边界采样点
        
        Args:
            n_points: 每个边界面的采样点数
            boundary_type: 边界类型 ('box', 'inlet_outlet')
        
        Returns:
            包含 x, y, z, t 和边界值 u_bc, v_bc, w_bc 的字典
        """
        all_points = {
            'x': [], 'y': [], 'z': [], 't': [],
            'u_bc': [], 'v_bc': [], 'w_bc': [],
        }
        
        n_per_face = n_points // 6 + 1
        
        # 6个面的采样
        faces = [
            ('x', self.x_range[0], 'min'),  # x_min面
            ('x', self.x_range[1], 'max'),  # x_max面
            ('y', self.y_range[0], 'min'),  # y_min面
            ('y', self.y_range[1], 'max'),  # y_max面
            ('z', self.z_range[0], 'min'),  # z_min面（海面）
            ('z', self.z_range[1], 'max'),  # z_max面（海底）
        ]
        
        for axis, value, side in faces:
            pts = self._sample_face(axis, value, n_per_face)
            
            # 边界条件（默认无滑移: u=v=w=0）
            # 可根据需要修改，如入流边界
            u_bc = torch.zeros(n_per_face, 1)
            v_bc = torch.zeros(n_per_face, 1)
            w_bc = torch.zeros(n_per_face, 1)
            
            # 入流边界示例：y_max面设置入射流
            if axis == 'y' and side == 'max':
                u_bc = 0.5 * torch.ones(n_per_face, 1)  # 0.5 m/s入射
            
            all_points['x'].append(pts['x'])
            all_points['y'].append(pts['y'])
            all_points['z'].append(pts['z'])
            all_points['t'].append(pts['t'])
            all_points['u_bc'].append(u_bc)
            all_points['v_bc'].append(v_bc)
            all_points['w_bc'].append(w_bc)
        
        # 合并所有边界点
        return {
            'x': torch.cat(all_points['x']).to(self.device),
            'y': torch.cat(all_points['y']).to(self.device),
            'z': torch.cat(all_points['z']).to(self.device),
            't': torch.cat(all_points['t']).to(self.device),
            'u_bc': torch.cat(all_points['u_bc']).to(self.device),
            'v_bc': torch.cat(all_points['v_bc']).to(self.device),
            'w_bc': torch.cat(all_points['w_bc']).to(self.device),
        }
    
    def sample_initial_points(
        self,
        n_points: int,
    ) -> Dict[str, torch.Tensor]:
        """
        生成初值条件点（t=t_min）
        
        Args:
            n_points: 采样点数量
        
        Returns:
            包含 x, y, z, t 和初值 u0, v0, w0 的字典
        """
        x = torch.rand(n_points, 1) * (self.x_range[1] - self.x_range[0]) + self.x_range[0]
        y = torch.rand(n_points, 1) * (self.y_range[1] - self.y_range[0]) + self.y_range[0]
        z = torch.rand(n_points, 1) * (self.z_range[1] - self.z_range[0]) + self.z_range[0]
        t = torch.full((n_points, 1), self.t_range[0])  # t=0
        
        # 初值条件（静止状态）
        u0 = torch.zeros(n_points, 1)
        v0 = torch.zeros(n_points, 1)
        w0 = torch.zeros(n_points, 1)
        
        return {
            'x': x.to(self.device),
            'y': y.to(self.device),
            'z': z.to(self.device),
            't': t.to(self.device),
            'u0': u0.to(self.device),
            'v0': v0.to(self.device),
            'w0': w0.to(self.device),
        }
    
    def sample_data_points_from_simulation(
        self,
        ocean_env,
        n_points: int,
        noise_std: float = 0.0,
    ) -> Dict[str, torch.Tensor]:
        """
        从OceanEnvironment仿真中采样数据点
        
        Args:
            ocean_env: OceanEnvironment实例
            n_points: 采样点数量
            noise_std: 测量噪声标准差
        
        Returns:
            包含 x, y, z, t 和观测值 u, v, w 的字典
        """
        # 随机采样点
        x_np = np.random.uniform(self.x_range[0], self.x_range[1], n_points)
        y_np = np.random.uniform(self.y_range[0], self.y_range[1], n_points)
        z_np = np.random.uniform(self.z_range[0], self.z_range[1], n_points)
        t_np = np.random.uniform(self.t_range[0], self.t_range[1], n_points)
        
        # 从仿真获取流速
        u_list, v_list, w_list = [], [], []
        for i in range(n_points):
            pos = np.array([x_np[i], y_np[i], z_np[i]])
            vel = ocean_env.get_velocity(pos, time=t_np[i])
            u_list.append(vel[0])
            v_list.append(vel[1])
            w_list.append(vel[2])
        
        u_np = np.array(u_list)
        v_np = np.array(v_list)
        w_np = np.array(w_list)
        
        # 添加测量噪声
        if noise_std > 0:
            u_np += np.random.randn(n_points) * noise_std
            v_np += np.random.randn(n_points) * noise_std
            w_np += np.random.randn(n_points) * noise_std
        
        return {
            'x': torch.tensor(x_np, dtype=torch.float32).view(-1, 1).to(self.device),
            'y': torch.tensor(y_np, dtype=torch.float32).view(-1, 1).to(self.device),
            'z': torch.tensor(z_np, dtype=torch.float32).view(-1, 1).to(self.device),
            't': torch.tensor(t_np, dtype=torch.float32).view(-1, 1).to(self.device),
            'u': torch.tensor(u_np, dtype=torch.float32).view(-1, 1).to(self.device),
            'v': torch.tensor(v_np, dtype=torch.float32).view(-1, 1).to(self.device),
            'w': torch.tensor(w_np, dtype=torch.float32).view(-1, 1).to(self.device),
        }
    
    def _sample_face(
        self,
        fixed_axis: str,
        fixed_value: float,
        n_points: int,
    ) -> Dict[str, torch.Tensor]:
        """在指定坐标面上采样"""
        if fixed_axis == 'x':
            x = torch.full((n_points, 1), fixed_value)
            y = torch.rand(n_points, 1) * (self.y_range[1] - self.y_range[0]) + self.y_range[0]
            z = torch.rand(n_points, 1) * (self.z_range[1] - self.z_range[0]) + self.z_range[0]
        elif fixed_axis == 'y':
            x = torch.rand(n_points, 1) * (self.x_range[1] - self.x_range[0]) + self.x_range[0]
            y = torch.full((n_points, 1), fixed_value)
            z = torch.rand(n_points, 1) * (self.z_range[1] - self.z_range[0]) + self.z_range[0]
        else:  # z
            x = torch.rand(n_points, 1) * (self.x_range[1] - self.x_range[0]) + self.x_range[0]
            y = torch.rand(n_points, 1) * (self.y_range[1] - self.y_range[0]) + self.y_range[0]
            z = torch.full((n_points, 1), fixed_value)
        
        t = torch.rand(n_points, 1) * (self.t_range[1] - self.t_range[0]) + self.t_range[0]
        
        return {'x': x, 'y': y, 'z': z, 't': t}
    
    def _latin_hypercube_sample(
        self,
        n_samples: int,
        n_dims: int,
    ) -> torch.Tensor:
        """
        拉丁超立方采样
        
        更均匀地覆盖采样空间
        """
        samples = np.zeros((n_samples, n_dims))
        
        for dim in range(n_dims):
            # 分层随机采样
            strata = np.linspace(0, 1, n_samples + 1)
            for i in range(n_samples):
                samples[i, dim] = np.random.uniform(strata[i], strata[i + 1])
            # 打乱
            np.random.shuffle(samples[:, dim])
        
        return torch.tensor(samples, dtype=torch.float32)
    
    def get_training_batch(
        self,
        n_pde: int = 1000,
        n_bc: int = 200,
        n_ic: int = 100,
        ocean_env=None,
        n_data: int = 500,
        noise_std: float = 0.05,
    ) -> Dict[str, Dict[str, torch.Tensor]]:
        """
        获取一个完整的训练批次
        
        Args:
            n_pde: PDE点数量
            n_bc: 边界点数量
            n_ic: 初值点数量
            ocean_env: 仿真环境（可选）
            n_data: 数据点数量
            noise_std: 数据噪声
        
        Returns:
            包含所有采样点的字典
        """
        batch = {
            'pde': self.sample_pde_points(n_pde),
            'bc': self.sample_boundary_points(n_bc),
            'ic': self.sample_initial_points(n_ic),
        }
        
        if ocean_env is not None:
            batch['data'] = self.sample_data_points_from_simulation(
                ocean_env, n_data, noise_std
            )
        
        return batch
