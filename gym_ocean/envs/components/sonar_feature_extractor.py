"""
SonarFeatureExtractor - 从声纳数据和地形中提取关键特征

将高维声纳网格(15x15=225维)压缩为语义特征(~20维)，
同时整合地形信息，更适合RL训练。
"""

import numpy as np
from dataclasses import dataclass
from typing import Optional, Tuple


@dataclass
class SonarFeatureConfig:
    """声纳特征提取配置"""
    # 扇区划分
    n_horizontal_sectors: int = 6  # 水平方向扇区数
    n_vertical_sectors: int = 3    # 垂直方向扇区数

    # 距离阈值
    near_threshold: float = 5.0    # 近距离阈值 (m)
    mid_threshold: float = 10.0    # 中距离阈值 (m)

    # 归一化参数
    max_obstacle_distance: float = 30.0  # 最大障碍物距离
    max_terrain_distance: float = 50.0   # 最大地形距离
    max_gradient: float = 1.0            # 最大地形梯度

    # 地形采样
    terrain_sample_radius: float = 10.0  # 地形采样半径 (m)
    terrain_sample_points: int = 8       # 地形采样点数


class SonarFeatureExtractor:
    """
    声纳特征提取器

    从原始声纳网格和地形数据中提取关键特征:
    - 障碍物特征: 最近距离、方向、扇区分布、密度
    - 地形特征: 海底/海面距离、梯度、粗糙度
    """

    # 特征维度常量
    N_OBSTACLE_FEATURES = 12
    N_TERRAIN_FEATURES = 8
    N_TOTAL_FEATURES = N_OBSTACLE_FEATURES + N_TERRAIN_FEATURES  # 20

    def __init__(self, config: Optional[SonarFeatureConfig] = None):
        """
        初始化特征提取器

        Args:
            config: 特征提取配置，使用默认值如果未提供
        """
        self.config = config or SonarFeatureConfig()

        # 缓存上一帧数据用于计算变化率
        self._prev_altitude = None
        self._prev_time = None

    def get_feature_size(self) -> int:
        """返回特征向量维度"""
        return self.N_TOTAL_FEATURES

    def extract_features(
        self,
        sensor_readings: np.ndarray,
        vessel_position: np.ndarray,
        vessel_attitude: np.ndarray,
        terrain,
        sonar_range: float,
        sensor_span: Tuple[float, float],
        dt: float = 0.1
    ) -> np.ndarray:
        """
        提取声纳和地形特征

        Args:
            sensor_readings: 声纳网格数据 (n_vertical, n_horizontal)，值为接近度[0,1]
            vessel_position: AUV位置 [x, y, z]
            vessel_attitude: AUV姿态 [roll, pitch, yaw]
            terrain: 地形对象 (Terrain类实例或None)
            sonar_range: 声纳最大探测距离
            sensor_span: 传感器扫描范围 [horizontal_deg, vertical_deg]
            dt: 时间步长

        Returns:
            features: 特征向量 (N_TOTAL_FEATURES,)
        """
        features = np.zeros(self.N_TOTAL_FEATURES, dtype=np.float32)
        cfg = self.config

        # === 障碍物特征 (0-11) ===
        obstacle_features = self._extract_obstacle_features(
            sensor_readings, sonar_range, sensor_span
        )
        features[:self.N_OBSTACLE_FEATURES] = obstacle_features

        # === 地形特征 (12-19) ===
        terrain_features = self._extract_terrain_features(
            vessel_position, vessel_attitude, terrain, dt
        )
        features[self.N_OBSTACLE_FEATURES:] = terrain_features

        return features

    def _extract_obstacle_features(
        self,
        sensor_readings: np.ndarray,
        sonar_range: float,
        sensor_span: Tuple[float, float]
    ) -> np.ndarray:
        """
        提取障碍物相关特征

        Args:
            sensor_readings: 声纳接近度网格 [0,1]，1表示最近
            sonar_range: 声纳最大距离
            sensor_span: 扫描范围 [h_deg, v_deg]

        Returns:
            features: 障碍物特征向量 (12,)
        """
        features = np.zeros(self.N_OBSTACLE_FEATURES, dtype=np.float32)
        cfg = self.config

        # 将接近度转换为距离
        # closeness = 1 - distance/sonar_range, 所以 distance = (1 - closeness) * sonar_range
        distances = (1.0 - sensor_readings) * sonar_range

        n_v, n_h = sensor_readings.shape

        # 1. 最近障碍物距离 (1维)
        min_distance = distances.min()
        features[0] = np.clip(min_distance / cfg.max_obstacle_distance, 0, 1)

        # 2. 最近障碍物方向 (2维: azimuth, elevation)
        min_idx = np.unravel_index(distances.argmin(), distances.shape)
        v_idx, h_idx = min_idx

        # 计算方向角 (归一化到[-1, 1])
        h_angle = (h_idx / (n_h - 1) - 0.5) * 2  # -1 (左) 到 1 (右)
        v_angle = (v_idx / (n_v - 1) - 0.5) * 2  # -1 (上) 到 1 (下)
        features[1] = h_angle
        features[2] = v_angle

        # 3. 6扇区最小距离 (6维)
        # 扇区: 前左、前中、前右、后左、后中、后右
        sector_distances = self._compute_sector_distances(distances, sonar_range)
        features[3:9] = sector_distances

        # 4. 障碍物密度 (2维: 近距离、中距离)
        near_count = np.sum(distances < cfg.near_threshold)
        mid_count = np.sum((distances >= cfg.near_threshold) & (distances < cfg.mid_threshold))
        total_cells = distances.size

        features[9] = near_count / total_cells   # 近距离密度
        features[10] = mid_count / total_cells   # 中距离密度

        # 5. 前方通行空间 (1维)
        # 计算前方中央区域的平均距离
        h_center = n_h // 2
        v_center = n_v // 2
        h_range = max(1, n_h // 4)
        v_range = max(1, n_v // 4)

        forward_region = distances[
            v_center - v_range:v_center + v_range + 1,
            h_center - h_range:h_center + h_range + 1
        ]
        forward_clearance = forward_region.min()
        features[11] = np.clip(forward_clearance / cfg.max_obstacle_distance, 0, 1)

        return features

    def _compute_sector_distances(
        self,
        distances: np.ndarray,
        sonar_range: float
    ) -> np.ndarray:
        """
        计算6个扇区的最小距离

        扇区划分 (从AUV视角):
        [前左] [前中] [前右]
        [后左] [后中] [后右]

        Args:
            distances: 距离网格
            sonar_range: 声纳最大距离

        Returns:
            sector_distances: 6个扇区的归一化最小距离
        """
        n_v, n_h = distances.shape
        cfg = self.config

        # 水平3分: 左(0-1/3), 中(1/3-2/3), 右(2/3-1)
        h_splits = [0, n_h // 3, 2 * n_h // 3, n_h]
        # 垂直2分: 上/前(0-1/2), 下/后(1/2-1)
        v_splits = [0, n_v // 2, n_v]

        sector_distances = np.zeros(6, dtype=np.float32)

        for i, (v_start, v_end) in enumerate(zip(v_splits[:-1], v_splits[1:])):
            for j, (h_start, h_end) in enumerate(zip(h_splits[:-1], h_splits[1:])):
                sector = distances[v_start:v_end, h_start:h_end]
                if sector.size > 0:
                    min_dist = sector.min()
                else:
                    min_dist = sonar_range

                sector_idx = i * 3 + j
                sector_distances[sector_idx] = np.clip(
                    min_dist / cfg.max_obstacle_distance, 0, 1
                )

        return sector_distances

    def _extract_terrain_features(
        self,
        vessel_position: np.ndarray,
        vessel_attitude: np.ndarray,
        terrain,
        dt: float
    ) -> np.ndarray:
        """
        提取地形相关特征

        Args:
            vessel_position: AUV位置 [x, y, z]
            vessel_attitude: AUV姿态 [roll, pitch, yaw]
            terrain: 地形对象
            dt: 时间步长

        Returns:
            features: 地形特征向量 (8,)
        """
        features = np.zeros(self.N_TERRAIN_FEATURES, dtype=np.float32)
        cfg = self.config

        x, y, z = vessel_position
        roll, pitch, yaw = vessel_attitude

        # 当前深度 (z为负值，越深越负)
        current_depth = -z  # 转为正值深度

        if terrain is None:
            # 无地形数据时返回默认值
            features[0] = 1.0  # 假设海底很远
            features[1] = np.clip(current_depth / cfg.max_terrain_distance, 0, 1)  # 海面距离
            features[5] = np.clip(current_depth / cfg.max_terrain_distance, 0, 1)  # 深度归一化
            return features

        # 1. 海底距离 (1维)
        seafloor_depth = terrain.get_depth_at_position(x, y)
        seafloor_distance = seafloor_depth - current_depth  # 正值表示在海底上方
        features[0] = np.clip(seafloor_distance / cfg.max_terrain_distance, -1, 1)

        # 2. 海面距离 (1维)
        surface_distance = current_depth  # 距海面距离就是当前深度
        features[1] = np.clip(surface_distance / cfg.max_terrain_distance, 0, 1)

        # 3. 前方地形梯度 (2维: 前进方向, 横向)
        gradient_forward, gradient_lateral = self._compute_terrain_gradient(
            x, y, yaw, terrain
        )
        features[2] = np.clip(gradient_forward / cfg.max_gradient, -1, 1)
        features[3] = np.clip(gradient_lateral / cfg.max_gradient, -1, 1)

        # 4. 地形粗糙度 (1维)
        roughness = self._compute_terrain_roughness(x, y, terrain)
        features[4] = np.clip(roughness / cfg.max_terrain_distance, 0, 1)

        # 5. 深度归一化 (1维)
        features[5] = np.clip(current_depth / cfg.max_terrain_distance, 0, 1)

        # 6. 高度变化率 (1维)
        altitude = seafloor_distance  # 距海底高度
        if self._prev_altitude is not None and dt > 0:
            altitude_rate = (altitude - self._prev_altitude) / dt
            features[6] = np.clip(altitude_rate / 2.0, -1, 1)  # 假设最大2m/s
        self._prev_altitude = altitude

        # 7. 垂直方向最小间隙 (1维)
        # min(距海面, 距海底)
        min_vertical_clearance = min(surface_distance, max(0, seafloor_distance))
        features[7] = np.clip(min_vertical_clearance / cfg.max_terrain_distance, 0, 1)

        return features

    def _compute_terrain_gradient(
        self,
        x: float,
        y: float,
        yaw: float,
        terrain
    ) -> Tuple[float, float]:
        """
        计算地形梯度

        Args:
            x, y: 当前位置
            yaw: 航向角
            terrain: 地形对象

        Returns:
            (gradient_forward, gradient_lateral): 前进方向和横向梯度
        """
        delta = self.config.terrain_sample_radius / 2

        # 当前深度
        depth_center = terrain.get_depth_at_position(x, y)

        # 前进方向采样点
        x_forward = x + delta * np.cos(yaw)
        y_forward = y + delta * np.sin(yaw)
        depth_forward = terrain.get_depth_at_position(x_forward, y_forward)

        # 横向采样点 (右侧)
        x_lateral = x + delta * np.cos(yaw + np.pi/2)
        y_lateral = y + delta * np.sin(yaw + np.pi/2)
        depth_lateral = terrain.get_depth_at_position(x_lateral, y_lateral)

        # 梯度 = 深度变化 / 距离 (正值表示前方变深/下坡)
        gradient_forward = (depth_forward - depth_center) / delta
        gradient_lateral = (depth_lateral - depth_center) / delta

        return gradient_forward, gradient_lateral

    def _compute_terrain_roughness(
        self,
        x: float,
        y: float,
        terrain
    ) -> float:
        """
        计算局部地形粗糙度 (深度标准差)

        Args:
            x, y: 当前位置
            terrain: 地形对象

        Returns:
            roughness: 局部地形粗糙度
        """
        cfg = self.config
        radius = cfg.terrain_sample_radius
        n_samples = cfg.terrain_sample_points

        # 环形采样
        angles = np.linspace(0, 2 * np.pi, n_samples, endpoint=False)
        depths = []

        for angle in angles:
            sample_x = x + radius * np.cos(angle)
            sample_y = y + radius * np.sin(angle)
            depth = terrain.get_depth_at_position(sample_x, sample_y)
            depths.append(depth)

        # 粗糙度 = 深度标准差
        return np.std(depths)

    def reset(self):
        """重置内部状态 (新episode时调用)"""
        self._prev_altitude = None
        self._prev_time = None
