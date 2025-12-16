"""
SensorSystem - Handles sensor operations for PathColav3d
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from ...utils import geomutils as geom

if TYPE_CHECKING:
    from ...config import EnvConfig


class SensorSystem:
    """
    管理传感器系统的运行

    负责:
    - 传感器扫描方向的配置
    - 附近障碍物的检测
    - 声纳读数的更新
    - 障碍物距离计算
    """

    def __init__(self, config: 'EnvConfig'):
        """
        初始化传感器系统

        Args:
            config: EnvConfig 实例
        """
        sonar = config.sonar
        
        self.sensor_suite = (sonar.horizontal_beams, sonar.vertical_beams)
        self.sensor_span = [sonar.horizontal_span, sonar.vertical_span]
        self.sonar_range = sonar.range
        self.sensor_frequency = sonar.frequency
        self.step_size = config.step_size

        # 计算传感器扫描方向
        max_horizontal_angle = self.sensor_span[0] / 2  # 水平扫描角度
        max_vertical_angle = self.sensor_span[1] / 2    # 垂直扫描角度

        self.sectors_horizontal = np.linspace(
            -max_horizontal_angle * np.pi / 180,
            max_horizontal_angle * np.pi / 180,
            self.sensor_suite[0]
        )
        self.sectors_vertical = np.linspace(
            -max_vertical_angle * np.pi / 180,
            max_vertical_angle * np.pi / 180,
            self.sensor_suite[1]
        )

        # 传感器更新步长
        self.update_sensor_step = 1 / (self.step_size * self.sensor_frequency)

        # 传感器读数缓存
        self.sensor_readings = np.zeros(shape=self.sensor_suite, dtype=float)
        self.nearby_obstacles = []

    def reset(self) -> None:
        """重置传感器状态，清空读数和附近障碍物缓存。"""
        self.sensor_readings = np.zeros(shape=self.sensor_suite, dtype=float)
        self.nearby_obstacles = []

    def update_nearby_obstacles(self, vessel, obstacles):
        """
        更新附近障碍物列表

        只考虑在传感器范围内或可能发生碰撞的障碍物

        Args:
            vessel: AUV对象
            obstacles: 所有障碍物列表
        """
        self.nearby_obstacles = []
        for obstacle in obstacles:
            distance_vec_NED = obstacle.position - vessel.position
            distance = np.linalg.norm(distance_vec_NED)

            # 转换到AUV本体坐标系
            distance_vec_BODY = np.transpose(
                geom.Rzyx(*vessel.attitude)
            ).dot(distance_vec_NED)

            heading_angle_BODY = np.arctan2(
                distance_vec_BODY[1], distance_vec_BODY[0]
            )
            pitch_angle_BODY = np.arctan2(
                distance_vec_BODY[2],
                np.sqrt(distance_vec_BODY[0]**2 + distance_vec_BODY[1]**2)
            )

            # 检查障碍物是否在声纳扫描范围内
            in_sonar_range = (
                distance - vessel.safety_radius - obstacle.radius <= self.sonar_range and
                abs(heading_angle_BODY) <= self.sensor_span[0] * np.pi / 180 and
                abs(pitch_angle_BODY) <= self.sensor_span[1] * np.pi / 180
            )

            # 或者检查是否在碰撞范围内
            in_collision_range = distance <= obstacle.radius + vessel.safety_radius

            if in_sonar_range or in_collision_range:
                self.nearby_obstacles.append(obstacle)

    def update_sensor_readings(self, vessel):
        """
        更新声纳传感器读数

        计算每个传感器扫描方向上的障碍物接近度

        Args:
            vessel: AUV对象
        """
        self.sensor_readings = np.zeros(shape=self.sensor_suite, dtype=float)

        for obstacle in self.nearby_obstacles:
            for i in range(self.sensor_suite[0]):
                alpha = vessel.heading + self.sectors_horizontal[i]  # 水平扫描角
                for j in range(self.sensor_suite[1]):
                    beta = vessel.pitch + self.sectors_vertical[j]   # 垂直扫描角
                    _, closeness = self.calculate_object_distance(
                        vessel.position, alpha, beta, obstacle
                    )
                    # 取多个障碍物中最近的距离
                    self.sensor_readings[j, i] = max(
                        closeness, self.sensor_readings[j, i]
                    )

    def calculate_object_distance(self, vessel_position, alpha, beta, obstacle):
        """
        使用解析几何计算射线与球体障碍物的交点距离。

        射线方程: P(t) = O + t * D, t >= 0
        球体方程: |P - C|^2 = r^2

        代入得: |O + t*D - C|^2 = r^2
        展开: t^2|D|^2 + 2t*D·(O-C) + |O-C|^2 - r^2 = 0

        这是关于 t 的一元二次方程:
        a = |D|^2 = 1 (单位方向向量)
        b = 2 * D · (O - C)
        c = |O - C|^2 - r^2

        判别式 Δ = b^2 - 4ac
        - Δ < 0: 无交点
        - Δ >= 0: t = (-b - sqrt(Δ)) / 2a (取较小正根)

        Args:
            vessel_position: AUV位置 [x, y, z]
            alpha: 水平角度 (rad)
            beta: 垂直角度 (rad)
            obstacle: 障碍物对象

        Returns:
            s: 到障碍物的距离 (无交点则返回 sonar_range)
            closeness: 接近度（0-1，1表示最近）
        """
        # 射线原点 O
        O = np.asarray(vessel_position)

        # 射线方向向量 D (单位向量)
        cos_beta = np.cos(beta)
        D = np.array([
            np.cos(alpha) * cos_beta,
            np.sin(alpha) * cos_beta,
            -np.sin(beta)
        ])

        # 球心 C 和半径 r
        C = np.asarray(obstacle.position)
        r = obstacle.radius

        # 计算 O - C
        OC = O - C

        # 一元二次方程系数 (a = 1 因为 D 是单位向量)
        b = 2.0 * np.dot(D, OC)
        c = np.dot(OC, OC) - r * r

        # 判别式
        discriminant = b * b - 4.0 * c

        if discriminant < 0:
            # 无交点
            s = self.sonar_range
        else:
            # 计算最近交点 (取较小的正根)
            sqrt_disc = np.sqrt(discriminant)
            t1 = (-b - sqrt_disc) / 2.0
            t2 = (-b + sqrt_disc) / 2.0

            if t1 >= 0:
                s = t1
            elif t2 >= 0:
                # 射线起点在球内，取远端交点
                s = t2
            else:
                # 交点都在射线反方向
                s = self.sonar_range

            # 限制在声纳范围内
            s = min(s, self.sonar_range)

        # 计算接近度
        closeness = np.clip(1.0 - (s / self.sonar_range), 0.0, 1.0)
        return s, closeness

    def get_sensor_readings(self):
        """返回当前传感器读数"""
        return self.sensor_readings

    def get_nearby_obstacles(self):
        """返回附近障碍物列表"""
        return self.nearby_obstacles

    def check_collision(self, vessel):
        """
        检查是否发生碰撞

        Args:
            vessel: AUV对象

        Returns:
            bool: 是否碰撞
        """
        for obstacle in self.nearby_obstacles:
            distance = np.linalg.norm(obstacle.position - vessel.position)
            if distance <= obstacle.radius + vessel.safety_radius:
                return True
        return False