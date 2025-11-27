import numpy as np
import matplotlib.pyplot as plt
from enum import Enum

from mpl_toolkits.mplot3d import Axes3D


class MovementPattern(Enum):
    STATIC = "static"
    LINEAR = "linear"
    CIRCULAR = "circular"
    RANDOM_WALK = "random_walk"
    OSCILLATING = "oscillating"


class Obstacle():
    def __init__(self, radius, position, movement_pattern=MovementPattern.STATIC,
                 velocity=None, movement_params=None):
        """
        初始化障碍物

        Args:
            radius: 障碍物半径
            position: 初始位置 [x, y, z]
            movement_pattern: 运动模式 (MovementPattern枚举)
            velocity: 速度向量 [vx, vy, vz] 或标量速度
            movement_params: 运动参数字典，根据运动模式不同而不同
        """
        self.position = np.array(position, dtype=float)
        self.initial_position = np.copy(self.position)
        self.radius = radius
        self.observed = False
        self.collided = False

        # 运动相关属性
        self.movement_pattern = movement_pattern
        self.time = 0.0

        # 根据运动模式设置参数
        self._setup_movement(velocity, movement_params)

    def _setup_movement(self, velocity, movement_params):
        """设置运动参数"""
        if movement_params is None:
            movement_params = {}

        self.movement_params = movement_params

        if self.movement_pattern == MovementPattern.STATIC:
            self.velocity = np.zeros(3)

        elif self.movement_pattern == MovementPattern.LINEAR:
            if velocity is None:
                velocity = [1.0, 0.0, 0.0]  # 默认x方向运动
            if np.isscalar(velocity):
                # 如果是标量，随机选择方向
                direction = np.random.randn(3)
                direction = direction / np.linalg.norm(direction)
                self.velocity = direction * velocity
            else:
                self.velocity = np.array(velocity, dtype=float)

        elif self.movement_pattern == MovementPattern.CIRCULAR:
            self.velocity_magnitude = velocity if velocity is not None else 1.0
            self.radius_circular = movement_params.get('radius', 10.0)
            self.axis = np.array(movement_params.get('axis', [0, 0, 1]), dtype=float)  # 默认绕z轴
            self.axis = self.axis / np.linalg.norm(self.axis)  # 归一化
            self.center = np.array(movement_params.get('center', self.initial_position), dtype=float)
            # 计算初始相位
            self.phase = 0.0

        elif self.movement_pattern == MovementPattern.RANDOM_WALK:
            self.velocity_magnitude = velocity if velocity is not None else 1.0
            self.change_direction_interval = movement_params.get('change_interval', 5.0)
            self.last_direction_change = 0.0
            # 初始随机方向
            direction = np.random.randn(3)
            self.velocity = direction / np.linalg.norm(direction) * self.velocity_magnitude

        elif self.movement_pattern == MovementPattern.OSCILLATING:
            if velocity is None:
                velocity = [1.0, 0.0, 0.0]
            self.velocity_amplitude = np.array(velocity, dtype=float)
            self.frequency = movement_params.get('frequency', 0.5)
            self.phase_offset = movement_params.get('phase_offset', 0.0)

    def update(self, dt):
        """
        更新障碍物位置

        Args:
            dt: 时间步长
        """
        self.time += dt

        if self.movement_pattern == MovementPattern.STATIC:
            # 静态障碍物不移动
            pass

        elif self.movement_pattern == MovementPattern.LINEAR:
            # 线性运动
            self.position += self.velocity * dt

        elif self.movement_pattern == MovementPattern.CIRCULAR:
            # 圆形运动
            angle = self.velocity_magnitude * self.time / self.radius_circular + self.phase

            # 创建与轴垂直的两个向量用于圆形运动
            if abs(self.axis[0]) < 0.9:
                u = np.cross(self.axis, [1, 0, 0])
            else:
                u = np.cross(self.axis, [0, 1, 0])
            u = u / np.linalg.norm(u)
            v = np.cross(self.axis, u)

            # 计算圆形轨迹上的位置
            offset = self.radius_circular * (u * np.cos(angle) + v * np.sin(angle))
            self.position = self.center + offset

        elif self.movement_pattern == MovementPattern.RANDOM_WALK:
            # 随机游走
            if self.time - self.last_direction_change >= self.change_direction_interval:
                # 改变方向
                direction = np.random.randn(3)
                self.velocity = direction / np.linalg.norm(direction) * self.velocity_magnitude
                self.last_direction_change = self.time

            self.position += self.velocity * dt

        elif self.movement_pattern == MovementPattern.OSCILLATING:
            # 振荡运动
            offset = self.velocity_amplitude * np.sin(2 * np.pi * self.frequency * self.time + self.phase_offset)
            self.position = self.initial_position + offset


    def return_plot_variables(self):
        u, v = np.mgrid[0:2*np.pi:20j, 0:np.pi:10j]
        x = self.position[0] + self.radius*np.cos(u)*np.sin(v)
        y = self.position[1] + self.radius*np.sin(u)*np.sin(v)
        z = self.position[2] + self.radius*np.cos(v)
        return [x,y,z]


if __name__ == "__main__":
    fig = plt.figure()
    ax = fig.add_axes(Axes3D(fig))
    o1 = Obstacle(3, [0,0,0])
    ax.plot_surface(*o1.return_plot_variables())
    o2 = Obstacle(5, [10,0,0])
    ax.plot_surface(*o2.return_plot_variables(), color='r')
    ax.set_xlim([-20,20])
    ax.set_ylim([-20,20])
    ax.set_zlim([-20,20])
    plt.show()
