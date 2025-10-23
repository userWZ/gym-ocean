#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
海底地形精确绘制模块 (Seafloor Terrain Module)

提供多种海底地形的精确生成和可视化功能：
1. 真实地形数据加载（CSV, NetCDF, GeoTIFF等）
2. 数学模型生成（分形、正弦波、高斯山等）
3. 地形特征组合（海山、海沟、大陆架等）
4. 高精度渲染和插值
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm
from mpl_toolkits.mplot3d import Axes3D
from scipy.interpolate import RectBivariateSpline, griddata
from scipy.ndimage import gaussian_filter
from typing import Tuple, Optional, Dict, List, Union
import pandas as pd


class SeafloorTerrain:
    """海底地形生成和管理类"""

    def __init__(self, x_range: Tuple[float, float] = (-100, 100),
                 y_range: Tuple[float, float] = (-100, 100),
                 base_depth: float = 100,
                 resolution: int = 100):
        """
        初始化地形参数

        Args:
            x_range: X轴范围 (min, max) [米]
            y_range: Y轴范围 (min, max) [米]
            base_depth: 基准深度 [米]
            resolution: 网格分辨率（每个方向的点数）
        """
        self.x_range = x_range
        self.y_range = y_range
        self.base_depth = base_depth
        self.resolution = resolution

        # 创建网格
        self.x = np.linspace(x_range[0], x_range[1], resolution)
        self.y = np.linspace(y_range[0], y_range[1], resolution)
        self.X, self.Y = np.meshgrid(self.x, self.y)

        # 初始化为平坦海底
        self.Z = np.ones_like(self.X) * base_depth

    def generate_flat(self) -> np.ndarray:
        """生成平坦海底"""
        self.Z = np.ones_like(self.X) * self.base_depth
        return self.Z

    def generate_slope(self, angle: float = 10, direction: str = 'north') -> np.ndarray:
        """
        生成倾斜海底

        Args:
            angle: 倾斜角度 [度]
            direction: 倾斜方向 ('north', 'south', 'east', 'west')
        """
        slope_rate = np.tan(np.radians(angle))

        if direction == 'north':
            self.Z = self.base_depth + slope_rate * (self.X - self.x_range[0])
        elif direction == 'south':
            self.Z = self.base_depth - slope_rate * (self.X - self.x_range[0])
        elif direction == 'east':
            self.Z = self.base_depth + slope_rate * (self.Y - self.y_range[0])
        elif direction == 'west':
            self.Z = self.base_depth - slope_rate * (self.Y - self.y_range[0])

        return self.Z

    def generate_sinusoidal(self, wavelength_x: float = 50, wavelength_y: float = 50,
                          amplitude: float = 10) -> np.ndarray:
        """
        生成正弦波状海底（沙波纹）

        Args:
            wavelength_x: X方向波长 [米]
            wavelength_y: Y方向波长 [米]
            amplitude: 波幅 [米]
        """
        self.Z = self.base_depth + amplitude * (
            np.sin(2 * np.pi * self.X / wavelength_x) +
            np.sin(2 * np.pi * self.Y / wavelength_y)
        ) / 2
        return self.Z

    def generate_fractal(self, octaves: int = 4, persistence: float = 0.5,
                        scale: float = 20) -> np.ndarray:
        """
        生成分形地形（更真实的海底）

        Args:
            octaves: 分形层数
            persistence: 每层衰减系数
            scale: 总体起伏高度 [米]
        """
        Z_fractal = np.zeros_like(self.X)

        for i in range(octaves):
            frequency = 2**i
            amplitude = persistence**i

            # 生成噪声
            noise_x = self.X * frequency / self.x_range[1]
            noise_y = self.Y * frequency / self.y_range[1]

            # 使用正弦函数组合模拟Perlin噪声
            noise = (np.sin(noise_x * np.pi) * np.cos(noise_y * np.pi) +
                    np.sin(noise_x * np.pi * 1.5) * np.cos(noise_y * np.pi * 1.5) +
                    np.sin(noise_x * np.pi * 2.3) * np.cos(noise_y * np.pi * 2.3)) / 3

            Z_fractal += amplitude * noise

        self.Z = self.base_depth + scale * Z_fractal
        return self.Z

    def add_seamount(self, center: Tuple[float, float], height: float,
                    radius: float, shape: str = 'gaussian') -> np.ndarray:
        """
        添加海山

        Args:
            center: 海山中心位置 (x, y)
            height: 海山高度 [米]（从海底向上）
            radius: 海山半径 [米]
            shape: 海山形状 ('gaussian', 'cone', 'plateau')
        """
        dist = np.sqrt((self.X - center[0])**2 + (self.Y - center[1])**2)

        if shape == 'gaussian':
            # 高斯形海山
            seamount = height * np.exp(-(dist**2) / (2 * (radius/3)**2))
        elif shape == 'cone':
            # 圆锥形海山
            seamount = np.where(dist < radius,
                              height * (1 - dist / radius),
                              0)
        elif shape == 'plateau':
            # 平顶海山（桌山）
            seamount = np.where(dist < radius * 0.7,
                              height,
                              np.where(dist < radius,
                                     height * (1 - (dist - radius*0.7) / (radius*0.3)),
                                     0))
        else:
            seamount = 0

        self.Z = self.Z - seamount  # 减去因为深度向下为正
        return self.Z

    def add_canyon(self, start: Tuple[float, float], end: Tuple[float, float],
                   width: float = 20, depth: float = 30) -> np.ndarray:
        """
        添加海底峡谷

        Args:
            start: 峡谷起点 (x, y)
            end: 峡谷终点 (x, y)
            width: 峡谷宽度 [米]
            depth: 峡谷深度 [米]
        """
        # 计算峡谷中心线
        x0, y0 = start
        x1, y1 = end

        # 点到线段的距离
        A = y1 - y0
        B = x0 - x1
        C = x1 * y0 - x0 * y1

        dist_to_line = np.abs(A * self.X + B * self.Y + C) / np.sqrt(A**2 + B**2)

        # 沿线段的投影位置
        t = ((self.X - x0) * (x1 - x0) + (self.Y - y0) * (y1 - y0)) / ((x1 - x0)**2 + (y1 - y0)**2)
        t = np.clip(t, 0, 1)

        # V形峡谷轮廓
        canyon_depth = np.where(dist_to_line < width/2,
                               depth * (1 - 2 * dist_to_line / width),
                               0)

        # 只在线段范围内应用峡谷
        on_segment = t * (1 - t) * 4  # 在线段两端渐变为0
        canyon_depth *= np.where(on_segment > 0.1, 1, on_segment / 0.1)

        self.Z = self.Z + canyon_depth  # 加上因为深度向下为正
        return self.Z

    def add_ridge(self, start: Tuple[float, float], end: Tuple[float, float],
                 width: float = 30, height: float = 20) -> np.ndarray:
        """
        添加海脊

        Args:
            start: 海脊起点 (x, y)
            end: 海脊终点 (x, y)
            width: 海脊宽度 [米]
            height: 海脊高度 [米]
        """
        # 类似峡谷但相反的计算
        x0, y0 = start
        x1, y1 = end

        A = y1 - y0
        B = x0 - x1
        C = x1 * y0 - x0 * y1

        dist_to_line = np.abs(A * self.X + B * self.Y + C) / np.sqrt(A**2 + B**2)

        # 高斯形海脊轮廓
        ridge_height = height * np.exp(-(dist_to_line**2) / (2 * (width/4)**2))

        # 只在线段范围内应用
        t = ((self.X - x0) * (x1 - x0) + (self.Y - y0) * (y1 - y0)) / ((x1 - x0)**2 + (y1 - y0)**2)
        t = np.clip(t, 0, 1)
        on_segment = np.sin(t * np.pi)  # 在线段两端平滑过渡

        ridge_height *= on_segment

        self.Z = self.Z - ridge_height  # 减去因为深度向下为正
        return self.Z

    def add_continental_shelf(self, position: float = 50, width: float = 30,
                            shallow_depth: float = 50, deep_depth: float = 200) -> np.ndarray:
        """
        添加大陆架

        Args:
            position: 大陆架边缘位置（X坐标）
            width: 过渡带宽度
            shallow_depth: 浅水区深度
            deep_depth: 深水区深度
        """
        # 使用sigmoid函数创建平滑过渡
        transition = 1 / (1 + np.exp(-(self.X - position) / (width / 4)))
        self.Z = shallow_depth + (deep_depth - shallow_depth) * transition
        return self.Z

    def add_noise(self, amplitude: float = 2, smoothness: float = 1) -> np.ndarray:
        """
        添加随机噪声（小尺度地形变化）

        Args:
            amplitude: 噪声幅度 [米]
            smoothness: 平滑程度（高斯滤波器标准差）
        """
        noise = np.random.randn(*self.X.shape) * amplitude
        if smoothness > 0:
            noise = gaussian_filter(noise, sigma=smoothness)
        self.Z += noise
        return self.Z

    def load_from_data(self, data: np.ndarray, x_data: Optional[np.ndarray] = None,
                      y_data: Optional[np.ndarray] = None) -> np.ndarray:
        """
        从真实数据加载地形

        Args:
            data: 深度数据矩阵
            x_data: X坐标数组
            y_data: Y坐标数组
        """
        if x_data is not None and y_data is not None:
            # 插值到目标网格
            points = np.column_stack([x_data.flatten(), y_data.flatten()])
            values = data.flatten()
            self.Z = griddata(points, values, (self.X, self.Y), method='cubic')
        else:
            # 直接使用，可能需要调整大小
            from scipy.ndimage import zoom
            zoom_factors = (self.resolution / data.shape[0],
                          self.resolution / data.shape[1])
            self.Z = zoom(data, zoom_factors, order=3)

        return self.Z

    def load_from_csv(self, filepath: str, x_col: str = 'x', y_col: str = 'y',
                     z_col: str = 'depth') -> np.ndarray:
        """
        从CSV文件加载地形数据

        Args:
            filepath: CSV文件路径
            x_col: X坐标列名
            y_col: Y坐标列名
            z_col: 深度列名
        """
        df = pd.read_csv(filepath)
        x_data = df[x_col].values
        y_data = df[y_col].values
        z_data = df[z_col].values

        # 插值到规则网格
        self.Z = griddata(
            np.column_stack([x_data, y_data]),
            z_data,
            (self.X, self.Y),
            method='cubic'
        )

        # 填充NaN值
        self.Z = np.nan_to_num(self.Z, nan=self.base_depth)
        return self.Z

    def get_depth_at_position(self, x: float, y: float) -> float:
        """
        获取指定位置的深度（双线性插值）

        Args:
            x: X坐标
            y: Y坐标

        Returns:
            深度值
        """
        # 创建插值函数
        interp = RectBivariateSpline(self.x, self.y, self.Z.T)
        return float(interp(x, y)[0, 0])

    def get_gradient(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        计算地形梯度

        Returns:
            (dZ/dx, dZ/dy) 梯度分量
        """
        dy, dx = np.gradient(self.Z, self.y[1] - self.y[0], self.x[1] - self.x[0])
        return dx, dy

    def get_slope_angle(self) -> np.ndarray:
        """
        计算坡度角

        Returns:
            坡度角矩阵 [度]
        """
        dx, dy = self.get_gradient()
        slope = np.sqrt(dx**2 + dy**2)
        angle = np.degrees(np.arctan(slope))
        return angle

    def export_to_csv(self, filepath: str):
        """导出地形数据到CSV"""
        data = []
        for i in range(self.resolution):
            for j in range(self.resolution):
                data.append([self.X[i, j], self.Y[i, j], self.Z[i, j]])

        df = pd.DataFrame(data, columns=['x', 'y', 'depth'])
        df.to_csv(filepath, index=False)


class TerrainVisualizer:
    """地形可视化工具类"""

    @staticmethod
    def plot_3d_terrain(terrain: SeafloorTerrain, ax: Optional[Axes3D] = None,
                       colormap: str = 'ocean', show_contours: bool = True,
                       alpha: float = 0.8) -> Axes3D:
        """
        绘制3D地形

        Args:
            terrain: 地形对象
            ax: matplotlib 3D轴（如果None则创建新的）
            colormap: 颜色映射
            show_contours: 是否显示等深线
            alpha: 透明度
        """
        if ax is None:
            fig = plt.figure(figsize=(12, 8))
            ax = fig.add_subplot(111, projection='3d')

        # 绘制地形表面
        surf = ax.plot_surface(terrain.X, terrain.Y, terrain.Z,
                              cmap=colormap, alpha=alpha,
                              linewidth=0, antialiased=True,
                              vmin=terrain.Z.min(), vmax=terrain.Z.max())

        # 添加等深线
        if show_contours:
            contours = ax.contour(terrain.X, terrain.Y, terrain.Z,
                                 levels=10, colors='black', alpha=0.3,
                                 linewidths=0.5)
            ax.clabel(contours, inline=True, fontsize=8)

        # 设置标签
        ax.set_xlabel('North [m]')
        ax.set_ylabel('East [m]')
        ax.set_zlabel('Depth [m]')

        # 反转Z轴
        ax.invert_zaxis()

        # 添加颜色条
        if ax.figure is not None:
            ax.figure.colorbar(surf, ax=ax, pad=0.1, label='Depth [m]')

        return ax

    @staticmethod
    def plot_2d_contour(terrain: SeafloorTerrain, ax: Optional[plt.Axes] = None,
                        levels: int = 20, show_labels: bool = True) -> plt.Axes:
        """
        绘制2D等深线图

        Args:
            terrain: 地形对象
            ax: matplotlib轴
            levels: 等深线级数
            show_labels: 是否显示深度标签
        """
        if ax is None:
            fig, ax = plt.subplots(figsize=(10, 8))

        # 绘制填充等高线
        cs = ax.contourf(terrain.X, terrain.Y, terrain.Z, levels=levels,
                        cmap='ocean', extend='both')

        # 绘制等高线
        contours = ax.contour(terrain.X, terrain.Y, terrain.Z,
                             levels=levels, colors='black', alpha=0.5,
                             linewidths=0.5)

        if show_labels:
            ax.clabel(contours, inline=True, fontsize=8, fmt='%.0fm')

        # 添加颜色条
        plt.colorbar(cs, ax=ax, label='Depth [m]')

        ax.set_xlabel('North [m]')
        ax.set_ylabel('East [m]')
        ax.set_title('Seafloor Bathymetry')
        ax.set_aspect('equal')
        ax.grid(True, alpha=0.3)

        return ax

    @staticmethod
    def plot_slope_map(terrain: SeafloorTerrain, ax: Optional[plt.Axes] = None) -> plt.Axes:
        """
        绘制坡度图

        Args:
            terrain: 地形对象
            ax: matplotlib轴
        """
        if ax is None:
            fig, ax = plt.subplots(figsize=(10, 8))

        slope = terrain.get_slope_angle()

        # 绘制坡度热力图
        im = ax.imshow(slope, extent=[terrain.x_range[0], terrain.x_range[1],
                                     terrain.y_range[0], terrain.y_range[1]],
                      origin='lower', cmap='YlOrRd', vmin=0)

        # 添加颜色条
        plt.colorbar(im, ax=ax, label='Slope Angle [degrees]')

        ax.set_xlabel('North [m]')
        ax.set_ylabel('East [m]')
        ax.set_title('Seafloor Slope Map')
        ax.grid(True, alpha=0.3)

        return ax

    @staticmethod
    def plot_cross_section(terrain: SeafloorTerrain, start: Tuple[float, float],
                          end: Tuple[float, float], num_points: int = 100,
                          ax: Optional[plt.Axes] = None) -> plt.Axes:
        """
        绘制地形剖面图

        Args:
            terrain: 地形对象
            start: 剖面起点 (x, y)
            end: 剖面终点 (x, y)
            num_points: 剖面采样点数
            ax: matplotlib轴
        """
        if ax is None:
            fig, ax = plt.subplots(figsize=(12, 4))

        # 生成剖面线上的点
        x_profile = np.linspace(start[0], end[0], num_points)
        y_profile = np.linspace(start[1], end[1], num_points)

        # 获取剖面深度
        depths = []
        for x, y in zip(x_profile, y_profile):
            depth = terrain.get_depth_at_position(x, y)
            depths.append(depth)

        # 计算距离
        distances = np.sqrt((x_profile - start[0])**2 + (y_profile - start[1])**2)

        # 绘制剖面
        ax.fill_between(distances, 0, depths, color='lightblue', alpha=0.5)
        ax.plot(distances, depths, 'b-', linewidth=2)

        # 添加海底标记
        ax.fill_between(distances, depths, np.max(depths) + 10,
                       color='brown', alpha=0.3)

        ax.set_xlabel('Distance [m]')
        ax.set_ylabel('Depth [m]')
        ax.set_title(f'Terrain Cross-Section from ({start[0]:.1f}, {start[1]:.1f}) to ({end[0]:.1f}, {end[1]:.1f})')
        ax.grid(True, alpha=0.3)
        ax.invert_yaxis()  # 深度向下

        return ax


# 预设地形生成器
class TerrainPresets:
    """预设的典型海底地形"""

    @staticmethod
    def create_abyssal_plain(x_range=(-200, 200), y_range=(-200, 200)):
        """深海平原"""
        terrain = SeafloorTerrain(x_range, y_range, base_depth=4000, resolution=100)
        terrain.generate_flat()
        terrain.add_noise(amplitude=50, smoothness=5)
        return terrain

    @staticmethod
    def create_continental_slope(x_range=(-200, 200), y_range=(-200, 200)):
        """大陆坡"""
        terrain = SeafloorTerrain(x_range, y_range, base_depth=200, resolution=100)
        terrain.add_continental_shelf(position=0, width=50,
                                     shallow_depth=50, deep_depth=500)
        terrain.add_noise(amplitude=10, smoothness=3)
        return terrain

    @staticmethod
    def create_seamount_chain(x_range=(-200, 200), y_range=(-200, 200)):
        """海山链"""
        terrain = SeafloorTerrain(x_range, y_range, base_depth=3000, resolution=150)
        terrain.generate_fractal(octaves=3, persistence=0.3, scale=200)

        # 添加多个海山
        seamounts = [
            ((-100, 0), 800, 50, 'gaussian'),
            ((-50, 30), 600, 40, 'cone'),
            ((0, -20), 1000, 60, 'plateau'),
            ((50, 10), 700, 45, 'gaussian'),
            ((100, -10), 500, 35, 'cone')
        ]

        for center, height, radius, shape in seamounts:
            terrain.add_seamount(center, height, radius, shape)

        terrain.add_noise(amplitude=20, smoothness=2)
        return terrain

    @staticmethod
    def create_submarine_canyon(x_range=(-200, 200), y_range=(-200, 200)):
        """海底峡谷"""
        terrain = SeafloorTerrain(x_range, y_range, base_depth=1000, resolution=150)
        terrain.generate_slope(angle=5, direction='north')

        # 添加主峡谷
        terrain.add_canyon((-150, -100), (150, 100), width=40, depth=200)

        # 添加支流峡谷
        terrain.add_canyon((-50, -150), (0, 0), width=20, depth=100)
        terrain.add_canyon((50, 150), (0, 0), width=20, depth=100)

        terrain.add_noise(amplitude=10, smoothness=2)
        return terrain

    @staticmethod
    def create_mid_ocean_ridge(x_range=(-200, 200), y_range=(-200, 200)):
        """洋中脊"""
        terrain = SeafloorTerrain(x_range, y_range, base_depth=2500, resolution=150)

        # 添加主脊
        terrain.add_ridge((-150, 0), (150, 0), width=60, height=800)

        # 添加转换断层
        for y in [-100, -50, 0, 50, 100]:
            terrain.add_canyon((-30, y), (30, y), width=15, depth=200)

        # 添加火山活动
        terrain.add_seamount((0, 0), 400, 30, 'cone')
        terrain.add_seamount((75, 25), 300, 25, 'cone')
        terrain.add_seamount((-75, -25), 300, 25, 'cone')

        terrain.add_noise(amplitude=30, smoothness=2)
        return terrain