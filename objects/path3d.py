import sys
import os
# 添加项目根目录到Python路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import numpy.linalg as linalg
import matplotlib.pyplot as plt
from utils import geomutils as geom

from scipy.optimize import fminbound
from mpl_toolkits.mplot3d import Axes3D


class Path3D():
    """
    三维路径处理类
    
    用于AUV路径跟踪任务的三维路径建模和管理。该类基于航点序列构建连续的参数化路径，
    支持路径上任意点的计算、最近点查找、方向角获取等功能。
    
    路径建模方法：
    - 分段线性插值：航点间使用直线连接
    - 参数化表示：使用弧长参数s ∈ [0, L]，其中L为路径总长度
    - 球坐标角度：每段路径计算方位角(azimuth)和仰角(elevation)
    
    坐标系约定：
    - x轴：北向（North）
    - y轴：东向（East） 
    - z轴：下向（Down），负值表示上升
    
    属性：
        waypoints (ndarray): 航点坐标数组，形状为(N, 3)
        nwaypoints (int): 航点数量
        segment_lengths (ndarray): 各段路径长度数组
        length (float): 路径总长度 [m]
        azimuth_angles (ndarray): 各段方位角数组 [rad]
        elevation_angles (ndarray): 各段仰角数组 [rad]
    """
    def __init__(self, waypoints):
        """
        初始化三维路径对象
        
        Args:
            waypoints (list or ndarray): 航点列表，每个航点为[x, y, z]坐标
                例如：[[0,0,0], [100,50,-10], [200,0,-20]]
        """
        self.waypoints = np.array(waypoints)              # 航点坐标矩阵(N×3)
        self.nwaypoints = len(waypoints)                  # 航点总数
        self.segment_lengths = self._get_path_lengths()   # 计算各段长度
        self.length = np.sum(self.segment_lengths)        # 路径总长度
        self.azimuth_angles = np.array([])               # 方位角数组（初始化为空）
        self.elevation_angles = np.array([])             # 仰角数组（初始化为空）

        # 计算参数化路径的角度参数
        self._get_parametric_params()


    def __call__(self, s):
        """
        根据弧长参数计算路径上的点坐标
        
        使用参数化表示计算路径上任意位置的三维坐标。通过弧长参数s，
        首先确定所在的路径段，然后使用该段的方向角进行几何计算。
        
        计算公式（球坐标转换）：
        - x = x₀ + d·cos(α)·cos(β)  (北向分量)
        - y = y₀ + d·sin(α)·cos(β)  (东向分量)
        - z = z₀ - d·sin(β)         (下向分量，负号因为β>0表示下潜)
        
        Args:
            s (float): 弧长参数 [m]，范围 [0, self.length]
                s=0 对应起始点，s=self.length 对应终点
        
        Returns:
            ndarray: 路径上对应点的三维坐标 [x, y, z]
        
        注意：
            - 如果s超出[0, length]范围，会返回最近端点的坐标
            - 该方法使AUV可以通过单一参数s跟踪整条路径
        """
        # 确定弧长参数s所在的路径段
        seg_start, seg_index = self._get_segment_start(s)
        
        # 获取该段的方向角
        alpha = self.azimuth_angles[seg_index]    # 方位角（水平面投影角度）
        beta = self.elevation_angles[seg_index]   # 仰角（垂直方向角度）
        
        # 计算在当前段内的距离
        seg_distance = s - seg_start
        
        # 获取该段起始点坐标
        x_start, y_start, z_start = self.waypoints[seg_index]

        # 使用球坐标几何关系计算目标点坐标
        x = x_start + seg_distance * np.cos(alpha) * np.cos(beta)  # 北向位移
        y = y_start + seg_distance * np.sin(alpha) * np.cos(beta)  # 东向位移
        z = z_start - seg_distance * np.sin(beta)                  # 垂向位移（负号表示下潜）

        return np.array([x, y, z])


    def _get_segment_start(self, s):
        """
        根据弧长参数确定所在路径段
        
        通过累积各段长度，找到弧长参数s所对应的路径段索引和该段的起始位置。
        这是路径参数化的核心方法，用于将全局弧长参数映射到具体的路径段。
        
        Args:
            s (float): 弧长参数 [m]
        
        Returns:
            tuple: (seg_start, seg_index)
                - seg_start (float): 所在路径段的起始弧长位置
                - seg_index (int): 路径段索引（0到nwaypoints-2）
        
        算法逻辑：
            遍历各段长度，累积长度直到找到包含s的路径段
        """
        seg_start = 0  # 当前段的起始弧长位置
        
        # 遍历所有路径段
        for i, sl in enumerate(self.segment_lengths):
            # 检查弧长参数s是否在当前段内
            if s <= seg_start + sl:
                return seg_start, i
            else:
                # 累积到下一段的起始位置
                seg_start += sl
        
        # 如果s超出路径范围，返回最后一段的信息
        return seg_start, i


    def _get_parametric_params(self):
        """
        计算参数化路径的方向角参数
        
        为每个路径段计算方位角和仰角，这些角度用于参数化路径表示。
        方向角的计算基于相邻航点间的方向向量，使用球坐标系表示法。
        
        计算方法：
        1. 计算各段的单位方向向量
        2. 从方向向量计算球坐标角度：
           - 方位角α = arctan2(dy, dx)：水平面内相对于北向的角度
           - 仰角β = arctan2(-dz, √(dx²+dy²))：相对于水平面的角度
        3. 使用SSA函数将角度归一化到[-π, π]范围
        
        角度定义：
        - α = 0：正北方向
        - α = π/2：正东方向
        - β > 0：下潜方向
        - β < 0：上升方向
        
        注意：z轴向下为正，因此使用-dz计算仰角
        """
        # 计算相邻航点间的位移向量
        diff = np.diff(self.waypoints, axis=0)  # 形状为(nwaypoints-1, 3)
        
        # 为每个路径段计算方向角
        for i in range(self.nwaypoints - 1):
            # 计算单位方向向量（归一化到单位长度）
            derivative = diff[i] / self.segment_lengths[i]
            
            # 计算方位角：水平面内的角度（北向为0°，东向为90°）
            alpha = np.arctan2(derivative[1], derivative[0])
            
            # 计算仰角：垂直方向角度（水平为0°，向下为正）
            # 使用-derivative[2]是因为z轴向下为正，但仰角向下应为正值
            horizontal_distance = np.sqrt(derivative[0]**2 + derivative[1]**2)
            beta = np.arctan2(-derivative[2], horizontal_distance)
            
            # 将角度归一化到[-π, π]范围并添加到角度数组
            self.azimuth_angles = np.append(self.azimuth_angles, geom.ssa(alpha))
            self.elevation_angles = np.append(self.elevation_angles, geom.ssa(beta))


    def plot_path(self):
        """
        绘制三维路径可视化图
        
        生成路径的三维可视化图形，用于路径验证和调试。
        通过在路径上密集采样点来绘制平滑的路径曲线。
        
        Returns:
            matplotlib.axes.Axes3D: 三维坐标轴对象，可用于进一步的图形定制
        
        绘图特性：
        - 采样点数：10000个点，确保路径显示平滑
        - 坐标轴：x(北), y(东), z(下)
        - 可与其他3D对象（如障碍物、AUV轨迹）叠加显示
        """
        # 初始化坐标列表
        x = []
        y = []
        z = []
        
        # 在路径上均匀采样10000个点
        s = np.linspace(0, self.length, 10000)
        
        # 计算每个采样点的坐标
        for ds in s:
            point = self(ds)  # 调用__call__方法获取坐标
            x.append(point[0])
            y.append(point[1])
            z.append(point[2])

        # 创建三维图形并绘制路径
        ax = plt.axes(projection='3d')
        ax.plot(x, y, z, 'b-', linewidth=2, label='Reference Path')
        ax.set_xlabel('North [m]')
        ax.set_ylabel('East [m]')
        ax.set_zlabel('Down [m]')
        ax.legend()
        
        return ax
    
    
    def get_closest_s(self, position):
        """
        查找给定位置在路径上的最近弧长参数
        
        使用数值优化方法找到路径上距离给定位置最近的点对应的弧长参数s。
        这对于路径跟踪控制中的横向误差计算非常重要。
        
        算法：使用Brent方法进行一维优化，最小化距离函数
        目标函数：||path(s) - position||₂
        
        Args:
            position (array-like): 目标位置坐标 [x, y, z]
        
        Returns:
            float: 最近点对应的弧长参数s [m]
        
        优化参数：
        - 搜索范围：[0, self.length]
        - 容差：1e-6（高精度）
        - 最大函数评估次数：10000（防止无限循环）
        
        应用场景：
        - 计算AUV与参考路径的横向偏差
        - 路径跟踪控制器的误差计算
        - 路径进度评估
        """
        # 使用Brent方法优化距离函数
        s = fminbound(lambda s: np.linalg.norm(self(s) - position),
                    x1=0, x2=self.length, xtol=1e-6,
                    maxfun=10000)
        return s


    def get_closest_point(self, position):
        """
        查找路径上距离给定位置最近的点坐标
        
        结合get_closest_s()和__call__()方法，直接返回路径上最近点的坐标。
        这是路径跟踪中常用的辅助方法。
        
        Args:
            position (array-like): 目标位置坐标 [x, y, z]
        
        Returns:
            ndarray: 路径上最近点的坐标 [x, y, z]
        
        应用：
        - 可视化AUV相对于参考路径的位置
        - 计算横向偏差向量
        - 路径跟踪性能评估
        """
        # 首先找到最近点对应的弧长参数
        s = self.get_closest_s(position)
        
        # 然后计算该弧长参数对应的路径坐标
        return self(s)


    def _get_path_lengths(self):
        """
        计算各路径段的长度
        
        基于欧几里得距离计算相邻航点间的直线距离，这些长度用于
        路径参数化和弧长参数的计算。
        
        Returns:
            ndarray: 各段路径长度数组，形状为(nwaypoints-1,)
        
        计算公式：
            length_i = √[(x_{i+1}-x_i)² + (y_{i+1}-y_i)² + (z_{i+1}-z_i)²]
        
        注意：
        - 路径段数 = 航点数 - 1
        - 所有长度均为非负值
        - 总路径长度 = 所有段长度之和
        """
        # 计算相邻航点间的位移向量
        diff = np.diff(self.waypoints, axis=0)  # 形状：(nwaypoints-1, 3)
        
        # 计算每段的欧几里得距离
        seg_lengths = np.sqrt(np.sum(diff**2, axis=1))
        
        return seg_lengths

    
    def get_endpoint(self):
        """
        获取路径终点坐标
        
        返回路径的最后一个点的坐标，相当于调用self(self.length)。
        这是一个便利方法，用于获取路径的目标终点。
        
        Returns:
            ndarray: 路径终点坐标 [x, y, z]
        
        应用场景：
        - 检查AUV是否到达目标点
        - 计算任务完成度
        - 路径规划验证
        """
        return self(self.length)

    
    def get_direction_angles(self, s):
        """
        获取路径上指定位置的方向角
        
        返回弧长参数s对应位置的路径方向角，包括方位角和仰角。
        这些角度用于AUV的姿态控制和路径跟踪。
        
        Args:
            s (float): 弧长参数 [m]
        
        Returns:
            tuple: (azimuth_angle, elevation_angle)
                - azimuth_angle (float): 方位角 [rad]，范围[-π, π]
                - elevation_angle (float): 仰角 [rad]，范围[-π, π]
        
        角度含义：
        - 方位角：水平面内相对于北向的角度
          * 0：正北
          * π/2：正东  
          * π/-π：正南
          * -π/2：正西
        - 仰角：相对于水平面的角度
          * 0：水平
          * >0：下潜
          * <0：上升
        
        应用：
        - AUV航向控制参考
        - 俯仰角控制参考
        - 路径切线方向计算
        """
        # 确定弧长参数s所在的路径段索引
        _, seg_index = self._get_segment_start(s)
        
        # 返回该段对应的方向角
        return self.azimuth_angles[seg_index], self.elevation_angles[seg_index]


def generate_random_waypoints(nwaypoints):
    """
    生成随机三维航点序列
    
    创建一个随机的三维路径航点序列，用于AUV路径跟踪训练和测试。
    路径从原点开始，通过随机方向和距离生成后续航点，形成自然的
    三维路径轨迹。
    
    Args:
        nwaypoints (int): 航点总数（包括起始点）
    
    Returns:
        list: 航点列表，每个航点为numpy数组 [x, y, z]
    
    路径生成特性：
    - 起始点：固定在原点 [0, 0, 0]
    - 方向角分布：正态分布，标准差限制在±30°内
    - 段长度：50-100米的均匀随机分布
    - 路径平滑性：通过小的角度变化确保路径连续性
    
    算法步骤：
    1. 从当前航点开始
    2. 随机生成方位角和仰角（高斯分布）
    3. 随机生成段长度（均匀分布）
    4. 使用球坐标几何计算下个航点坐标
    5. 重复直到生成足够的航点
    
    统计特性：
    - 方位角：μ=0, σ=π/12 (约±15°)
    - 仰角：μ=0, σ=π/12 (约±15°)
    - 段长度：[50, 100)米均匀分布
    
    应用场景：
    - 强化学习训练场景生成
    - 路径跟踪算法测试
    - 仿真环境的路径多样化
    """
    # 初始化航点列表，起始点为原点
    waypoints = [np.array([0, 0, 0])]
    
    # 逐个生成后续航点
    for i in range(nwaypoints - 1):
        # 生成随机方向角（限制在合理范围内以确保路径平滑）
        # 方位角：水平面内的偏转角度，标准差为π/12（约15°）
        azimuth = np.random.normal(0, 0.5) * np.pi/6
        
        # 仰角：垂直方向的偏转角度，标准差为π/12（约15°）
        elevation = np.random.normal(0, 0.5) * np.pi/6
        
        # 生成随机段长度（50-100米）
        dist = np.random.randint(50, 100)

        # 使用球坐标几何关系计算新航点坐标
        # 从当前航点沿指定方向和距离计算下个航点
        x = waypoints[i][0] + dist * np.cos(azimuth) * np.cos(elevation)  # 北向分量
        y = waypoints[i][1] + dist * np.sin(azimuth) * np.cos(elevation)  # 东向分量  
        z = waypoints[i][2] - dist * np.sin(elevation)                    # 下向分量（负号表示elevation>0时下潜）
        
        # 创建新航点并添加到列表
        wp = np.array([x, y, z])
        waypoints.append(wp)
    
    return waypoints
