import sys
import os
# 添加项目根目录到Python路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from utils import geomutils as geom
import matplotlib.pyplot as plt

from scipy.signal import medfilt

class Current():
    """
    海洋洋流模拟类
    
    用于在AUV仿真中创建和管理三维海洋洋流。该类实现了一个随机洋流模型，
    能够模拟真实海洋环境中洋流的动态变化特性。
    
    主要功能：
    - 洋流速度的随机演化（基于随机过程）
    - NED坐标系到机体坐标系的洋流速度转换
    - 考虑AUV姿态变化对洋流感知的影响
    
    坐标系说明：
    - NED坐标系：北-东-下坐标系（North-East-Down）
    - 机体坐标系：以AUV质心为原点的坐标系
    
    属性：
        mu (float): 洋流阻尼系数，控制洋流速度变化的平滑程度
        Vmin (float): 最小洋流速度 [m/s]
        Vmax (float): 最大洋流速度 [m/s] 
        Vc (float): 当前洋流速度大小 [m/s]
        alpha (float): 洋流水平方向角 [rad]，0表示正北方向
        beta (float): 洋流垂直方向角 [rad]，正值表示向下
        t_step (float): 仿真时间步长 [s]
    """
    def __init__(self, mu, Vmin, Vmax, Vc_init, alpha_init, beta_init, t_step):
        """
        初始化洋流对象
        
        Args:
            mu (float): 洋流阻尼系数，通常在0.1-0.5范围内
            Vmin (float): 最小洋流速度 [m/s]
            Vmax (float): 最大洋流速度 [m/s]
            Vc_init (float): 初始洋流速度大小 [m/s]
            alpha_init (float): 初始水平方向角 [rad]
            beta_init (float): 初始垂直方向角 [rad]
            t_step (float): 仿真时间步长 [s]
        """
        self.mu = mu                # 洋流阻尼系数，控制洋流变化的时间常数
        self.Vmin = Vmin           # 最小洋流速度，防止洋流过小
        self.Vmax = Vmax           # 最大洋流速度，防止洋流过大
        self.Vc = Vc_init          # 当前洋流速度大小
        self.alpha = alpha_init    # 洋流水平方向角（相对于北向的角度）
        self.beta = beta_init      # 洋流垂直方向角（俯仰角）
        self.t_step = t_step       # 时间步长

    
    def __call__(self, state):
        """
        计算机体坐标系下的洋流速度
        
        将NED坐标系下的洋流速度转换为AUV机体坐标系下的速度，
        考虑AUV当前的姿态（欧拉角）和角速度的影响。
        
        Args:
            state (ndarray): AUV状态向量 [x,y,z,φ,θ,ψ,u,v,w,p,q,r]
                - state[3:6]: 欧拉角 [φ(roll), θ(pitch), ψ(yaw)] [rad]
                - state[9:12]: 机体角速度 [p,q,r] [rad/s]
        
        Returns:
            ndarray: 机体坐标系下的6DOF洋流速度 [u_c,v_c,w_c,0,0,0]
                - 前3个分量为线速度，后3个为角速度（洋流不产生角速度）
        """
        # 提取AUV姿态信息
        phi = state[3]      # 横滚角 (roll)
        theta = state[4]    # 俯仰角 (pitch) 
        psi = state[5]      # 偏航角 (yaw)
        omega_body = state[9:12]  # 机体角速度向量 [p,q,r]

        # 步骤1: 在NED坐标系中构造洋流速度向量
        # 基于球坐标系公式将洋流参数转换为笛卡尔坐标
        vel_current_NED = np.array([
            self.Vc * np.cos(self.alpha) * np.cos(self.beta),  # 北向分量 (North)
            self.Vc * np.sin(self.beta),                       # 东向分量 (East)
            self.Vc * np.sin(self.alpha) * np.cos(self.beta)   # 下向分量 (Down)
        ])
        
        # 步骤2: 坐标系转换 - NED到机体坐标系
        # 使用旋转矩阵的转置（即逆矩阵）进行坐标变换
        vel_current_BODY = np.transpose(geom.Rzyx(phi, theta, psi)).dot(vel_current_NED)
        
        # 步骤3: 计算洋流加速度（考虑机体旋转效应）
        # 当AUV旋转时，固定洋流在机体系中的表现会发生变化
        # 使用 -ω × v_c 公式计算这种变化率
        vel_current_BODY_dot = -geom.S_skew(omega_body).dot(vel_current_BODY)

        # 步骤4: 构造6DOF洋流速度向量
        # 洋流只影响线速度，不产生角速度
        nu_c = np.array([*vel_current_BODY, 0, 0, 0])           # [u_c, v_c, w_c, 0, 0, 0]
        # nu_c_dot = np.array([*vel_current_BODY_dot, 0, 0, 0])   # 洋流加速度（备用）

        return nu_c


    def sim(self):
        """
        模拟洋流动态演化
        
        使用一阶随机微分方程模拟洋流速度的时间演化：
        dVc/dt = -μ*Vc + w(t)
        
        其中：
        - μ: 阻尼系数，使洋流趋向平衡
        - w(t): 白噪声，模拟环境扰动
        
        该模型具有以下特性：
        1. 自然的速度约束（通过边界条件）
        2. 随机扰动模拟真实海洋的不确定性
        3. 平滑的时间演化（通过低通滤波）
        
        注意：此方法在每个仿真时间步被调用一次
        """
        # 生成标准正态分布的随机扰动
        w = np.random.normal(0, 1)
        
        # 边界约束逻辑：防止洋流速度超出物理合理范围
        # 当接近边界且扰动会进一步推向边界时，停止变化
        if (self.Vc >= self.Vmax and w >= 0) or (self.Vc <= self.Vmin and w <= 0):
            Vc_dot = 0  # 在边界处且扰动朝向边界外时，速度变化率为0
        else:
            # 标准的一阶随机微分方程
            Vc_dot = -self.mu * self.Vc + w
        
        # 数值积分：欧拉法更新洋流速度
        # 注释掉的直接更新方法：self.Vc += Vc_dot*self.t_step
        Vc = self.Vc + Vc_dot * self.t_step
        
        # 低通滤波平滑洋流变化，避免突变
        # 使用加权平均：99%旧值 + 1%新值
        # 这相当于一个时间常数约为100*t_step的低通滤波器
        self.Vc = 0.99 * self.Vc + 0.01 * Vc
        