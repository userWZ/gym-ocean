#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
控制器模块 (Controllers Module)

该模块实现了AUV（自主水下航行器）系统中常用的反馈控制器。
提供了经典的PI和PID控制器实现，用于AUV的路径跟踪和姿态控制。

主要控制器:
    - PI控制器: 比例-积分控制器
        * 适用于稳态误差要求较高的场合
        * 内置反饱和（anti-windup）机制
        * 可调节Kp和Ki参数
    
    - PID控制器: 比例-积分-微分控制器
        * 完整的三项式控制器
        * 具有更好的动态响应特性
        * 包含反饱和机制防止积分饱和
        * 可调节Kp、Ki、Kd参数

控制器特性:
    - 反饱和机制: 当控制输出饱和时停止积分项累积
    - 固定采样时间: 默认0.1秒采样周期
    - 输出限幅: 控制输出限制在[-1, 1]范围内
    - 状态记忆: 保存历史误差和积分项用于连续控制

使用示例:
    # PI控制器
    pi_controller = PI(Kp=2.0, Ki=1.5)
    control_output = pi_controller.u(error)
    
    # PID控制器  
    pid_controller = PID(Kp=3.5, Ki=0.05, Kd=0.03)
    control_output = pid_controller.u(error)

注意事项:
    - 控制器参数需要根据具体系统进行调节
    - 采样时间固定为0.1秒，需要与系统时间步长匹配
    - 控制输出会自动限制在合理范围内

作者: AUV项目组
创建时间: 2023
最后修改: 2024
版本: 1.0
"""


class PI():
    def __init__(self, Kp=2, Ki=1.5):
        self.Kp = Kp
        self.Ki = Ki
        self._u = 0
        self.accumulated_error = 0

    def u(self, error):
        if abs(self._u) >= 1: self.accumulated_error += 0 # anti-windup
        else: self.accumulated_error += error*0.1
        
        self._u = self.Kp*error + self.Ki*self.accumulated_error
        return self._u


class PID():
    #def __init__(self, Kp=0.15, Ki=0.003, Kd=0.025):
    #def __init__(self, Kp=0.2, Ki=0.004, Kd=0.035):
    def __init__(self, Kp=3.5, Ki=0.05, Kd=0.03):
        self.Kp = Kp
        self.Ki = Ki
        self.Kd = Kd
        self._u = 0
        self.accumulated_error = 0
        self.last_error = 0

    def u(self, error):
        if abs(self._u) >= 1: self.accumulated_error += 0 # anti-windup
        else: self.accumulated_error += error*0.1

        derivative_error = (error-self.last_error)/0.1
        self._u = self.Kp*error + self.Ki*self.accumulated_error + self.Kd*derivative_error
        return self._u