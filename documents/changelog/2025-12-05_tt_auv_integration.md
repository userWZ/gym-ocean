# 2025-12-05 TT_OA 模型集成（无扰动版）

## 背景
- 需求：将 `/Users/wangzihao/Projects/TT_OA/env` 的 AUV 模型接入 gym-ocean，提供与 `remus100` 类似的车辆实现。
- 约束：不引入 TT_OA 原有的水动力随机扰动，保持确定性。

## 主要改动
- 新增 `tt_auv` 车辆包，包含配置、动力学、车辆类：
  - `gym_ocean/vehicles/tt_auv/tt_auv_config.py`：静态物理参数、执行器限制、能耗系数。
  - `gym_ocean/vehicles/tt_auv/tt_auv_dynamics.py`：按 TT_OA 模型计算 6-DOF 动力学（移除随机扰动）。
  - `gym_ocean/vehicles/tt_auv/tt_auv.py`：包装 Vehicle 接口，动作裁剪、RK4 积分、roll 固定为 0，能量统计。
- 注册与导出：
  - `gym_ocean/vehicles/__init__.py`：`VEHICLE_REGISTRY` 增加 `tt_auv`，补充车辆信息。
  - `gym_ocean/config/defaults.yaml`：默认配置注释列出新车型。
  - `gym_ocean/__init__.py`：顶层导出 `TTAUV`/`TTAUVConfig`。
- 移除随机扰动逻辑，确保动力学完全确定性。

## 使用方式
1. 配置选择：
   - 将 `vehicle.type` 设为 `tt_auv`。
2. 动作/状态：
   - 动作 `[thrust(0~1), rudder(-1~1), elevator(-1~1)]`。
   - 状态 `[x,y,z,phi,theta,psi,u,v,w,p,q,r]`，roll 固定 0。
3. 能量统计：`vehicle.get_energy_stats()` 返回当前/平均功率与累计能量。

## 测试
- 本地快速验证：`MPLCONFIGDIR=/tmp/mpl python - <<'PY' ...` 实例化并 step，一步后状态形状 `(12,)` 且数值有限（仅有 fontconfig 缓存警告，可通过设置可写缓存目录解决）。

## 注意事项
- 未引入 TT_OA 的随机模糊因子；若后续需要扰动，可在 config/dynamics 中按需扩展。
- 仍使用简易能耗模型，若需要与真实硬件一致可再替换。 
