"""
L-BFGS 接续精化脚本：从 Adam 检查点继续 L-BFGS 精化训练
"""
import sys
import numpy as np
import torch

sys.path.insert(0, '/Users/wangzihao/Projects/gym_ocean')

from gym_ocean.pinn import (
    TidalPINN, TidalPredictor, TidalPINNTrainer,
    SWECompositeLoss, TidalCurrentGenerator,
    TidalRegionConfig, SparseBuoySampler,
)

device = 'cpu'
config = TidalRegionConfig.make_strait_scenario(max_velocity=1.2, n_buoys=5)
gen = TidalCurrentGenerator(config, spatial_variation=True, seed=42)

# 加载 Adam 训练好的模型
ckpt = torch.load('pinn/checkpoints/tidal_pinn_v2_adam.pt', map_location=device)
model = TidalPINN(hidden_dim=128, num_layers=4)
model.load_state_dict(ckpt['model_state_dict'])
print("已加载 Adam 检查点")

# 构建数据采样器
sampler = SparseBuoySampler(
    x_scale=config.x_max, y_scale=config.y_max, t_scale=50.0, device=device
)
buoy_data = gen.sample_buoys(np.linspace(0, 50, 48), noise_std=0.03)
sampler.add_buoy_data(buoy_data)

loss_fn = SWECompositeLoss(
    alpha_swe=1.0, alpha_data=10.0, alpha_bc=0.0,
    H=config.H_mean, x_scale=config.x_max, t_unit=3600.0 * 50.0
)

trainer = TidalPINNTrainer(
    model=model, loss_fn=loss_fn, sampler=sampler,
    n_collocation=3000, device=device
)

# L-BFGS 精化
trainer.train_lbfgs(n_epochs=300, lr=0.1, max_iter=20, log_interval=50,
                    save_path='pinn/checkpoints/tidal_pinn_v2')

# 保存最终模型
predictor = TidalPredictor(
    model=model, x_scale=config.x_max, y_scale=config.y_max, t_scale=50.0
)
predictor.save('pinn/checkpoints/tidal_pinn_v2_final.pt')
print("L-BFGS 精化完成，最终模型已保存")
