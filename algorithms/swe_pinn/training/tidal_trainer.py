"""
TidalPINNTrainer - 浅水方程 PINN 训练器

实现两阶段训练策略:
  阶段 1: Adam 优化器（快速收敛到合理区域）
  阶段 2: L-BFGS 优化器（精细化，找到更精确的局部最优）

同时支持在线数据同化（增量微调）。
"""

import os
import time
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.optim as optim

from ..models.tidal_pinn import TidalPINN
from ..models.swe_losses import SWECompositeLoss
from ..data.sparse_sampler import SparseBuoySampler


class TidalPINNTrainer:
    """
    潮流 PINN 两阶段训练器

    训练流程（每个 epoch）:
      1. 从 sampler 随机采样配置点 → 计算 SWE 残差损失
      2. 取全部稀疏测量数据 → 计算数据拟合损失
      3. 边界条件（可选）
      4. 反向传播 + 优化
    """

    def __init__(
        self,
        model: TidalPINN,
        loss_fn: SWECompositeLoss,
        sampler: SparseBuoySampler,
        n_collocation: int = 2000,
        boundary_tensors: Optional[Dict[str, torch.Tensor]] = None,
        device: str = "cpu",
    ):
        """
        Args:
            model: TidalPINN 实例
            loss_fn: SWECompositeLoss 实例
            sampler: SparseBuoySampler（含稀疏测量数据）
            n_collocation: 每个 epoch 采样的配置点数
            device: 训练设备
        """
        self.model = model.to(device)
        self.loss_fn = loss_fn.to(device)
        self.sampler = sampler
        self.n_collocation = n_collocation
        self.boundary_tensors = boundary_tensors or {}
        self.device = device

        self.history: Dict[str, List[float]] = {
            "total": [],
            "swe": [],
            "data": [],
            "bc": [],
        }

    def _compute_bc_loss(self) -> Optional[torch.Tensor]:
        """
        计算边界损失。

        当前第一阶段仅默认支持开边界弱监督：
          - open_x/open_y/open_t/open_u/open_v

        若未来补充与真值一致的岸线无穿透条件，可额外提供：
          - coast_x/coast_y/coast_t
        """
        terms = []

        if {"open_x", "open_y", "open_t", "open_u", "open_v"}.issubset(self.boundary_tensors):
            u_open, v_open, _ = self.model(
                self.boundary_tensors["open_x"],
                self.boundary_tensors["open_y"],
                self.boundary_tensors["open_t"],
            )
            open_loss = torch.mean(
                (u_open - self.boundary_tensors["open_u"]) ** 2
                + (v_open - self.boundary_tensors["open_v"]) ** 2
            )
            terms.append(open_loss)

        if {"coast_x", "coast_y", "coast_t"}.issubset(self.boundary_tensors):
            _, v_coast, _ = self.model(
                self.boundary_tensors["coast_x"],
                self.boundary_tensors["coast_y"],
                self.boundary_tensors["coast_t"],
            )
            coast_loss = torch.mean(v_coast ** 2)
            terms.append(coast_loss)

        if not terms:
            return None

        return sum(terms) / len(terms)

    def _compute_total_loss(
        self,
        data_tensors: Dict[str, torch.Tensor],
        col_pts: Dict[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        """
        计算一个 mini-batch 的所有损失

        Args:
            data_tensors: 来自 sampler.get_tensors() 的测量数据
            col_pts: 来自 sampler.sample_collocation_points() 的配置点

        Returns:
            损失字典
        """
        # 1. SWE 残差（配置点，无监督）
        derivs = self.model.compute_derivatives(
            col_pts["x"], col_pts["y"], col_pts["t"]
        )

        # 2. 数据点预测（稀疏测量，有监督）
        u_pred, v_pred, _ = self.model(
            data_tensors["x"], data_tensors["y"], data_tensors["t"]
        )

        # 3. 合并损失
        losses = self.loss_fn(
            derivs=derivs,
            u_pred_data=u_pred,
            v_pred_data=v_pred,
            u_meas=data_tensors["u"],
            v_meas=data_tensors["v"],
            bc_loss=self._compute_bc_loss(),
        )

        return losses

    def train_adam(
        self,
        n_epochs: int = 2000,
        lr: float = 1e-3,
        lr_decay_step: int = 500,
        lr_decay_gamma: float = 0.5,
        log_interval: int = 100,
        save_path: Optional[str] = None,
    ) -> None:
        """
        阶段 1：Adam 优化（快速粗优化）

        Args:
            n_epochs: 训练轮数
            lr: 初始学习率
            lr_decay_step: 学习率衰减步数
            lr_decay_gamma: 学习率衰减系数
            log_interval: 日志打印间隔
            save_path: 中间检查点保存路径
        """
        optimizer = optim.Adam(self.model.parameters(), lr=lr)
        scheduler = optim.lr_scheduler.StepLR(
            optimizer, step_size=lr_decay_step, gamma=lr_decay_gamma
        )

        data_tensors = self.sampler.get_tensors(normalize=True)
        print(f"\n--- Adam 训练开始 ---")
        print(f"观测点数: {self.sampler.n_observations} "
              f"（浮标: {self.sampler.n_buoy_obs}, DVL: {self.sampler.n_dvl_obs}）")
        print(f"配置点数: {self.n_collocation}")
        print(f"Epochs: {n_epochs}, lr: {lr}\n")

        t0 = time.time()
        for epoch in range(n_epochs):
            self.model.train()
            optimizer.zero_grad()

            # 随机采样配置点
            col_pts = self.sampler.sample_collocation_points(
                n_points=self.n_collocation
            )

            losses = self._compute_total_loss(data_tensors, col_pts)
            losses["total"].backward()

            # 梯度裁剪（防止不稳定）
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()

            # 记录历史
            for k in self.history:
                if k in losses:
                    self.history[k].append(losses[k].item())

            # 日志
            if (epoch + 1) % log_interval == 0 or epoch == 0:
                elapsed = time.time() - t0
                lr_now = optimizer.param_groups[0]["lr"]
                print(
                    f"[Adam {epoch+1:5d}/{n_epochs}] "
                    f"total={losses['total'].item():.4f}  "
                    f"swe={losses['swe'].item():.4f}  "
                    f"data={losses['data'].item():.4f}  "
                    f"lr={lr_now:.2e}  "
                    f"time={elapsed:.1f}s"
                )

        print(f"\nAdam 训练完成，耗时 {time.time()-t0:.1f}s")
        if save_path:
            self.save(save_path + "_adam.pt")

    def train_lbfgs(
        self,
        n_epochs: int = 500,
        lr: float = 0.1,
        max_iter: int = 20,
        log_interval: int = 50,
        save_path: Optional[str] = None,
    ) -> None:
        """
        阶段 2：L-BFGS 精细化（二阶优化，提升精度）

        Args:
            n_epochs: 训练轮数
            lr: L-BFGS 学习率（通常 0.1~1.0）
            max_iter: 每次 L-BFGS 内部迭代数
            log_interval: 日志间隔
            save_path: 检查点保存路径
        """
        optimizer = optim.LBFGS(
            self.model.parameters(),
            lr=lr,
            max_iter=max_iter,
            line_search_fn="strong_wolfe",
        )

        data_tensors = self.sampler.get_tensors(normalize=True)
        col_pts = self.sampler.sample_collocation_points(
            n_points=self.n_collocation,
        )

        print(f"\n--- L-BFGS 训练开始 ---")
        t0 = time.time()

        for epoch in range(n_epochs):
            self.model.train()

            def closure():
                optimizer.zero_grad()
                losses = self._compute_total_loss(data_tensors, col_pts)
                losses["total"].backward()
                return losses["total"]

            optimizer.step(closure)

            if (epoch + 1) % log_interval == 0 or epoch == 0:
                self.model.eval()
                with torch.enable_grad():
                    losses = self._compute_total_loss(data_tensors, col_pts)
                print(
                    f"[L-BFGS {epoch+1:4d}/{n_epochs}] "
                    f"total={losses['total'].item():.5f}  "
                    f"swe={losses['swe'].item():.5f}  "
                    f"data={losses['data'].item():.5f}  "
                    f"time={time.time()-t0:.1f}s"
                )

        print(f"\nL-BFGS 训练完成，耗时 {time.time()-t0:.1f}s")
        if save_path:
            self.save(save_path + "_lbfgs.pt")

    def online_update(
        self,
        new_x: float,
        new_y: float,
        new_t: float,
        new_u: float,
        new_v: float,
        n_steps: int = 5,
        lr: float = 1e-4,
    ) -> float:
        """
        在线数据同化：用新测量快速微调 PINN

        Args:
            new_x, new_y, new_t: 新测量的位置和时间
            new_u, new_v: 新测量的流速
            n_steps: 微调步数（通常 5~20）
            lr: 微调学习率（远小于初始 lr）

        Returns:
            微调后的数据损失值
        """
        # 添加新测量到 sampler
        self.sampler.add_dvl_measurement(new_x, new_y, new_t, new_u, new_v)

        # 全网络微调（不只是最后一层）
        optimizer = optim.Adam(self.model.parameters(), lr=lr)
        data_tensors = self.sampler.get_tensors(normalize=True)

        final_loss = 0.0
        self.model.train()
        for _ in range(n_steps):
            optimizer.zero_grad()
            col_pts = self.sampler.sample_collocation_points(
                n_points=200,  # 在线更新用更少配置点
            )
            losses = self._compute_total_loss(data_tensors, col_pts)
            losses["total"].backward()
            optimizer.step()
            final_loss = losses["data"].item()

        return final_loss

    def save(self, path: str) -> None:
        """保存模型检查点"""
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
        torch.save({
            "model_state_dict": self.model.state_dict(),
            "history": self.history,
        }, path)
        print(f"模型已保存至: {path}")

    def load(self, path: str) -> None:
        """加载模型检查点"""
        ckpt = torch.load(path, map_location=self.device)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.history = ckpt.get("history", self.history)
        print(f"模型已从 {path} 加载")
