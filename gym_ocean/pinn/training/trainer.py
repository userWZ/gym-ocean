"""
PINN训练器

实现两阶段优化策略:
1. Adam预热阶段: 快速降低损失
2. L-BFGS精调阶段: 精确收敛

支持:
- 自动混合精度（AMP）
- 学习率调度
- 早停
- TensorBoard日志
- 检查点保存/恢复
"""

from typing import Callable, Dict, Optional, Tuple
import time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter

from ..models import FlowFieldPINN
from ..models.losses import CompositeLoss
from ..data.sampler import TrainingSampler


class PINNTrainer:
    """
    PINN训练器
    
    示例:
        >>> pinn = FlowFieldPINN(hidden_dim=256)
        >>> sampler = TrainingSampler(...)
        >>> trainer = PINNTrainer(pinn, sampler)
        >>> trainer.train(n_epochs_adam=5000, n_epochs_lbfgs=100)
    """
    
    def __init__(
        self,
        model: FlowFieldPINN,
        sampler: TrainingSampler,
        loss_fn: Optional[CompositeLoss] = None,
        device: str = 'cuda' if torch.cuda.is_available() else 'cpu',
        log_dir: Optional[str] = None,
    ):
        """
        Args:
            model: FlowFieldPINN网络
            sampler: 训练采样器
            loss_fn: 损失函数（默认使用CompositeLoss）
            device: 计算设备
            log_dir: TensorBoard日志目录
        """
        self.model = model.to(device)
        self.sampler = sampler
        self.device = device
        
        self.loss_fn = loss_fn or CompositeLoss()
        
        # TensorBoard日志
        self.writer = SummaryWriter(log_dir) if log_dir else None
        
        # 训练统计
        self.loss_history = []
        self.best_loss = float('inf')
        self.best_state = None
    
    def train(
        self,
        n_epochs_adam: int = 5000,
        n_epochs_lbfgs: int = 100,
        adam_lr: float = 0.001,
        lbfgs_lr: float = 0.1,
        n_pde: int = 2000,
        n_bc: int = 400,
        n_data: int = 500,
        ocean_env=None,
        noise_std: float = 0.05,
        print_every: int = 100,
        save_every: int = 1000,
        checkpoint_path: Optional[str] = None,
    ) -> Dict[str, list]:
        """
        两阶段训练
        
        Args:
            n_epochs_adam: Adam阶段迭代数
            n_epochs_lbfgs: L-BFGS阶段迭代数
            adam_lr: Adam学习率
            lbfgs_lr: L-BFGS学习率
            n_pde: 每批次PDE点数
            n_bc: 每批次边界点数
            n_data: 每批次数据点数
            ocean_env: 仿真环境（可选）
            noise_std: 数据噪声
            print_every: 打印频率
            save_every: 保存频率
            checkpoint_path: 检查点路径
        
        Returns:
            训练历史字典
        """
        print("=" * 60)
        print(f"PINN训练启动 | 设备: {self.device}")
        print(f"模型参数: {self.model.get_num_parameters():,}")
        print("=" * 60)
        
        history = {
            'total_loss': [],
            'pde_loss': [],
            'data_loss': [],
            'bc_loss': [],
        }
        
        # ========== 阶段1: Adam优化 ==========
        print(f"\n[阶段1] Adam优化 ({n_epochs_adam}轮)")
        print("-" * 40)
        
        optimizer = optim.Adam(self.model.parameters(), lr=adam_lr)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.5, patience=500
        )
        
        for epoch in range(n_epochs_adam):
            loss_total, loss_dict = self._train_step(
                optimizer, n_pde, n_bc, n_data, ocean_env, noise_std
            )
            
            # 记录
            history['total_loss'].append(loss_total)
            history['pde_loss'].append(loss_dict.get('L_ns', 0) + loss_dict.get('L_continuity', 0))
            history['data_loss'].append(loss_dict.get('L_data', 0))
            history['bc_loss'].append(loss_dict.get('L_bc', 0))
            
            # 学习率调度
            scheduler.step(loss_total)
            
            # 最佳模型
            if loss_total < self.best_loss:
                self.best_loss = loss_total
                self.best_state = {k: v.cpu().clone() for k, v in self.model.state_dict().items()}
            
            # 打印
            if epoch % print_every == 0:
                lr = optimizer.param_groups[0]['lr']
                print(f"Epoch {epoch:>5}/{n_epochs_adam} | "
                      f"Loss: {loss_total:.4e} | "
                      f"PDE: {loss_dict.get('L_ns', 0):.4e} | "
                      f"Data: {loss_dict.get('L_data', 0):.4e} | "
                      f"LR: {lr:.2e}")
            
            # TensorBoard
            if self.writer:
                self.writer.add_scalar('Loss/Total', loss_total, epoch)
                for k, v in loss_dict.items():
                    self.writer.add_scalar(f'Loss/{k}', v, epoch)
            
            # 保存检查点
            if checkpoint_path and epoch % save_every == 0:
                self.save_checkpoint(checkpoint_path, epoch)
        
        # ========== 阶段2: L-BFGS优化 ==========
        if n_epochs_lbfgs > 0:
            print(f"\n[阶段2] L-BFGS优化 ({n_epochs_lbfgs}轮)")
            print("-" * 40)
            
            optimizer_lbfgs = optim.LBFGS(
                self.model.parameters(),
                lr=lbfgs_lr,
                max_iter=20,
                history_size=50,
            )
            
            # 获取一批数据用于L-BFGS
            batch = self.sampler.get_training_batch(
                n_pde=n_pde * 2, n_bc=n_bc * 2, n_ic=100,
                ocean_env=ocean_env, n_data=n_data * 2, noise_std=noise_std
            )
            
            for epoch in range(n_epochs_lbfgs):
                def closure():
                    optimizer_lbfgs.zero_grad()
                    loss, _ = self._compute_loss(batch)
                    loss.backward()
                    return loss
                
                loss = optimizer_lbfgs.step(closure)
                
                if epoch % 10 == 0:
                    print(f"L-BFGS Epoch {epoch:>3}/{n_epochs_lbfgs} | Loss: {loss.item():.4e}")
                
                history['total_loss'].append(loss.item())
        
        print("\n" + "=" * 60)
        print(f"训练完成！最佳损失: {self.best_loss:.4e}")
        print("=" * 60)
        
        # 恢复最佳模型
        if self.best_state:
            self.model.load_state_dict(self.best_state)
        
        return history
    
    def _train_step(
        self,
        optimizer: optim.Optimizer,
        n_pde: int,
        n_bc: int,
        n_data: int,
        ocean_env,
        noise_std: float,
    ) -> Tuple[float, Dict[str, float]]:
        """单步训练"""
        self.model.train()
        optimizer.zero_grad()
        
        # 采样
        batch = self.sampler.get_training_batch(
            n_pde=n_pde, n_bc=n_bc, n_ic=100,
            ocean_env=ocean_env, n_data=n_data, noise_std=noise_std
        )
        
        # 计算损失
        loss, loss_dict = self._compute_loss(batch)
        
        # 反向传播
        loss.backward()
        
        # 梯度裁剪
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
        
        optimizer.step()
        
        return loss.item(), loss_dict
    
    def _compute_loss(
        self,
        batch: Dict[str, Dict[str, torch.Tensor]],
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """计算总损失"""
        loss_dict = {}
        total_loss = torch.tensor(0.0, device=self.device)
        
        # PDE损失
        pde = batch['pde']
        derivs = self.model.compute_derivatives(
            pde['x'], pde['y'], pde['z'], pde['t'],
            compute_second_order=True
        )
        
        l_ns = self.loss_fn.ns_loss(derivs)
        l_cont = self.loss_fn.continuity_loss(derivs)
        
        loss_dict['L_ns'] = l_ns.item()
        loss_dict['L_continuity'] = l_cont.item()
        total_loss = total_loss + self.loss_fn.alpha_ns * l_ns + self.loss_fn.alpha_continuity * l_cont
        
        # 边界损失
        bc = batch['bc']
        u_bc, v_bc, w_bc, _ = self.model(bc['x'], bc['y'], bc['z'], bc['t'])
        l_bc = self.loss_fn.bc_loss(u_bc, v_bc, w_bc, bc['u_bc'].squeeze(), bc['v_bc'].squeeze(), bc['w_bc'].squeeze())
        loss_dict['L_bc'] = l_bc.item()
        total_loss = total_loss + self.loss_fn.alpha_bc * l_bc
        
        # 数据损失
        if 'data' in batch:
            data = batch['data']
            u_pred, v_pred, w_pred, _ = self.model(data['x'], data['y'], data['z'], data['t'])
            l_data = self.loss_fn.data_loss(
                u_pred, v_pred, w_pred,
                data['u'].squeeze(), data['v'].squeeze(), data['w'].squeeze()
            )
            loss_dict['L_data'] = l_data.item()
            total_loss = total_loss + self.loss_fn.alpha_data * l_data
        
        loss_dict['L_total'] = total_loss.item()
        
        return total_loss, loss_dict
    
    def save_checkpoint(self, path: str, epoch: int) -> None:
        """保存检查点"""
        torch.save({
            'epoch': epoch,
            'model_state': self.model.state_dict(),
            'best_loss': self.best_loss,
        }, path)
    
    def load_checkpoint(self, path: str) -> int:
        """加载检查点，返回epoch"""
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state'])
        self.best_loss = checkpoint['best_loss']
        return checkpoint['epoch']
    
    def evaluate(
        self,
        test_data: Dict[str, torch.Tensor],
    ) -> Dict[str, float]:
        """
        评估模型性能
        
        Args:
            test_data: 测试数据 {'x', 'y', 'z', 't', 'u', 'v', 'w'}
        
        Returns:
            评估指标字典
        """
        self.model.eval()
        
        with torch.no_grad():
            u_pred, v_pred, w_pred, _ = self.model(
                test_data['x'], test_data['y'], test_data['z'], test_data['t']
            )
        
        u_true = test_data['u'].squeeze()
        v_true = test_data['v'].squeeze()
        w_true = test_data['w'].squeeze()
        
        # 相对L2误差
        def rel_l2(pred, true):
            return (torch.norm(pred - true) / torch.norm(true)).item()
        
        # MAE
        def mae(pred, true):
            return torch.mean(torch.abs(pred - true)).item()
        
        return {
            'rel_l2_u': rel_l2(u_pred, u_true),
            'rel_l2_v': rel_l2(v_pred, v_true),
            'rel_l2_w': rel_l2(w_pred, w_true),
            'mae_u': mae(u_pred, u_true),
            'mae_v': mae(v_pred, v_true),
            'mae_w': mae(w_pred, w_true),
        }
