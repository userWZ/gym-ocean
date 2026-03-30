"""
渲染器抽象协议。

定义所有渲染器必须实现的接口协议，
使 Matplotlib、PyVista 和 FrameRecorder 等后端可互换使用。
"""

from typing import Protocol, Optional, runtime_checkable

import numpy as np


@runtime_checkable
class RendererProtocol(Protocol):
    """所有渲染器的接口协议。"""

    def reset(self) -> None:
        """重置渲染器状态，准备新 episode。"""
        ...

    def update(self, env, action=None) -> None:
        """使用当前环境状态更新渲染器内部数据。"""
        ...

    def render(self, env) -> Optional[np.ndarray]:
        """
        渲染当前帧。

        Returns:
            RGB 图像数组 (H, W, 3)，或 None（human 模式下直接显示）
        """
        ...

    def close(self) -> None:
        """释放渲染器资源。"""
        ...
