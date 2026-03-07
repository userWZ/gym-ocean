import os
import io
from typing import Optional, List, Union
import numpy as np

# Optional dependencies
try:
    import cv2
    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False


class FrameRecorder:
    """
    轻量帧捕获与视频录制器。

    支持对 RGB 数组或 Matplotlib Figure 进行捕获。
    如果系统安装了 OpenCV，则可将其直接渲染为流式 mp4。
    如果未安装，则可缓存帧或保存为逐帧图像。
    非常适合 headless 服务器的静默渲染。
    """

    def __init__(self, video_path: Optional[str] = None, fps: int = 30, frame_size=None):
        self.video_path = video_path
        self.fps = fps
        self.frame_size = frame_size
        self._frames: List[np.ndarray] = []
        self._writer = None
        self._is_recording = False

    def start(self) -> None:
        """开始录制。"""
        self._is_recording = True
        self._frames = []
        
        if self.video_path and HAS_CV2 and self.frame_size:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            self._writer = cv2.VideoWriter(
                self.video_path, fourcc, self.fps, self.frame_size
            )

    def add_frame(self, frame: np.ndarray) -> None:
        """添加一帧 RGB 图像到录制器中。"""
        if not self._is_recording:
            return

        if self._writer is not None:
            # OpenCV 需要 BGR 格式
            bgr_frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            self._writer.write(bgr_frame)
        else:
            self._frames.append(frame)

    def capture_figure(self, fig) -> np.ndarray:
        """
        从 Matplotlib Figure 捕获 RGB 数组。
        相比于 plt.savefig() 写入硬盘，直接操作 canvas 更快且不依赖 PIL。
        """
        # Ensure it is drawn
        fig.canvas.draw()
        try:
            # 尝试通过 tostring_rgb 直接获取
            width, height = fig.canvas.get_width_height()
            buf = fig.canvas.tostring_rgb()
            frame = np.frombuffer(buf, dtype=np.uint8).reshape((height, width, 3))
        except AttributeError:
            # 回退策略：通过 io BytesIO
            buf = io.BytesIO()
            fig.savefig(buf, format='png', dpi=fig.dpi, bbox_inches='tight')
            buf.seek(0)
            if HAS_CV2:
                file_bytes = np.asarray(bytearray(buf.read()), dtype=np.uint8)
                bgr_frame = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
                frame = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
            else:
                import matplotlib.pyplot as plt
                frame = plt.imread(buf)
                if frame.dtype == np.float32:
                    frame = (frame * 255).astype(np.uint8)
                if frame.shape[2] == 4:
                    frame = frame[:, :, :3]  # Drop alpha
        return frame

    def save_screenshot(self, frame: np.ndarray, path: str) -> None:
        """保存单帧截图。"""
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        if HAS_CV2:
            bgr_frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            cv2.imwrite(path, bgr_frame)
        else:
            import matplotlib.pyplot as plt
            plt.imsave(path, frame)

    def stop(self) -> Optional[str]:
        """停止录制并保存。"""
        self._is_recording = False
        
        if self._writer is not None:
            self._writer.release()
            self._writer = None
            return self.video_path
            
        elif self.video_path and self._frames:
            # 如果配置了保存路径但在 start 时没拿到尺寸，现在补救
            return self.frames_to_video(self._frames, self.video_path, self.fps)
            
        return None

    @classmethod
    def frames_to_video(cls, frames: List[np.ndarray], output_path: str, fps: int = 30) -> Optional[str]:
        """批量将内存中的 RGB frames 渲染为视频。"""
        if not frames:
            return None
            
        if not HAS_CV2:
            print("Warning: OpenCV (cv2) not found, cannot compile video. Install opencv-python.")
            return None

        height, width, _ = frames[0].shape
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        for frame in frames:
            # 兼容大小不一的 frame (极少发生但保险起见)
            if frame.shape[:2] != (height, width):
                frame = cv2.resize(frame, (width, height))
            writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
            
        writer.release()
        return output_path
