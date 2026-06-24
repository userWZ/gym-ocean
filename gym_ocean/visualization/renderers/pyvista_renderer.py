
"""
PyVista-based 3D renderer for AUV environments.

Provides real-time 3D visualization using PyVista with:
- Realistic terrain rendering
- Ocean wave surface
- Dynamic ocean currents
- Animated vortex spirals
- AUV model and trajectory

Uses TaskVisualizer plugin system for task-specific visualization.
"""

from typing import Optional, Dict, Any, List, TYPE_CHECKING
from pathlib import Path
import os
import numpy as np

if TYPE_CHECKING:
    from ...config import BoundsConfig

try:
    import pyvista as pv
    HAS_PYVISTA = True
except ImportError:
    pv = None  # type: ignore
    HAS_PYVISTA = False

# 导入任务可视化器系统
from ..tasks import get_visualizer, TaskVisualizer


class PyVistaRenderer:
    """
    PyVista-based 3D renderer for AUV environments.

    Usage:
        env = PathFollowingEnv(render_mode='pyvista')
        env.reset()
        for _ in range(100):
            action = env.action_space.sample()
            obs, reward, done, truncated, info = env.step(action)
            env.render()  # 3D visualization
    """

    def __init__(
        self,
        render_mode: str = 'human',
        window_size: tuple = (1280, 720),
        off_screen: bool = False,
        show_current: bool = True,
        show_vortex: bool = True,
        show_trajectory: bool = True,
        bounds: Optional['BoundsConfig'] = None,
        video_path: Optional[str] = None,
        video_fps: int = 30,
    ):
        """
        Initialize PyVista renderer.

        Args:
            render_mode: 'human' for interactive, 'rgb_array' for image array
            window_size: Window size (width, height)
            off_screen: Whether to render off-screen
            show_current: Whether to show ocean current arrows
            show_vortex: Whether to show vortex spirals
            show_trajectory: Whether to show AUV trajectory
            bounds: BoundsConfig object for environment boundaries
            video_path: Path to save video file (MP4/GIF). If provided, enables recording.
            video_fps: Frames per second for video recording (default: 30)
        """
        if not HAS_PYVISTA:
            raise ImportError("PyVista is required. Install with: pip install pyvista")

        if render_mode == 'human' and not off_screen:
            has_display = bool(os.environ.get('DISPLAY') or os.environ.get('WAYLAND_DISPLAY'))
            if not has_display:
                raise RuntimeError("DISPLAY unavailable for human rendering")

        self.render_mode = render_mode
        self.window_size = window_size
        self.off_screen = off_screen or (render_mode == 'rgb_array') or (video_path is not None)
        self.show_current = show_current
        self.show_vortex = show_vortex
        self.show_trajectory = show_trajectory

        # 存储传入的 BoundsConfig
        self._initial_bounds = bounds

        # Video recording
        self._video_path = video_path
        self._video_fps = video_fps
        self._recording = False

        # State
        self.plotter: Optional[pv.Plotter] = None
        self.initialized = False
        self.trajectory: List[np.ndarray] = []
        self.frame_count = 0

        # Actors for dynamic updates
        self.auv_actor = None
        self.trajectory_actor = None
        self.current_actors = []
        self.vortex_actors = []
        self.fls_actors = []

        # Cached environment data
        self._terrain_mesh = None
        self._wave_mesh = None
        self._bounds = None
        self._auv_base_mesh = None
        self._auv_mesh = None
        self._trajectory_mesh = None
        self._current_mesh = None
        self._vortex_meshes = []
        self._fls_miss_mesh = None
        self._fls_hit_mesh = None
        self._fls_hit_points_mesh = None

    def _init_plotter(self, env) -> None:
        """Initialize the plotter with static elements."""
        self.plotter = pv.Plotter(
            window_size=self.window_size,
            off_screen=self.off_screen
        )
        self.plotter.set_background('#87CEEB', top='#E0F4FF')

        from ..utils import resolve_bounds
        self._bounds = resolve_bounds(env)

        # Add terrain
        terrain = env.terrain
        if terrain is not None:
            self._terrain_mesh = self._create_terrain_mesh(terrain)
            self.plotter.add_mesh(
                self._terrain_mesh,
                scalars=self._terrain_mesh.points[:, 2],
                cmap='gist_earth',
                show_scalar_bar=False
            )
        
        # Add wave surface
        self._wave_mesh = self._create_wave_mesh(self._bounds, t=0)
        self.plotter.add_mesh(
            self._wave_mesh,
            color='#1E90FF',
            opacity=0.3,
            smooth_shading=True
        )
        
        # Add obstacles (different shapes for different movement patterns)
        if hasattr(env, 'obstacles') and env.obstacles:
            self._add_obstacles(env.obstacles)
        
        # Add task-specific elements
        self._add_task_elements(env)
        
        self.plotter.add_axes()
        self.initialized = True
    
    def _add_task_elements(self, env) -> None:
        """Add task-specific visualization elements using TaskVisualizer plugins."""
        task_name = getattr(env, 'task_name', None)
        task_viz = get_visualizer(task_name) if task_name else None

        if task_viz is not None:
            from ..utils import DEFAULT_COLORS
            task_viz.add_pyvista_actors(self.plotter, env, DEFAULT_COLORS)

    def _create_terrain_mesh(self, terrain, subsample: int = 2) -> pv.PolyData:
        """Create terrain mesh from Terrain object."""
        x = np.linspace(terrain.x_min, terrain.x_max, terrain.terrain_data.shape[1])[::subsample]
        y = np.linspace(terrain.y_min, terrain.y_max, terrain.terrain_data.shape[0])[::subsample]
        z = terrain.terrain_data[::subsample, ::subsample]
        
        X, Y = np.meshgrid(x, y)
        grid = pv.StructuredGrid(X, Y, z)
        return grid.extract_surface()
    
    def _create_wave_mesh(self, bounds: Dict, t: float = 0, resolution: int = 50) -> pv.PolyData:
        """Create wave surface mesh."""
        x = np.linspace(bounds['x'][0], bounds['x'][1], resolution)
        y = np.linspace(bounds['y'][0], bounds['y'][1], resolution)
        X, Y = np.meshgrid(x, y)
        
        # Simple wave model
        wave_height = 0.5
        k1, k2 = 0.05, 0.03
        omega1, omega2 = 0.8, 0.5
        Z = wave_height * (
            0.6 * np.sin(k1 * X + omega1 * t) * np.cos(k2 * Y + 0.5 * omega2 * t) +
            0.4 * np.sin(k2 * X - 0.3 * omega1 * t) * np.sin(k1 * Y + omega2 * t)
        )
        
        grid = pv.StructuredGrid(X, Y, Z)
        return grid.extract_surface()
    
    def _add_obstacles(self, obstacles) -> None:
        """Add obstacles with different shapes based on movement pattern."""
        if not obstacles:
            return
        
        from ..utils import OBSTACLE_PATTERN_COLORS
        for obs in obstacles:
            pattern = getattr(obs, 'movement_pattern', None)
            pattern_name = pattern.value if pattern else 'static'
            color = OBSTACLE_PATTERN_COLORS.get(pattern_name, '#6b7280')
            
            # Create shape based on pattern
            shape_mesh = self._create_obstacle_shape(obs, pattern_name)
            if shape_mesh:
                self.plotter.add_mesh(shape_mesh, color=color, opacity=0.9, smooth_shading=True)
            
            # Add semi-transparent bounding sphere
            bounding_sphere = pv.Sphere(radius=obs.radius, center=obs.position)
            self.plotter.add_mesh(bounding_sphere, color=color, opacity=0.15, style='wireframe')
    
    def _create_obstacle_shape(self, obs, pattern_name: str) -> Optional[pv.PolyData]:
        """Create obstacle shape based on movement pattern."""
        pos = obs.position
        r = obs.radius
        
        if pattern_name == 'random_walk':
            # Fish school - scaled sphere (ellipsoid-like) + fins
            fish = pv.Sphere(radius=r*0.5, center=pos)
            fish.points[:, 0] = fish.points[:, 0] * 1.6  # stretch in X
            fish.points[:, 2] = fish.points[:, 2] * 0.6  # compress in Z
            # Add tail fin
            tail = pv.Cone(center=(pos[0] - r*0.6, pos[1], pos[2]), 
                          direction=(-1, 0, 0), height=r*0.4, radius=r*0.25)
            return fish.merge([tail])
        
        elif pattern_name == 'current_drift':
            # Floating debris - irregular box
            box = pv.Box(bounds=(pos[0]-r*0.6, pos[0]+r*0.6, 
                                pos[1]-r*0.4, pos[1]+r*0.4, 
                                pos[2]-r*0.3, pos[2]+r*0.3))
            return box
        
        elif pattern_name in ('linear', 'waypoint_path'):
            # Vessel - boat shape (cylinder + cone bow)
            body = pv.Cylinder(center=pos, direction=(1, 0, 0), 
                              radius=r*0.4, height=r*1.5)
            bow = pv.Cone(center=(pos[0]+r*0.9, pos[1], pos[2]), 
                         direction=(1, 0, 0), height=r*0.6, radius=r*0.4)
            cabin = pv.Box(bounds=(pos[0]-r*0.3, pos[0]+r*0.3,
                                  pos[1]-r*0.2, pos[1]+r*0.2,
                                  pos[2]+r*0.3, pos[2]+r*0.6))
            return body.merge([bow, cabin])
        
        elif pattern_name == 'oscillating':
            # Buoy - cylinder with cone top
            cylinder = pv.Cylinder(center=pos, direction=(0, 0, 1), 
                                  radius=r*0.5, height=r*1.2)
            top = pv.Cone(center=(pos[0], pos[1], pos[2]+r*0.8), 
                         direction=(0, 0, 1), height=r*0.5, radius=r*0.3)
            return cylinder.merge([top])
        
        elif pattern_name == 'circular':
            # Circular motion - sphere
            return pv.Sphere(radius=r*0.7, center=pos)
        
        else:
            # Static/default - simple sphere
            return pv.Sphere(radius=r*0.8, center=pos)
    

    def _create_auv_body_mesh(self, length: float = 4.0) -> pv.PolyData:
        """创建局部坐标系下的 AUV 模型网格。"""
        body = pv.Cylinder(
            center=(0, 0, 0),
            direction=(1, 0, 0),
            radius=length * 0.12,
            height=length * 0.8
        )
        nose = pv.Cone(
            center=(length * 0.5, 0, 0),
            direction=(1, 0, 0),
            height=length * 0.25,
            radius=length * 0.12
        )
        tail = pv.Cone(
            center=(-length * 0.45, 0, 0),
            direction=(-1, 0, 0),
            height=length * 0.15,
            radius=length * 0.12
        )
        
        return body.merge([nose, tail])

    def _transform_points(
        self,
        points: np.ndarray,
        position: np.ndarray,
        attitude: np.ndarray,
    ) -> np.ndarray:
        """将局部网格顶点变换到世界坐标系。"""
        from ..utils import create_rotation_matrix

        R = create_rotation_matrix(attitude[0], attitude[1], attitude[2])
        return (R @ points.T).T + position

    def _create_auv_mesh(self, position: np.ndarray, attitude: np.ndarray, length: float = 4.0) -> pv.PolyData:
        """创建世界坐标系下的 AUV 模型网格。"""
        auv = self._create_auv_body_mesh(length).copy(deep=True)
        auv.points = self._transform_points(auv.points, position, attitude)
        
        return auv

    def _make_polyline_mesh(self, points: np.ndarray) -> pv.PolyData:
        """根据有序点创建单条折线网格。"""
        mesh = pv.PolyData(points)
        if len(points) > 1:
            mesh.lines = np.concatenate(([len(points)], np.arange(len(points)))).astype(np.int_)
        return mesh

    def _make_segment_mesh(self, starts: np.ndarray, ends: np.ndarray) -> pv.PolyData:
        """创建固定拓扑的线段网格。"""
        starts = np.asarray(starts, dtype=float)
        ends = np.asarray(ends, dtype=float)
        n_segments = len(starts)
        points = np.empty((n_segments * 2, 3), dtype=float)
        points[0::2] = starts
        points[1::2] = ends
        lines = np.column_stack([
            np.full(n_segments, 2, dtype=np.int_),
            np.arange(0, n_segments * 2, 2, dtype=np.int_),
            np.arange(1, n_segments * 2, 2, dtype=np.int_),
        ]).ravel()
        mesh = pv.PolyData(points)
        mesh.lines = lines
        return mesh

    def _replace_polydata(self, target: pv.PolyData, source: pv.PolyData) -> None:
        """在保留 actor 的前提下更新网格数据。"""
        target.points = source.points
        if hasattr(source, 'lines'):
            target.lines = source.lines
        target.Modified()
    
    def _create_current_arrows(self, ocean_env, bounds: Dict, z_level: float = -20) -> List[pv.PolyData]:
        """Create current arrow meshes."""
        n_points = 8
        x = np.linspace(bounds['x'][0] + 15, bounds['x'][1] - 15, n_points)
        y = np.linspace(bounds['y'][0] + 15, bounds['y'][1] - 15, n_points)
        
        arrows = []
        for xi in x:
            for yi in y:
                pos = np.array([xi, yi, z_level])
                try:
                    if hasattr(ocean_env, 'get_velocity'):
                        vel = ocean_env.get_velocity(pos, 0)
                    else:
                        continue
                    
                    mag = np.linalg.norm(vel[:2])
                    if mag > 0.02:
                        direction = vel / np.linalg.norm(vel)
                        length = min(mag * 5 + 1.5, 6.0)
                        end_pos = pos + direction * length
                        
                        line = pv.Line(pos, end_pos)
                        arrows.append(line)
                except:
                    pass
        
        return arrows
    
    def _create_vortex_spiral(self, center, radius, rotation, z_top=2, z_bottom=-50, phase=0) -> pv.PolyData:
        """Create vortex spiral mesh."""
        n_turns = 3
        n_points = n_turns * 30
        
        t = np.linspace(0, n_turns * 2 * np.pi, n_points) + phase
        z = np.linspace(z_top, z_bottom, n_points)
        r = radius * (1 - 0.7 * np.linspace(0, 1, n_points))
        
        x = center[0] + r * np.cos(rotation * t)
        y = center[1] + r * np.sin(rotation * t)
        
        points = np.column_stack([x, y, z])
        spline = pv.Spline(points, n_points * 2)
        tube = spline.tube(radius=0.3, n_sides=8)
        
        return tube
    
    def start_recording(self, video_path: str, fps: int = 30) -> None:
        """
        Start video recording.
        
        Args:
            video_path: Path to save the video file (MP4 or GIF)
            fps: Frames per second
        """
        self._video_path = video_path
        self._video_fps = fps
        self._recording = False  # Will start when plotter is initialized
    
    def stop_recording(self) -> Optional[str]:
        """
        Stop video recording and finalize the video file.
        
        Returns:
            Path to the saved video file, or None if not recording
        """
        if self._recording and self.plotter is not None:
            try:
                # PyVista 会在 plotter.close() 时自动关闭视频文件
                # 这里只需要标记录制结束
                self._recording = False
                video_path = self._video_path
                self._video_path = None
                return video_path
            except Exception as e:
                print(f"Warning: Failed to stop recording: {e}")
        return None

    def reset(self) -> None:
        """Reset renderer state for new episode."""
        # Stop any ongoing recording
        if self._recording:
            self.stop_recording()
        
        # Close existing plotter
        if self.plotter is not None:
            self.plotter.close()
            self.plotter = None
        
        # Reset state
        self.initialized = False
        self.trajectory = []
        self.frame_count = 0
        self.auv_actor = None
        self.trajectory_actor = None
        self.current_actors = []
        self.vortex_actors = []
        self.fls_actors = []
        self._terrain_mesh = None
        self._wave_mesh = None
        self._bounds = None
        self._auv_base_mesh = None
        self._auv_mesh = None
        self._trajectory_mesh = None
        self._current_mesh = None
        self._vortex_meshes = []
        self._fls_miss_mesh = None
        self._fls_hit_mesh = None
        self._fls_hit_points_mesh = None
        self._shown = False
    
    def update(self, env, action: Optional[np.ndarray] = None) -> None:
        """Update renderer state from environment."""
        if not self.initialized:
            self._init_plotter(env)
        
        # Store trajectory
        if hasattr(env, 'vehicle'):
            self.trajectory.append(env.vehicle.position.copy())
        
        self.frame_count += 1
    
    def render(self, env) -> Optional[np.ndarray]:
        """Render the current frame."""
        if not self.initialized:
            self._init_plotter(env)
        
        vehicle = env.vehicle
        current = env.current if hasattr(env, 'current') else None
        
        # 原地更新 AUV 网格，避免每帧重建 actor。
        attitude = vehicle.attitude if hasattr(vehicle, 'attitude') else np.zeros(3)
        if self._auv_base_mesh is None:
            self._auv_base_mesh = self._create_auv_body_mesh()
        auv_points = self._transform_points(self._auv_base_mesh.points, vehicle.position, attitude)
        if self._auv_mesh is None:
            self._auv_mesh = self._auv_base_mesh.copy(deep=True)
            self._auv_mesh.points = auv_points
            self.auv_actor = self.plotter.add_mesh(
                self._auv_mesh,
                color='#FFD700',
                smooth_shading=True,
            )
        else:
            self._auv_mesh.points = auv_points
            self._auv_mesh.Modified()
        
        # 原地更新轨迹折线，避免每帧重建 actor。
        if self.show_trajectory and len(self.trajectory) > 2:
            traj_points = np.array(self.trajectory)
            traj_line = self._make_polyline_mesh(traj_points)
            if self._trajectory_mesh is None:
                self._trajectory_mesh = traj_line
                self.trajectory_actor = self.plotter.add_mesh(
                    self._trajectory_mesh,
                    color='#FF4500',
                    line_width=2,
                )
            else:
                self._replace_polydata(self._trajectory_mesh, traj_line)
        
        # 每 10 帧刷新海流线段，但保留已有 actor。
        if self.show_current and current and (self.frame_count % 10 == 0 or self._current_mesh is None):
            if hasattr(current, 'simulate_step'):
                current.simulate_step(0.1)
            
            arrows = self._create_current_arrows(current, self._bounds)
            if arrows:
                merged = arrows[0].merge(arrows[1:]) if len(arrows) > 1 else arrows[0]
                if self._current_mesh is None:
                    self._current_mesh = merged
                    actor = self.plotter.add_mesh(
                        self._current_mesh,
                        color='#5B9BD5',
                        opacity=0.5,
                        line_width=2,
                    )
                    self.current_actors = [actor]
                else:
                    self._replace_polydata(self._current_mesh, merged)
        
        # 原地更新涡旋螺旋线，避免闪烁。
        if self.show_vortex and current and hasattr(current, 'eddy_field'):
            if hasattr(current.eddy_field, '_eddies') and current.eddy_field._eddies:
                phase = self.frame_count * 0.15
                eddies = current.eddy_field._eddies
                for idx, eddy in enumerate(eddies):
                    tube = self._create_vortex_spiral(
                        eddy.center, eddy.radius, eddy.rotation,
                        phase=phase * eddy.rotation
                    )
                    color = '#FF6B6B' if eddy.rotation < 0 else '#4ECDC4'
                    if idx >= len(self._vortex_meshes):
                        self._vortex_meshes.append(tube)
                        actor = self.plotter.add_mesh(tube, color=color, opacity=0.5)
                        self.vortex_actors.append(actor)
                    else:
                        self._vortex_meshes[idx].points = tube.points
                        self._vortex_meshes[idx].Modified()
                while len(self._vortex_meshes) > len(eddies):
                    self._vortex_meshes.pop()
                    actor = self.vortex_actors.pop()
                    self.plotter.remove_actor(actor)
        
        # 原地更新 FLS 波束，避免每帧重建 actor。
        if hasattr(env, 'fls') and env.fls is not None:
            try:
                fls = env.fls
                cfg = fls.config
                pos = vehicle.position
                att = vehicle.attitude if hasattr(vehicle, 'attitude') else np.zeros(3)
                terrain = getattr(env, 'terrain', None)
                obstacles = getattr(env, 'obstacles', None)
                
                # 执行当前帧声纳扫描。
                ranges = fls.scan(pos, att, terrain, obstacles)
                
                # 将 body-frame 波束方向旋转到世界坐标系。
                from gym_ocean.envs.components.observation.fls import _Rzyx
                R = _Rzyx(*att)
                beam_dirs_world = (R @ fls._beam_dirs_body.T).T
                
                # 用 NaN 隐藏未命中的高亮波束和命中点。
                valid_hits = ranges < (cfg.max_range * 0.99)
                starts = np.repeat(pos[None, :], len(ranges), axis=0)
                max_pts = pos + cfg.max_range * beam_dirs_world
                miss_mesh = self._make_segment_mesh(starts, max_pts)

                hit_pts = pos + ranges[:, None] * beam_dirs_world
                visible_hit_pts = hit_pts.copy()
                visible_hit_pts[~valid_hits] = np.nan
                hit_starts = starts.copy()
                hit_starts[~valid_hits] = np.nan
                hit_mesh = self._make_segment_mesh(hit_starts, visible_hit_pts)
                point_mesh = pv.PolyData(visible_hit_pts)

                if self._fls_miss_mesh is None:
                    self._fls_miss_mesh = miss_mesh
                    miss_actor = self.plotter.add_mesh(
                        self._fls_miss_mesh,
                        color='#10b981',
                        opacity=0.12,
                        line_width=1,
                    )
                    self.fls_actors.append(miss_actor)
                else:
                    self._replace_polydata(self._fls_miss_mesh, miss_mesh)

                if self._fls_hit_mesh is None:
                    self._fls_hit_mesh = hit_mesh
                    hit_actor = self.plotter.add_mesh(
                        self._fls_hit_mesh,
                        color='#34d399',
                        opacity=0.7,
                        line_width=2,
                    )
                    self.fls_actors.append(hit_actor)
                else:
                    self._replace_polydata(self._fls_hit_mesh, hit_mesh)

                if self._fls_hit_points_mesh is None:
                    self._fls_hit_points_mesh = point_mesh
                    pts_actor = self.plotter.add_mesh(
                        self._fls_hit_points_mesh,
                        color='#ef4444',
                        render_points_as_spheres=True,
                        point_size=8,
                        opacity=0.9,
                    )
                    self.fls_actors.append(pts_actor)
                else:
                    self._fls_hit_points_mesh.points = point_mesh.points
                    self._fls_hit_points_mesh.Modified()
            except Exception:
                pass
        
        # Update camera to follow AUV
        cam_pos = vehicle.position + np.array([-60, -60, 40])
        self.plotter.camera_position = [cam_pos, vehicle.position, (0, 0, 1)]
        
        # Start recording if video_path is set and not yet recording
        if self._video_path and not self._recording:
            try:
                # quality 参数确保使用 ffmpeg 编码器而非 tifffile
                self.plotter.open_movie(self._video_path, framerate=self._video_fps, quality=8)
                self._recording = True
            except Exception as e:
                print(f"Warning: Failed to start video recording: {e}")
                self._video_path = None
        
        # Render
        if self.render_mode == 'human' and not self._recording:
            # 使用 show(interactive_update=True) 进行增量更新
            if not hasattr(self, '_shown') or not self._shown:
                self.plotter.show(interactive_update=True, auto_close=False)
                self._shown = True
            else:
                self.plotter.update()
            return None
        else:
            # Write frame if recording
            if self._recording:
                try:
                    self.plotter.write_frame()
                except Exception as e:
                    print(f"Warning: Failed to write frame: {e}")
            
            # Return RGB array
            return self.plotter.screenshot(return_img=True)
    
    def close(self) -> None:
        """Close the renderer."""
        # Stop recording if active
        if self._recording:
            self.stop_recording()
        
        if self.plotter is not None:
            self.plotter.close()
            self.plotter = None
        self.initialized = False
        self.trajectory = []
        self.frame_count = 0
