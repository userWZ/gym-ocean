"""
PyVista-based 3D renderer for AUV environments.

Provides real-time 3D visualization using PyVista with:
- Realistic terrain rendering
- Ocean wave surface
- Dynamic ocean currents
- Animated vortex spirals
- AUV model and trajectory

Supports multiple task types:
- PathFollowing: waypoints and path
- Hover: target position
- Docking: docking station
- DataCollection: sensor nodes
- TrajectoryTracking: reference trajectory
"""

from typing import Optional, Dict, Any, List, TYPE_CHECKING
from pathlib import Path
import numpy as np

if TYPE_CHECKING:
    from ...envs.world import BoundsConfig

try:
    import pyvista as pv
    HAS_PYVISTA = True
except ImportError:
    HAS_PYVISTA = False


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

        # Cached environment data
        self._terrain_mesh = None
        self._wave_mesh = None
        self._bounds = None

    def _init_plotter(self, env) -> None:
        """Initialize the plotter with static elements."""
        self.plotter = pv.Plotter(
            window_size=self.window_size,
            off_screen=self.off_screen
        )
        self.plotter.set_background('#87CEEB', top='#E0F4FF')

        # 获取 bounds - 优先使用传入的 BoundsConfig，然后是环境的 bounds，最后从地形获取
        if self._initial_bounds is not None:
            # 使用传入的 BoundsConfig
            self._bounds = {
                'x': self._initial_bounds.x_bounds,
                'y': self._initial_bounds.y_bounds,
                'z': self._initial_bounds.z_bounds,
            }
        elif hasattr(env, 'bounds') and env.bounds is not None:
            # 使用环境的 bounds
            self._bounds = {
                'x': env.bounds.x_bounds,
                'y': env.bounds.y_bounds,
                'z': env.bounds.z_bounds,
            }
        else:
            # 从地形获取（后备方案）
            terrain = env.terrain
            if terrain is not None:
                self._bounds = {
                    'x': (terrain.x_min, terrain.x_max),
                    'y': (terrain.y_min, terrain.y_max),
                    'z': (terrain.terrain_data.min(), 10)
                }
            else:
                # 使用默认值
                self._bounds = {
                    'x': (-100, 100),
                    'y': (-100, 100),
                    'z': (-50, 10)
                }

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
        """Add task-specific visualization elements."""
        task_name = getattr(env, 'task_name', None)
        
        # PathFollowing: path and waypoints
        if hasattr(env, 'path') and env.path and hasattr(env.path, 'waypoints'):
            wp = env.path.waypoints
            if len(wp) > 1:
                path_line = pv.Spline(wp, n_points=100)
                self.plotter.add_mesh(path_line, color='#32CD32', line_width=3)
                # Waypoint markers
                wp_mesh = pv.PolyData(wp)
                self.plotter.add_mesh(wp_mesh, color='#228B22', point_size=8, render_points_as_spheres=True)
        
        # Hover: target position (圆环 + 圆柱样式)
        if hasattr(env, '_target_position') and env._target_position is not None:
            target = env._target_position
            tolerance = getattr(env, '_position_tolerance', 5.0)
            
            # 1. 中心小球
            center_sphere = pv.Sphere(radius=0.8, center=target)
            self.plotter.add_mesh(center_sphere, color='#FF6600', opacity=0.9)
            
            # 2. 多层圆环（容差范围指示）
            for i, (r_factor, alpha) in enumerate([(1.0, 0.6), (2.0, 0.4), (3.0, 0.25)]):
                ring_radius = tolerance * r_factor
                disc = pv.Disc(center=target, inner=ring_radius - 0.3, outer=ring_radius + 0.3, 
                              normal=(0, 0, 1), r_res=1, c_res=32)
                self.plotter.add_mesh(disc, color='#FF4500', opacity=alpha)
            
            # 3. 垂直圆柱（向上的位置标记杆）
            pole_height = 8.0
            pole_center = np.array([target[0], target[1], target[2] + pole_height / 2])
            pole = pv.Cylinder(center=pole_center, direction=(0, 0, 1), 
                              radius=0.3, height=pole_height)
            self.plotter.add_mesh(pole, color='#DAA520', opacity=0.8)
        
        # Docking: docking station (使用环境配置)
        if hasattr(env, '_docking_position') and env._docking_position is not None:
            dock_pos = env._docking_position
            station = getattr(env, 'docking_station', {})
            
            # 获取配置参数
            radius = station.get('radius', 3.0)
            height = station.get('height', 2.0)
            approach_dir = station.get('approach_direction', np.array([1, 0, 0]))
            approach_dir = np.array(approach_dir)
            
            # 对接站主体
            dock = pv.Cylinder(center=dock_pos, direction=(0, 0, 1), radius=radius, height=height)
            self.plotter.add_mesh(dock, color='#8B0000', opacity=0.9)
            
            # 对接口
            opening = station.get('dock_opening', {})
            open_radius = opening.get('radius', 1.5)
            open_depth = opening.get('depth', 2.0)
            open_center = dock_pos + approach_dir * radius
            dock_opening = pv.Cylinder(center=open_center, direction=approach_dir, radius=open_radius, height=open_depth)
            self.plotter.add_mesh(dock_opening, color='#DC143C', opacity=0.9)
            
            # 进近通道
            cone_config = station.get('approach_cone', {})
            if cone_config.get('visible', True):
                cone_length = cone_config.get('length', 15.0)
                cone_angle = np.deg2rad(cone_config.get('angle', 30))
                cone_radius = cone_length * np.tan(cone_angle / 2)
                cone_center = dock_pos + approach_dir * (radius + cone_length / 2)
                approach_cone = pv.Cone(center=cone_center, direction=-approach_dir, height=cone_length, radius=cone_radius)
                self.plotter.add_mesh(approach_cone, color='#00FF00', opacity=0.15)
            
            # 信标灯
            beacon_config = station.get('beacons', {})
            n_beacons = beacon_config.get('count', 4)
            beacon_radius = beacon_config.get('radius', 0.4)
            beacon_color = beacon_config.get('color', 'yellow')
            color_map = {'yellow': '#FFFF00', 'red': '#FF0000', 'green': '#00FF00', 'blue': '#0000FF'}
            bc = color_map.get(beacon_color, '#FFFF00')
            for i in range(n_beacons):
                angle = i * 2 * np.pi / n_beacons
                # 信标在对接站周围
                beacon_pos = dock_pos + np.array([0, (radius + 0.5) * np.cos(angle), (radius + 0.5) * np.sin(angle)])
                beacon = pv.Sphere(radius=beacon_radius, center=beacon_pos)
                self.plotter.add_mesh(beacon, color=bc, opacity=0.9)
        
        # DataCollection: sensor nodes (注意属性名是 _sensor_nodes)
        sensor_nodes = getattr(env, '_sensor_nodes', None) or getattr(env, 'sensor_nodes', None)
        if sensor_nodes:
            target_idx = getattr(env, '_target_node_idx', -1)
            collection_radius = getattr(env, '_collection_radius', 15.0)
            terrain = getattr(env, 'terrain', None)
            
            for i, node in enumerate(sensor_nodes):
                pos = node.position if hasattr(node, 'position') else None
                if pos is not None:
                    is_target = (i == target_idx)
                    color = '#FFD700' if is_target else '#00CED1'
                    
                    # 使用地形查询确保贴合地面
                    if terrain is not None:
                        seafloor_z = terrain.get_seafloor_z(pos[0], pos[1])
                    else:
                        seafloor_z = pos[2] - 1.5
                    
                    # 缩小传感器尺寸，底座底部贴合地面
                    base_bottom_z = seafloor_z + 0.2
                    base_height = 0.5
                    base_center_z = base_bottom_z + base_height / 2
                    base = pv.Cylinder(center=(pos[0], pos[1], base_center_z), direction=(0, 0, 1), radius=1.0, height=base_height)
                    self.plotter.add_mesh(base, color=color, opacity=0.9)
                    
                    # 主体（缩小）
                    body_bottom_z = base_bottom_z + base_height
                    body_height = 1.0
                    body_center_z = body_bottom_z + body_height / 2
                    body = pv.Cylinder(center=(pos[0], pos[1], body_center_z), direction=(0, 0, 1), radius=0.5, height=body_height)
                    self.plotter.add_mesh(body, color=color, opacity=0.9)
                    
                    # 天线（缩小）
                    antenna_bottom_z = body_bottom_z + body_height
                    antenna_height = 1.0
                    antenna_center_z = antenna_bottom_z + antenna_height / 2
                    antenna = pv.Cylinder(center=(pos[0], pos[1], antenna_center_z), direction=(0, 0, 1), radius=0.08, height=antenna_height)
                    self.plotter.add_mesh(antenna, color='#A0A0A0', opacity=0.9)
                    
                    # 采集范围（仅目标节点）
                    if is_target:
                        zone = pv.Sphere(radius=collection_radius, center=pos)
                        self.plotter.add_mesh(zone, color='#00FF00', opacity=0.1)
                    
                    # 缓冲指示灯
                    buffer_ratio = getattr(node, 'buffer_ratio', 0)
                    if buffer_ratio < 0.3:
                        indicator_color = '#00FF00'
                    elif buffer_ratio < 0.7:
                        indicator_color = '#FFFF00'
                    else:
                        indicator_color = '#FF0000'
                    indicator_z = antenna_center_z + antenna_height / 2 + 0.5
                    indicator = pv.Sphere(radius=0.5, center=(pos[0], pos[1], indicator_z))
                    self.plotter.add_mesh(indicator, color=indicator_color, opacity=0.9)
        
        # TrajectoryTracking: trajectory object
        trajectory = getattr(env, 'trajectory', None) or getattr(env, 'reference_trajectory', None)
        if trajectory is not None:
            # 尝试获取轨迹点
            positions = None
            if hasattr(trajectory, 'positions') and len(trajectory.positions) > 1:
                positions = np.array(trajectory.positions)
            elif hasattr(trajectory, 'waypoints') and len(trajectory.waypoints) > 1:
                positions = np.array(trajectory.waypoints)
            elif hasattr(trajectory, 'get_position'):
                # 时间参数化轨迹：采样生成点
                duration = getattr(trajectory, 'duration', 100.0)
                t_samples = np.linspace(0, duration, 100)
                positions = np.array([trajectory.get_position(t) for t in t_samples])
            
            if positions is not None and len(positions) > 1:
                ref_line = pv.Spline(positions, n_points=200)
                self.plotter.add_mesh(ref_line, color='#9932CC', line_width=4)
                
                # 起点终点标记
                start = pv.Sphere(radius=1.0, center=positions[0])
                self.plotter.add_mesh(start, color='#00FF00', opacity=0.9)
                end = pv.Sphere(radius=1.0, center=positions[-1])
                self.plotter.add_mesh(end, color='#FF0000', opacity=0.9)
    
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
        
        # Color scheme for different patterns
        pattern_colors = {
            'random_walk': '#22c55e',      # Green - fish school
            'current_drift': '#0ea5e9',    # Blue - floating debris
            'linear': '#f97316',           # Orange - vessel
            'waypoint_path': '#f97316',    # Orange - vessel
            'oscillating': '#eab308',      # Yellow - buoy
            'circular': '#a855f7',         # Purple - circular
            'static': '#6b7280',           # Gray - static
        }
        
        for obs in obstacles:
            pattern = getattr(obs, 'movement_pattern', None)
            pattern_name = pattern.value if pattern else 'static'
            color = pattern_colors.get(pattern_name, '#6b7280')
            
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
    
    def _create_obstacles_mesh(self, obstacles) -> Optional[pv.PolyData]:
        """Create obstacles mesh (legacy, kept for compatibility)."""
        if not obstacles:
            return None
        
        meshes = []
        for obs in obstacles:
            sphere = pv.Sphere(radius=obs.radius, center=obs.position)
            meshes.append(sphere)
        
        if meshes:
            return meshes[0].merge(meshes[1:]) if len(meshes) > 1 else meshes[0]
        return None
    
    def _create_auv_mesh(self, position: np.ndarray, attitude: np.ndarray, length: float = 4.0) -> pv.PolyData:
        """Create AUV model mesh."""
        # Simplified torpedo shape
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
        
        auv = body.merge([nose, tail])
        
        # Apply rotation
        auv.rotate_z(np.degrees(attitude[2]), inplace=True)
        auv.rotate_y(np.degrees(attitude[1]), inplace=True)
        auv.rotate_x(np.degrees(attitude[0]), inplace=True)
        auv.translate(position, inplace=True)
        
        return auv
    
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
                self.plotter.close_movie()
                self._recording = False
                video_path = self._video_path
                self._video_path = None
                return video_path
            except Exception as e:
                print(f"Warning: Failed to close movie: {e}")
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
        self._terrain_mesh = None
        self._wave_mesh = None
        self._bounds = None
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
        
        # Remove old dynamic actors
        if self.auv_actor is not None:
            self.plotter.remove_actor(self.auv_actor)
        if self.trajectory_actor is not None:
            self.plotter.remove_actor(self.trajectory_actor)
        for actor in self.current_actors:
            self.plotter.remove_actor(actor)
        for actor in self.vortex_actors:
            self.plotter.remove_actor(actor)
        self.current_actors = []
        self.vortex_actors = []
        
        # Update AUV
        attitude = vehicle.attitude if hasattr(vehicle, 'attitude') else np.zeros(3)
        auv_mesh = self._create_auv_mesh(vehicle.position, attitude)
        self.auv_actor = self.plotter.add_mesh(auv_mesh, color='#FFD700', smooth_shading=True)
        
        # Update trajectory
        if self.show_trajectory and len(self.trajectory) > 2:
            traj_points = np.array(self.trajectory)
            traj_line = pv.Spline(traj_points, n_points=min(len(traj_points) * 2, 500))
            self.trajectory_actor = self.plotter.add_mesh(traj_line, color='#FF4500', line_width=2)
        
        # Update current arrows (every 10 frames)
        if self.show_current and current and self.frame_count % 10 == 0:
            if hasattr(current, 'simulate_step'):
                current.simulate_step(0.1)
            
            arrows = self._create_current_arrows(current, self._bounds)
            if arrows:
                merged = arrows[0].merge(arrows[1:]) if len(arrows) > 1 else arrows[0]
                actor = self.plotter.add_mesh(merged, color='#5B9BD5', opacity=0.5, line_width=2)
                self.current_actors.append(actor)
        
        # Update vortex spirals (every 5 frames)
        if self.show_vortex and current and hasattr(current, 'eddy_field'):
            if hasattr(current.eddy_field, '_eddies') and current.eddy_field._eddies:
                phase = self.frame_count * 0.15
                for eddy in current.eddy_field._eddies:
                    tube = self._create_vortex_spiral(
                        eddy.center, eddy.radius, eddy.rotation,
                        phase=phase * eddy.rotation
                    )
                    color = '#FF6B6B' if eddy.rotation < 0 else '#4ECDC4'
                    actor = self.plotter.add_mesh(tube, color=color, opacity=0.5)
                    self.vortex_actors.append(actor)
        
        # Update camera to follow AUV
        cam_pos = vehicle.position + np.array([-60, -60, 40])
        self.plotter.camera_position = [cam_pos, vehicle.position, (0, 0, 1)]
        
        # Start recording if video_path is set and not yet recording
        if self._video_path and not self._recording:
            try:
                self.plotter.open_movie(self._video_path, framerate=self._video_fps)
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
