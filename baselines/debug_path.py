"""
Deep debug for progress calculation issue.
"""

import sys
from pathlib import Path
import numpy as np

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from gym_ocean.utils.QPMI import QPMI


def test_qpmi():
    """Test QPMI with simple waypoints."""
    waypoints = np.array([
        [0, 0, -10],
        [50, 0, -10],
        [100, 0, -10],
    ])

    path = QPMI(waypoints)

    print("Path us:", path.us)
    print("Path length:", path.length)
    print("Number of waypoints:", len(waypoints))

    # Test position at various points
    positions = [
        np.array([0, 0, -10]),    # Start
        np.array([10, 0, -10]),   # 10m forward
        np.array([25, 0, -10]),   # 25m forward
        np.array([50, 0, -10]),   # Middle waypoint
        np.array([75, 0, -10]),   # 75m forward
        np.array([100, 0, -10]), # End
    ]

    print("\nTesting get_closest_u:")
    for pos in positions:
        # Try with different wp_idx values
        for wp_idx in [0, 1]:
            try:
                u = path.get_closest_u(pos, wp_idx)
                path_pos = path(u)
                print(f"  Position {pos[:2]}, wp_idx={wp_idx}: u={u:.2f}, path_pos={path_pos[:2]}")
            except Exception as e:
                print(f"  Position {pos[:2]}, wp_idx={wp_idx}: ERROR - {e}")

    # Check what path() returns at different u values
    print("\nPath positions at different u:")
    for u in [0, 25, 50, 75, 100]:
        pos = path(u)
        print(f"  u={u}: position={pos}")


def test_waypoint_manager():
    """Test waypoint manager behavior."""
    from gym_ocean.navigation import WaypointManager
    import numpy as np

    waypoints = np.array([
        [0, 0, -10],
        [50, 0, -10],
        [100, 0, -10],
    ])

    wm = WaypointManager(waypoints, acceptance_radius=5.0)

    # Simulate positions along path
    positions = [
        np.array([0, 0, -10]),    # At start
        np.array([5, 0, -10]),    # Near start
        np.array([49, 0, -10]),   # Near middle
        np.array([50, 0, -10]),   # At middle
        np.array([51, 0, -10]),   # Past middle
        np.array([99, 0, -10]),   # Near end
        np.array([100, 0, -10]), # At end
    ]

    print("\nWaypoint manager test:")
    for pos in positions:
        info = wm.update(pos)
        print(f"  Position {pos[:2]}: "
              f"current_wp={info['current_waypoint']}, "
              f"all_reached={info['all_reached']}, "
              f"goal_dist={info['goal_distance']:.1f}")


if __name__ == '__main__':
    test_qpmi()
    test_waypoint_manager()
