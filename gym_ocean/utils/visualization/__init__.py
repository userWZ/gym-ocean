"""
Visualization utilities for AUV simulation.

Classes:
    - EnvironmentVisualizer: 3D environment visualization
    - SimulationVisualizer: Simulation data plotting
    - AnalysisVisualizer: Performance analysis charts
    - UnifiedVisualizer: Combined visualization interface
    - GymRenderer: Gymnasium render interface
    - RealtimeVisualizer: Real-time monitoring
    - OceanAUVVisualizer: Ocean environment visualization
"""

from .visualization import (
    EnvironmentVisualizer,
    SimulationVisualizer,
    AnalysisVisualizer,
    UnifiedVisualizer,
)

from .realtime_visualization import RealtimeVisualizer, PerformanceMonitor

from .ocean_visualization import (
    OceanEnvironmentVisualizer,
    AUVTrackingMonitor,
    EnergyConsumptionAnalyzer,
    MissionSummaryVisualizer,
    OceanAUVVisualizer,
)

# GymRenderer requires Tk, import separately if needed
try:
    from .gym_renderer import GymRenderer
except ImportError:
    GymRenderer = None

# Interactive visualization (optional, requires plotly)
try:
    from .interactive_visualization import (
        InteractiveEnvironmentVisualizer,
        EnhancedAnalysisVisualizer,
        InteractiveUnifiedVisualizer,
        plot_interactive_3d,
        plot_interactive_multiple_3d,
        plot_performance_analysis,
        create_full_analysis_dashboard,
    )
    INTERACTIVE_AVAILABLE = True
except ImportError:
    INTERACTIVE_AVAILABLE = False


__all__ = [
    'EnvironmentVisualizer',
    'SimulationVisualizer',
    'AnalysisVisualizer',
    'UnifiedVisualizer',
    'GymRenderer',
    'RealtimeVisualizer',
    'PerformanceMonitor',
    'OceanEnvironmentVisualizer',
    'AUVTrackingMonitor',
    'EnergyConsumptionAnalyzer',
    'MissionSummaryVisualizer',
    'OceanAUVVisualizer',
    'INTERACTIVE_AVAILABLE',
]
