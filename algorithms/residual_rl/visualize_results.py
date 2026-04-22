#!/usr/bin/env python3
"""Backward-compatible entrypoint for Residual RL result visualisation.

The active paper matrix now uses ``analyze_results.py`` and the shared
four-task registry.  This file remains as a short alias for older commands.
"""

from algorithms.residual_rl.analyze_results import main


if __name__ == "__main__":
    main()
