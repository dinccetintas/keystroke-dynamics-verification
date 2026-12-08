"""The repository root, so data, configs and the freeze record never depend on the cwd.

The package is installed in editable mode (``uv sync``), so this file lives at
``<root>/src/keystroke/paths.py`` and the root is two directories above its package.
"""

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
