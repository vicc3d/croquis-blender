"""Import and immutability checks for renderer contracts without bpy imports."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# Importing the core package must not pull in the add-on's Blender integration.
import croquis_blender.core  # noqa: E402
from croquis_blender.rendering import RenderRequest, SceneSnapshot  # noqa: E402

assert "croquis_blender.ops" not in sys.modules
assert "croquis_blender.props" not in sys.modules
source = np.arange(18, dtype=np.float64).reshape(2, 3, 3)
snapshot = SceneSnapshot(source)
source[:] = -1
assert snapshot.triangles[0, 0, 0] == 0
try:
    snapshot.triangles[0, 0, 0] = 3
except ValueError:
    pass
else:
    raise AssertionError("snapshot geometry must be read-only")
assert RenderRequest(1920).purpose == "diagnostic"
try:
    RenderRequest(0)
except ValueError:
    pass
else:
    raise AssertionError("zero-width render requests must be rejected")
print("renderer contracts: ok")
