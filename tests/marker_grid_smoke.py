"""Exact pixel differential for broadcast marker coordinates in Blender."""
import importlib.util
import json
import os
import sys
import types
from pathlib import Path

import bpy

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# The selected parity test only needs NumPy and the module's reference helper;
# pytest is imported at module scope by the CPython-only test file.
sys.modules.setdefault('pytest', types.ModuleType('pytest'))
spec = importlib.util.spec_from_file_location(
    'core_contracts_for_marker_smoke', ROOT / 'tests' / 'test_core_contracts.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
module.test_colour_marker_reuses_pass_preparation_with_exact_pixels()

out = Path(os.environ['CROQUIS_TEST_OUT'])
out.mkdir(parents=True, exist_ok=True)
(out / 'marker-grid-smoke.json').write_text(json.dumps({
    'status': 'passed',
    'scope': 'colour_marker_broadcast_grid_exact_pixels',
    'blender': bpy.app.version_string,
}), encoding='utf-8')
