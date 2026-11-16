"""Blender-hosted differential smoke for sparse stroke compositing."""
import gc
import json
import os
import runpy
import sys
import traceback
from pathlib import Path

import bpy

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
out = Path(os.environ["CROQUIS_TEST_OUT"])
out.mkdir(parents=True, exist_ok=True)
report = {"status": "failed", "suite": "raster_composite"}
try:
    namespace = runpy.run_path(str(ROOT / "tests" / "test_raster_composite.py"))
    namespace["test_transmission_compositing_matches_ordered_reference_loop"]()
    namespace["test_batched_stroke_events_match_many_polygons_in_stable_order"]()
    report.update(status="passed", blender=bpy.app.version_string,
                  fixture="overlapping_clipped_translucent_opaque_degenerate_and_240_polygons")
except Exception as exc:
    report["error"] = repr(exc)
    report["traceback"] = traceback.format_exc()
finally:
    gc.collect()
    (out / "raster-composite-smoke.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8")
    print("CROQUIS_RASTER_COMPOSITE_RESULT=" + json.dumps(report), flush=True)
sys.exit(0 if report["status"] == "passed" else 1)
