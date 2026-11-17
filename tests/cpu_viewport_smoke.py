"""Windowed CPU-mode Rendered viewport integration in an isolated profile."""
import gc
import json
import os
import sys
import time
import traceback
from pathlib import Path

import bpy
from mathutils import Vector

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import croquis_blender as croquis
from croquis_blender import engine

out = Path(os.environ['CROQUIS_TEST_OUT'])
out.mkdir(parents=True, exist_ok=True)
report = {'status': 'failed', 'suite': 'cpu_viewport', 'processing_mode': 'cpu',
          'frames': 0}
started = time.monotonic()

croquis.register()
scene = bpy.context.scene
for obj in list(scene.objects):
    bpy.data.objects.remove(obj, do_unlink=True)
bpy.ops.mesh.primitive_cube_add(size=2)
bpy.ops.object.camera_add(location=(5, -7, 4.5))
camera = bpy.context.object
camera.rotation_euler = (Vector((0, 0, 0)) - camera.location).to_track_quat('-Z', 'Y').to_euler()
scene.camera = camera
bpy.ops.object.light_add(type='SUN', rotation=(.4, .2, -.5))
scene.croquis.processing_mode = 'cpu'
scene.croquis.preset = 'colour_marker'
scene.croquis.paper = 'white'
scene.render.engine = 'CROQUIS_GPU'
area = next(a for a in bpy.context.screen.areas if a.type == 'VIEW_3D')
area.spaces.active.region_3d.view_perspective = 'CAMERA'
area.spaces.active.overlay.show_overlays = False
area.spaces.active.shading.type = 'RENDERED'


def finish():
    area.spaces.active.shading.type = 'SOLID'
    scene.render.engine = 'BLENDER_EEVEE'
    croquis.unregister()
    gc.collect()
    report['elapsed_seconds'] = time.monotonic() - started
    (out / 'cpu-viewport-smoke.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print('CROQUIS_CPU_VIEWPORT=' + json.dumps(report), flush=True)
    bpy.ops.wm.quit_blender()


def observe():
    try:
        sessions = [session for session in engine._instances if not session._closed]
        report['frames'] = sum(session._frame_count for session in sessions)
        complete = [session for session in sessions
                    if session._view_texture is not None and session._job is None]
        if complete:
            session = complete[0]
            metrics = session._view_metrics
            if session._renderer.backend != 'cpu':
                raise AssertionError(f'CPU mode selected {session._renderer.backend!r}')
            if not metrics.get('passes', {}).get('capture') == 'cpu':
                raise AssertionError(f'CPU capture provenance is missing: {metrics}')
            if session._view_texture is None:
                raise AssertionError('CPU viewport pixels were not uploaded for presentation')
            report.update(status='passed', frame_metrics=metrics,
                          presentation_texture_created=True)
            finish()
            return None
        if time.monotonic() - started > 45:
            raise TimeoutError('CPU Rendered viewport did not publish a complete frame')
        return .1
    except Exception as exc:
        report.update(error=repr(exc), traceback=traceback.format_exc())
        finish()
        return None


bpy.app.timers.register(observe, first_interval=.1)
