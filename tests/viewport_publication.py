"""Measure real idle publication, optionally using a read-only saved project.

The observer never requests a redraw. Only the render engine may schedule its
next stage, so a completed submission cannot hide a missing viewport frame.
"""
import gc
import json
import os
import sys
import time
import traceback
from pathlib import Path

import bpy

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import croquis_blender as croquis
from croquis_blender import engine

out = Path(os.environ['CROQUIS_TEST_OUT'])
out.mkdir(parents=True, exist_ok=True)
scene = bpy.context.scene
report = {'status': 'failed', 'suite': 'viewport_publication',
          'scope': 'idle_event_to_engine_publication_not_monitor_scanout',
          'scene': scene.name, 'frames': [], 'max_observer_gap_ms': 0.,
          'file': bpy.data.filepath}
croquis.register()
area = next(a for a in bpy.context.screen.areas if a.type == 'VIEW_3D')
area.spaces.active.overlay.show_overlays = False
if scene.camera:
    area.spaces.active.region_3d.view_perspective = 'CAMERA'
scene.view_settings.view_transform = 'AgX'
scene.view_settings.look = 'AgX - Medium High Contrast'
before = time.monotonic()
scene.render.engine = 'CROQUIS_GPU'
area.spaces.active.shading.type = 'RENDERED'
phase = 0
phase_started = last_poll = before
previous_frames = 0


def finish():
    area.spaces.active.shading.type = 'SOLID'
    scene.render.engine = 'BLENDER_EEVEE'
    croquis.unregister()
    gc.collect()
    (out/'viewport-publication.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print('CROQUIS_VIEWPORT_PUBLICATION=' + json.dumps(report), flush=True)
    bpy.ops.wm.quit_blender()


def observe():
    global phase, phase_started, last_poll, previous_frames
    try:
        now = time.monotonic()
        report['max_observer_gap_ms'] = max(report['max_observer_gap_ms'], (now-last_poll)*1000)
        last_poll = now
        sessions = [e for e in engine._instances if not e._closed]
        completed = [e for e in sessions if e._view_texture is not None and e._job is None]
        count = sum(e._frame_count for e in sessions)
        region = next(r for r in area.regions if r.type == 'WINDOW')
        (out/'heartbeat.json').write_text(json.dumps({'phase': phase, 'frames': count,
            'stages': [e._view_metrics.get('stage') for e in sessions],
            'elapsed_ms': (now-phase_started)*1000,
            'region': [region.width, region.height]}), encoding='utf-8')
        if now-phase_started > 60:
            raise TimeoutError(f'No idle frame publication for phase {phase}')
        if not completed or count <= previous_frames:
            return .05
        report['frames'].append({'phase': 'cold' if phase == 0 else 'strength_edit',
            'event_to_publication_ms': (now-phase_started)*1000,
            'largest_callback_ms': max(e._max_callback_ms for e in completed),
            'region': [region.width, region.height], 'published_frames': count})
        print('CROQUIS_IDLE_FRAME=' + json.dumps(report['frames'][-1]), flush=True)
        if phase == 0:
            previous_frames = count
            phase_started = time.monotonic()
            scene.croquis.strength = 85 if scene.croquis.strength != 85 else 115
            phase = 1
            return .05
        report['status'] = 'passed'
        finish()
        return None
    except Exception as exc:
        report.update(error=repr(exc), traceback=traceback.format_exc())
        finish()
        return None


bpy.app.timers.register(observe, first_interval=.05)
