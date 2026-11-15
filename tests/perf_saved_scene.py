"""Read-only saved-project diagnostic; run in an isolated Blender child."""
import gc
import json
import os
import sys
import time
import traceback
from pathlib import Path

import bpy
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from croquis_blender import scene_view as sv
from croquis_blender.core import presets, vector
from croquis_blender.rendering import RenderRequest
from croquis_blender.rendering.gpu.renderer import GpuRenderer
from croquis_blender.rendering.gpu.strokes import GpuStrokePass

out = Path(os.environ['CROQUIS_TEST_OUT'])
out.mkdir(parents=True, exist_ok=True)
report = {'status': 'failed', 'scope': 'saved_project_diagnostic_not_acceptance', 'frames': []}
renderer = None
layers = None
try:
    scene = bpy.context.scene
    if scene.camera is None:
        raise AssertionError('Saved project has no active camera')
    settings = presets.apply_preset(presets.DEFAULTS, 'colour_marker')
    settings['paper'] = 'white'
    renderer = GpuRenderer()
    cache = sv.GeometryCache()
    for frame in range(3):
        profiler = None
        if frame == 1 and os.getenv('CROQUIS_PROFILE'):
            import cProfile
            profiler = cProfile.Profile()
            profiler.enable()
        start = time.perf_counter()
        depsgraph = bpy.context.evaluated_depsgraph_get()
        camera = sv.camera_from_object(scene.camera, depsgraph, scene)
        # Move only the detached render camera; never write the saved scene.
        if os.getenv('CROQUIS_STYLE_EDITS'):
            settings['strength'] = (100, 85, 115)[frame]
        else:
            camera._v.m[0, 3] += .025 * frame
        source = sv.BlenderView(bpy.context, depsgraph, camera, cache=cache)
        captured = time.perf_counter()
        layers, passes, metrics = renderer.render(source, RenderRequest(1280), settings)
        pixels = GpuStrokePass.read(layers.gpu_texture)
        finish = time.perf_counter()
        if profiler:
            import pstats
            profiler.disable()
            with (out/'saved-project-profile.txt').open('w') as stream:
                pstats.Stats(profiler, stream=stream).sort_stats('cumulative').print_stats(55)
        if not np.isfinite(pixels).all():
            raise AssertionError('Nonfinite saved-project output')
        c = pixels[:, :, :3]
        srgb = np.where(c <= .0031308, c * 12.92, 1.055 * np.maximum(c, 0) ** (1/2.4) - .055)
        if frame == 0:
            (out/'croquis-saved-project.png').write_bytes(vector.png_bytes(
                np.clip(np.rint(srgb * 255), 0, 255).astype(np.uint8)))
        report['frames'].append({'frame': frame, 'triangles': len(source), 'strokes': len(layers.strokes),
            'capture_ms': (captured-start)*1000, 'full_frame_ms': (finish-start)*1000,
            'passes': passes, 'metrics': metrics})
        print('CROQUIS_SAVED_FRAME=' + json.dumps(report['frames'][-1]), flush=True)
        layers = None
    report.update(status='passed', camera=scene.camera.name, blender=bpy.app.version_string,
                  objects=len(scene.objects), resolution=[pixels.shape[1], pixels.shape[0]])
except Exception as exc:
    report['error'] = repr(exc)
    report['traceback'] = traceback.format_exc()
finally:
    layers = None
    if renderer:
        renderer.close()
    renderer = None
    sv.unregister()
    gc.collect()
    (out/'saved-project-diagnostic.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
sys.exit(0 if report['status'] == 'passed' else 1)
