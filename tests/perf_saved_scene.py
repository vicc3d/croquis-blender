"""Read-only saved-project diagnostic; run in an isolated Blender child."""
import gc
import hashlib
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
SAMPLE_COUNT = max(1, int(os.getenv('CROQUIS_PERF_SAVED_SCENE_SAMPLES', '30')))
TARGET_P95_MS = 1000.0
EAGER_CAMERA_DEPTH = os.getenv('CROQUIS_PERF_EAGER_CAMERA_DEPTH') == '1'
EAGER_CAMERA_IDS = os.getenv('CROQUIS_PERF_EAGER_CAMERA_IDS') == '1'
CPU_FADE = os.getenv('CROQUIS_PERF_CPU_FADE') == '1'
CPU_MATERIAL_IDS = os.getenv('CROQUIS_PERF_CPU_MATERIAL_IDS') == '1'
RESOLUTION = os.getenv('CROQUIS_PERF_SAVED_SCENE_RESOLUTION')
report = {'status': 'failed', 'scope': 'saved_project_camera_edit_to_gpu_readback',
          'requested_samples': SAMPLE_COUNT, 'target_p95_ms': TARGET_P95_MS,
          'camera_depth_mode': 'eager' if EAGER_CAMERA_DEPTH else 'resident_outlines',
          'camera_id_mode': 'eager' if EAGER_CAMERA_IDS else 'on_demand',
          'fade_mode': 'cpu' if CPU_FADE else 'resident',
          'material_id_mode': 'cpu_reference' if CPU_MATERIAL_IDS else 'gpu_exact_tiles',
          'frames': []}
renderer = None
layers = None
try:
    scene = bpy.context.scene
    if scene.camera is None:
        raise AssertionError('Saved project has no active camera')
    render_width = 1280
    if RESOLUTION:
        render_width, render_height = (int(side) for side in RESOLUTION.split('x', 1))
        scene.render.resolution_x = render_width
        scene.render.resolution_y = render_height
        scene.render.resolution_percentage = 100
    settings = presets.apply_preset(presets.DEFAULTS, 'colour_marker')
    settings['paper'] = 'white'
    renderer = GpuRenderer(resident_outlines=not EAGER_CAMERA_DEPTH,
                           gpu_material_ids=not CPU_MATERIAL_IDS,
                           resident_ids=not EAGER_CAMERA_IDS, resident_fade=not CPU_FADE)
    cache = sv.GeometryCache()
    camera_states = set()
    style_states = set()
    for frame in range(SAMPLE_COUNT + 1):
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
            settings['strength'] = max(0, 100 - frame)
            style_states.add(settings['strength'])
        else:
            camera._v.m[0, 3] += .025 * frame
            camera_states.add(tuple(float(value) for value in camera._v.m.reshape(-1)))
        source = sv.BlenderView(bpy.context, depsgraph, camera, cache=cache)
        captured = time.perf_counter()
        layers, passes, metrics = renderer.render(source, RenderRequest(render_width), settings)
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
            'rgba_sha256': hashlib.sha256(memoryview(pixels).cast('B')).hexdigest(),
            'material_ids_sha256': hashlib.sha256(memoryview(renderer._view.index).cast('B')).hexdigest(),
            'passes': passes, 'metrics': metrics})
        print('CROQUIS_SAVED_FRAME=' + json.dumps(report['frames'][-1]), flush=True)
        layers = None
    warm_ms = [frame['full_frame_ms'] for frame in report['frames'][1:]]
    edited_states = style_states if os.getenv('CROQUIS_STYLE_EDITS') else camera_states
    if len(edited_states) != SAMPLE_COUNT + 1:
        raise AssertionError(f'edit states are not unique: {len(edited_states)}')
    if len(warm_ms) != SAMPLE_COUNT:
        raise AssertionError(f'expected {SAMPLE_COUNT} warm frames, got {len(warm_ms)}')
    report.update(status='passed', camera=scene.camera.name, blender=bpy.app.version_string,
                  objects=len(scene.objects), resolution=[pixels.shape[1], pixels.shape[0]],
                  summary={'cold_frame_excluded': True,
                           'warm_sample_count': len(warm_ms),
                           'unique_camera_states': len(camera_states) if camera_states else None,
                           'unique_style_states': len(style_states) if style_states else None,
                           'p50_ms': float(np.percentile(warm_ms, 50)),
                           'p95_ms': float(np.percentile(warm_ms, 95)),
                           'p99_ms': float(np.percentile(warm_ms, 99)),
                           'within_1s_p95': bool(np.percentile(warm_ms, 95) <= TARGET_P95_MS)})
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
