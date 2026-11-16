"""Read-only CPU reference benchmark for the saved architectural project.

Run in an isolated Blender child with the target project opened. The cold
baseline is excluded; thirty distinct detached camera states are timed from
depsgraph capture through complete RGB image materialization.
"""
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
from croquis_blender.core import drawing, marker, presets, shadow
from croquis_blender.rendering import CpuRenderer, RenderRequest

out = Path(os.environ['CROQUIS_TEST_OUT'])
out.mkdir(parents=True, exist_ok=True)
sample_count = max(1, int(os.getenv('CROQUIS_PERF_SAVED_SCENE_SAMPLES', '30')))
target_p95_ms = 1000.0
report = {
    'status': 'failed',
    'scope': 'saved_project_camera_edit_to_cpu_full_image',
    'backend': 'cpu_reference',
    'requested_samples': sample_count,
    'target_p95_ms': target_p95_ms,
    'preset': 'colour_marker',
    'paper': 'white',
    'requested_width': 1280,
    'frames': [],
}

try:
    scene = bpy.context.scene
    if scene.camera is None:
        raise AssertionError('Saved project has no active camera')

    settings = presets.apply_preset(presets.DEFAULTS, 'colour_marker')
    settings['paper'] = 'white'
    renderer = CpuRenderer()
    cache = sv.GeometryCache()
    camera_states = set()
    expected_shape = None
    profile_first_warm = os.getenv('CROQUIS_PROFILE') == '1'
    profiler = None

    # Frame zero is the cold baseline. Warm frames each use a distinct camera
    # matrix derived from the detached render-camera value returned by capture.
    for frame in range(sample_count + 1):
        started = time.perf_counter()
        depsgraph = bpy.context.evaluated_depsgraph_get()
        camera = sv.camera_from_object(scene.camera, depsgraph, scene)
        if frame:
            camera._v.m[0, 3] += .025 * frame
            camera_states.add(tuple(float(value) for value in camera._v.m.reshape(-1)))
        source = sv.BlenderView(bpy.context, depsgraph, camera, cache=cache)
        captured = time.perf_counter()

        if frame == 1 and profile_first_warm:
            import cProfile
            profiler = cProfile.Profile()
            profiler.enable()
        layers, passes, metrics = renderer.render(source, RenderRequest(1280), settings)
        rendered = time.perf_counter()
        pixels = layers.pixels()
        finished = time.perf_counter()
        if profiler is not None:
            import pstats
            profiler.disable()
            with (out / 'saved-project-cpu-profile.txt').open('w', encoding='utf-8') as stream:
                pstats.Stats(profiler, stream=stream).sort_stats('cumulative').print_stats(60)
            profiler = None
        if pixels.ndim != 3 or pixels.shape[2] != 3:
            raise AssertionError(f'unexpected CPU output shape: {pixels.shape}')
        if not np.isfinite(pixels).all():
            raise AssertionError('Nonfinite saved-project CPU output')
        if expected_shape is None:
            expected_shape = tuple(int(v) for v in pixels.shape)
        elif tuple(pixels.shape) != expected_shape:
            raise AssertionError(f'frame shape changed: {pixels.shape} != {expected_shape}')

        if frame == 1 and os.getenv('CROQUIS_VALIDATE_GROUND_SHADOW') == '1':
            diagnostic_view = drawing.View(source, 1280, 1280)
            marker_style = presets.marker_style(settings)
            light = marker.light_direction(
                diagnostic_view.camera, diagnostic_view.scene, marker_style.light)
            pack = shadow.shadow_map(diagnostic_view.tris, light)
            reference_samples = np.stack([
                shadow.ground_shadow(diagnostic_view, light, pack=pack, at=at)
                for at in shadow.SAMPLES
            ])
            batched_samples = shadow.ground_shadow_samples(
                diagnostic_view, light, pack=pack)
            changed = int(np.count_nonzero(reference_samples != batched_samples))
            reference_settled = shadow.settled(
                lambda at: shadow.ground_shadow(
                    diagnostic_view, light, pack=pack, at=at),
                diagnostic_view.index < 0)
            batched_settled = shadow.settled_samples(
                batched_samples, diagnostic_view.index < 0)
            if changed or not np.array_equal(reference_settled, batched_settled):
                raise AssertionError(
                    f'saved-scene ground shadow differs: sample_pixels={changed}, '
                    f'settled_pixels={np.count_nonzero(reference_settled != batched_settled)}')
            report['ground_shadow_scene_differential'] = {
                'exact_samples': True,
                'exact_settled': True,
                'sample_pixels': [int(mask.sum()) for mask in batched_samples],
                'settled_pixels': int(batched_settled.sum()),
            }

        record = {
            'frame': frame,
            'cold': frame == 0,
            'triangles': len(source),
            'strokes': len(layers.strokes),
            'capture_ms': (captured - started) * 1000,
            'render_ms': (rendered - captured) * 1000,
            'materialize_ms': (finished - rendered) * 1000,
            'full_frame_ms': (finished - started) * 1000,
            'passes': passes,
            'metrics': metrics,
        }
        report['frames'].append(record)
        print('CROQUIS_SAVED_CPU_FRAME=' + json.dumps(record), flush=True)
        layers = None

    warm_ms = [entry['full_frame_ms'] for entry in report['frames'] if not entry['cold']]
    if len(camera_states) != sample_count:
        raise AssertionError(f'camera states are not unique: {len(camera_states)} for {sample_count} samples')
    if len(warm_ms) != sample_count:
        raise AssertionError(f'expected {sample_count} warm frames, got {len(warm_ms)}')

    p95_ms = float(np.percentile(warm_ms, 95))
    report.update(
        status='passed',
        camera=scene.camera.name,
        blender=bpy.app.version_string,
        objects=len(scene.objects),
        resolution=[expected_shape[1], expected_shape[0]],
        summary={
            'cold_frame_excluded': True,
            'warm_sample_count': len(warm_ms),
            'unique_camera_states': len(camera_states),
            'shadow_depth_cache_hit_frames': sum(
                bool(entry['metrics'].get('shadow_depth_cache_hit'))
                for entry in report['frames'] if not entry['cold']),
            'ground_caster_hull_cache_hit_frames': sum(
                bool(entry['metrics'].get('ground_caster_hull_cache_hit'))
                for entry in report['frames'] if not entry['cold']),
            'paper_cache_hit_frames': sum(
                bool(entry['metrics'].get('paper_cache_hit'))
                for entry in report['frames'] if not entry['cold']),
            'p50_ms': float(np.percentile(warm_ms, 50)),
            'p95_ms': p95_ms,
            'p99_ms': float(np.percentile(warm_ms, 99)),
            'within_1s_p95': p95_ms <= target_p95_ms,
        },
    )
except Exception as exc:
    report['error'] = repr(exc)
    report['traceback'] = traceback.format_exc()
finally:
    layers = None
    sv.unregister()
    gc.collect()
    (out / 'saved-project-cpu-diagnostic.json').write_text(
        json.dumps(report, indent=2), encoding='utf-8')
sys.exit(0 if report['status'] == 'passed' else 1)
