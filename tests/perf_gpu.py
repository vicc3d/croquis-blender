"""Measured full-frame GPU diagnostic with unique evaluated geometry.

No performance gate is inferred from a cold frame or asynchronous submission.
Configure CROQUIS_PERF_GRID and CROQUIS_PERF_FRAMES for larger measurements.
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
from mathutils import Vector

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from croquis_blender import scene_view as sv
from croquis_blender.core import presets
from croquis_blender.rendering import RenderRequest
from croquis_blender.rendering.gpu.renderer import GpuRenderer
from croquis_blender.rendering.gpu.strokes import GpuStrokePass

out = Path(os.environ['CROQUIS_TEST_OUT'])
out.mkdir(parents=True, exist_ok=True)
report = {'status': 'failed', 'scope': 'full_frame_diagnostic_not_30_edit_acceptance_gate',
          'frames': [], 'resolution': [1920, 1080], 'fixture': 'unique_undulating_surface'}
renderer = None
layers = None
try:
    import gpu
    gpu.init()
    for obj in list(bpy.context.scene.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    n = int(os.getenv('CROQUIS_PERF_GRID', '224'))
    axis = np.linspace(-4, 4, n + 1, dtype=np.float32)
    xx, yy = np.meshgrid(axis, axis)
    coords = np.column_stack((xx.ravel(), yy.ravel(),
                              (.18 * np.sin(xx * 1.7) * np.cos(yy * 1.3)).ravel()))
    yy_cell, xx_cell = np.meshgrid(np.arange(n), np.arange(n), indexing='ij')
    a = (yy_cell * (n + 1) + xx_cell).ravel()
    faces = np.empty((n*n*2, 3), dtype=np.int32)
    faces[0::2] = np.column_stack((a, a + 1, a + n + 2))
    faces[1::2] = np.column_stack((a, a + n + 2, a + n + 1))
    mesh = bpy.data.meshes.new('Unique surface benchmark')
    mesh.vertices.add(len(coords))
    mesh.vertices.foreach_set('co', coords.reshape(-1))
    mesh.loops.add(faces.size)
    mesh.loops.foreach_set('vertex_index', faces.reshape(-1))
    mesh.polygons.add(len(faces))
    mesh.polygons.foreach_set('loop_start', np.arange(len(faces), dtype=np.int32) * 3)
    mesh.polygons.foreach_set('loop_total', np.full(len(faces), 3, dtype=np.int32))
    mesh.update(calc_edges=True)
    obj = bpy.data.objects.new('Unique surface benchmark', mesh)
    bpy.context.scene.collection.objects.link(obj)
    obj.data.materials.append(bpy.data.materials.new('Marker face'))
    bpy.ops.object.camera_add(location=(8.2, -10.5, 8))
    cam = bpy.context.object
    cam.data.lens = 52
    cam.rotation_euler = (Vector((0, 0, 0)) - cam.location).to_track_quat('-Z', 'Y').to_euler()
    scene = bpy.context.scene
    scene.camera = cam
    scene.render.resolution_x, scene.render.resolution_y = 1920, 1080
    scene.render.resolution_percentage = 100
    settings = presets.apply_preset(presets.DEFAULTS, os.getenv('CROQUIS_PERF_STYLE', 'colour_marker'))
    settings['paper'] = 'white'
    renderer = GpuRenderer()
    cache = sv.GeometryCache()
    for frame in range(int(os.getenv('CROQUIS_PERF_FRAMES', '4'))):
        started = time.perf_counter()
        if frame:
            cam.location.x += .025
            cam.rotation_euler = (Vector((0, 0, 0)) - cam.location).to_track_quat('-Z', 'Y').to_euler()
        bpy.context.view_layer.update()
        updated = time.perf_counter()
        depsgraph = bpy.context.evaluated_depsgraph_get()
        camera = sv.camera_from_object(cam, depsgraph, scene)
        source = sv.BlenderView(bpy.context, depsgraph, camera, cache=cache)
        captured = time.perf_counter()
        profiler = None
        if frame and os.getenv('CROQUIS_PROFILE'):
            import cProfile
            profiler = cProfile.Profile()
            profiler.enable()
        layers, passes, timings = renderer.render(source, RenderRequest(1920, purpose='diagnostic'), settings)
        submitted = time.perf_counter()
        pixels = GpuStrokePass.read(layers.gpu_texture)
        finished = time.perf_counter()
        if profiler:
            import pstats
            profiler.disable()
            profiler.dump_stats(str(out / f'frame-{frame}.prof'))
            with (out / f'frame-{frame}-profile.txt').open('w') as profile_out:
                pstats.Stats(profiler, stream=profile_out).sort_stats('cumulative').print_stats(55)
        if pixels.shape != (1080, 1920, 4) or not np.isfinite(pixels).all():
            raise AssertionError('Invalid full frame')
        report['frames'].append({'frame': frame, 'cold': frame == 0,
                                 'edit_and_depsgraph_ms': (updated-started)*1000,
                                 'capture_ms': (captured-started)*1000,
                                 'render_submit_ms': (submitted-captured)*1000,
                                 'completion_readback_ms': (finished-submitted)*1000,
                                 'full_frame_ms': (finished-started)*1000,
                                 'cache_hits': cache.hits, 'cache_misses': cache.misses,
                                 'triangles': len(source._tris), 'strokes': len(layers.strokes),
                                 'passes': passes, 'timings': timings,
                                 'paint': dict(renderer.paint_pass.last_diagnostics)})
        print('CROQUIS_PERF_FRAME=' + json.dumps(report['frames'][-1]), flush=True)
        layers = None
    warm = [f['full_frame_ms'] for f in report['frames'] if not f['cold']]
    report.update(status='passed', backend=gpu.platform.backend_type_get().lower(),
                  blender=bpy.app.version_string, numpy=np.__version__,
                  unique_triangles=int(len(faces)), objects=1,
                  warm_median_ms=float(np.median(warm)) if warm else None)
except Exception as exc:
    report['error'] = repr(exc)
    report['traceback'] = traceback.format_exc()
finally:
    layers = None
    if renderer is not None:
        renderer.close()
    renderer = None
    sv.unregister()
    gc.collect()
    (out/'gpu-performance.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
sys.exit(0 if report['status'] == 'passed' else 1)
