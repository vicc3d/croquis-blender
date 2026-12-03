"""Compare the saved project's complete GPU frame with the CPU reference."""
import gc
import json
import os
import sys
import time
import traceback
from pathlib import Path

import bpy
import numpy as np
for dependency_path in os.environ.get('CROQUIS_TEST_DEPENDENCIES', '').split(os.pathsep):
    if dependency_path:
        sys.path.insert(0, dependency_path)
from skimage.metrics import structural_similarity

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from croquis_blender import scene_view as sv
from croquis_blender.core import drawing, presets, vector
from croquis_blender.rendering import RenderRequest
from croquis_blender.rendering.gpu.renderer import GpuRenderer
from croquis_blender.rendering.gpu.strokes import GpuStrokePass

out = Path(os.environ['CROQUIS_TEST_OUT'])
out.mkdir(parents=True, exist_ok=True)
report = {'status': 'failed', 'scope': 'saved_project_colour_marker_cpu_gpu_differential'}
renderer = layers = tex = raster_only = reference_stroke_pass = None
gpu_maps = {}
try:
    scene = bpy.context.scene
    graph = bpy.context.evaluated_depsgraph_get()
    camera = sv.camera_from_object(scene.camera, graph, scene)
    source = sv.BlenderView(bpy.context, graph, camera)
    settings = presets.apply_preset(presets.DEFAULTS, 'colour_marker')
    settings['paper'] = 'white'
    started = time.perf_counter()
    view = drawing.View(source, *drawing.drawing_size(camera, 1280))
    cpu_maps = {}
    def capture_cpu(v, style, maps, fade):
        cpu_maps.update(maps)
        cpu_maps['fade'] = fade
        return None
    cpu = drawing.render(source, presets.line_style(settings), 1280, view=view,
        marker=presets.marker_style(settings), composition=presets.composition(settings), paper_kind='white',
        fill_provider=capture_cpu)
    expected = cpu.pixels()
    report['cpu_seconds'] = time.perf_counter()-started
    (out/'cpu-reference.png').write_bytes(vector.png_bytes(expected))
    renderer = GpuRenderer()
    original_paint = renderer.paint_pass.render
    def capture_gpu(values, **kwargs):
        gpu_maps.update(kwargs)
        gpu_maps['values'] = values
        return original_paint(values, **kwargs)
    renderer.paint_pass.render = capture_gpu
    layers, _, _ = renderer.render(source, RenderRequest(1280), settings)
    rgba = GpuStrokePass.read(layers.gpu_texture)
    reference_stroke_pass = GpuStrokePass()
    try:
        raster_only = reference_stroke_pass.render(cpu)
        raster_rgba = GpuStrokePass.read(raster_only)
        c0 = raster_rgba[:, :, :3]
        srgb0 = np.where(c0 <= .0031308, c0*12.92, 1.055*np.maximum(c0, 0)**(1/2.4)-.055)
        raster_only_pixels = np.clip(np.rint(srgb0*255), 0, 255).astype(np.uint8)
        report['raster_only_ssim'] = float(structural_similarity(expected, raster_only_pixels, channel_axis=-1, data_range=255))
        (out/'cpu-layers-gpu-raster.png').write_bytes(vector.png_bytes(raster_only_pixels))
    finally:
        raster_only = None
        reference_stroke_pass.close()
    report['stroke_outline_shape_mismatches'] = sum(a.outline.shape != b.outline.shape for a, b in zip(cpu.strokes, layers.strokes))
    report['stroke_outline_max_error'] = max((float(np.abs(a.outline-b.outline).max())
        for a,b in zip(cpu.strokes,layers.strokes) if a.outline.shape==b.outline.shape), default=0)
    if cpu.fill is not None and getattr(layers, 'gpu_fill_texture', None) is not None:
        fill = renderer.paint_pass.readback(layers.gpu_fill_texture)[:, :, :3]
        report['fill_mean_absolute_error'] = float(np.abs(cpu.fill-fill).mean())
        report['fill_max_absolute_error'] = float(np.abs(cpu.fill-fill).max())
        (out/'fill-difference-x8.png').write_bytes(vector.png_bytes(np.clip(np.abs(cpu.fill-fill)*8*255, 0, 255).astype(np.uint8)))
        report['map_differences'] = {}
        for key in ('values', 'plane', 'angles', 'jitter', 'colour', 'tone', 'fade'):
            a, b = cpu_maps[key], gpu_maps[key]
            if a is not None and b is not None:
                report['map_differences'][key] = {'changed': int((a != b).sum()),
                                                  'max': float(np.abs(a-b).max(initial=0))}
        tex = original_paint(cpu_maps['values'], plane=cpu_maps['plane'], angles=cpu_maps['angles'],
            jitter=cpu_maps['jitter'], colour=cpu_maps['colour'], tone=cpu_maps['tone'],
            style=presets.marker_style(settings), scale=view.bh/1000, fade=cpu_maps['fade'])
        same_maps = renderer.paint_pass.readback(tex)[:, :, :3]
        report['same_maps_fill_mean_error'] = float(np.abs(cpu.fill-same_maps).mean())
        report['same_maps_fill_max_error'] = float(np.abs(cpu.fill-same_maps).max())
    c = rgba[:, :, :3]
    nominal = np.where(c <= .0031308, c*12.92, 1.055*np.maximum(c, 0)**(1/2.4)-.055)
    actual = np.clip(np.rint(nominal*255), 0, 255).astype(np.uint8)
    (out/'gpu-actual.png').write_bytes(vector.png_bytes(actual))
    delta = np.abs(actual.astype(np.int16)-expected.astype(np.int16))
    score, similarity = structural_similarity(expected, actual, channel_axis=-1, data_range=255, full=True)
    subject = view.index >= 0
    subject_score = float(similarity[subject].mean())
    mae = float(delta.mean()/255)
    subject_mae = float(delta[subject].mean()/255)
    report.update(status='passed' if score >= .99 and subject_score >= .99 and
                  mae <= 2/255 and subject_mae <= 2/255 else 'failed',
                  ssim=float(score), subject_ssim=subject_score, mean_absolute_error=mae,
                  subject_mean_absolute_error=subject_mae, max_byte_error=int(delta.max()),
                  cpu_strokes=len(cpu.strokes), gpu_strokes=len(layers.strokes), triangles=len(source))
    (out/'difference-x8.png').write_bytes(vector.png_bytes(np.minimum(delta*8, 255).astype(np.uint8)))
except Exception as exc:
    report['error'] = repr(exc)
    report['traceback'] = traceback.format_exc()
finally:
    # The captured paint arguments retain the resident face-map texture.
    gpu_maps.clear()
    layers = tex = raster_only = None
    if renderer: renderer.close()
    if reference_stroke_pass: reference_stroke_pass.close()
    renderer = reference_stroke_pass = None
    sv.unregister()
    gc.collect()
    (out/'saved-project-comparison.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print('CROQUIS_SAVED_COMPARISON=' + json.dumps(report))
sys.exit(0 if report['status'] == 'passed' else 1)
