"""Every incremental frame must match a newly constructed renderer."""
import gc
import json
import os
import sys
import traceback
from pathlib import Path

import bpy
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from croquis_blender import scene_view as sv
from croquis_blender.core import presets
from croquis_blender.rendering import RenderRequest
from croquis_blender.rendering.gpu.renderer import GpuRenderer
from croquis_blender.rendering.gpu.strokes import GpuStrokePass

out = Path(os.environ['CROQUIS_TEST_OUT'])
out.mkdir(parents=True, exist_ok=True)
report = {'status': 'failed', 'suite': 'gpu_cache', 'cases': {}}
renderer = fresh = layers = reference = None
observed_updates = []
invalidate_updates = sv.GeometryCache.invalidate_updates


def observe_updates(self, updates):
    updates = tuple(updates)
    for update in updates:
        item = getattr(update, 'id', None)
        observed_updates.append({'type': getattr(getattr(item, 'bl_rna', None), 'identifier', ''),
            'name': getattr(item, 'name', ''),
            'geometry': bool(getattr(update, 'is_updated_geometry', False)),
            'transform': bool(getattr(update, 'is_updated_transform', False)),
            'shading': bool(getattr(update, 'is_updated_shading', False))})
    return invalidate_updates(self, updates)


sv.GeometryCache.invalidate_updates = observe_updates
try:
    scene = bpy.context.scene
    scene.render.resolution_x, scene.render.resolution_y = 160, 120
    scene.render.resolution_percentage = 100
    # Coincident imported surfaces can carry different materials. Exercise
    # the explicitly identified reference ID resolver and its invalidation.
    for name, colour in (('Cache red', (.8, .04, .02, 1)), ('Cache blue', (.02, .05, .8, 1))):
        bpy.ops.mesh.primitive_plane_add(size=4, location=(0, 0, -1.01))
        material = bpy.data.materials.new(name)
        material.diffuse_color = colour
        # Blender 5.3 creates a Principled material by default. Croquis reads
        # its Base Color before the viewport diffuse colour.
        if material.use_nodes:
            material.node_tree.nodes['Principled BSDF'].inputs['Base Color'].default_value = colour
        bpy.context.object.data.materials.append(material)
    cache = sv.GeometryCache()
    renderer = GpuRenderer()
    renderer.stroke_pass.batch_threshold = 0
    settings = presets.apply_preset(presets.DEFAULTS, 'colour_marker')
    for case in ('cold', 'strength', 'nib', 'paper', 'material', 'alpha', 'camera', 'geometry'):
        observed_updates.clear()
        if case == 'strength': settings['strength'] = 140
        if case == 'nib': settings['nib'] = 42
        if case == 'paper': settings['paper'] = 'kraft'
        if case == 'material':
            material = bpy.data.materials['Cache red']
            material.diffuse_color = (.1, .8, .04, 1)
            if material.use_nodes:
                material.node_tree.nodes['Principled BSDF'].inputs['Base Color'].default_value = (.1, .8, .04, 1)
        if case == 'alpha': settings['opacity'] = 50
        if case == 'camera': scene.camera.location.x += .23
        if case == 'geometry':
            bpy.data.objects['Cube'].data.vertices[0].co.x += .19
            bpy.data.objects['Cube'].data.update()
        bpy.context.view_layer.update()
        graph = bpy.context.evaluated_depsgraph_get()
        camera = sv.camera_from_object(scene.camera, graph, scene)
        source = sv.BlenderView(bpy.context, graph, camera, cache=cache)
        request = RenderRequest(160, transparent=case in ('alpha', 'camera', 'geometry'))
        layers, _, metrics = renderer.render(source, request, settings)
        actual = GpuStrokePass.read(layers.gpu_texture)
        fresh = GpuRenderer()
        fresh.stroke_pass.batch_threshold = 0
        reference, _, _ = fresh.render(source, request, settings)
        expected = GpuStrokePass.read(reference.gpu_texture)
        error = float(np.abs(actual-expected).max())
        if error > 3e-6:
            raise AssertionError(f'{case}: incremental/rebuild mismatch {error}')
        if case in ('strength', 'nib', 'paper', 'alpha') and not metrics['view_cache_hit']:
            raise AssertionError(f'{case}: unchanged geometry/view was rebuilt')
        if case in ('camera', 'geometry') and metrics['view_cache_hit']:
            raise AssertionError(f'{case}: stale view survived an edit')
        if not getattr(renderer._view, '_exact_material_ids', False):
            raise AssertionError('Fixture did not exercise the coplanar material resolver')
        report['cases'][case] = {'status': 'passed', 'max_absolute_error': error,
                                  'view_cache_hit': metrics['view_cache_hit'],
                                  'depsgraph_events': list(observed_updates),
                                  'material_surface_resolution_ms': metrics['material_surface_resolution_ms'],
                                  'coverage_cache_hit': renderer.stroke_pass.last_metrics['coverage_cache_hit']}
        fresh.close()
        fresh = reference = layers = None
    report['status'] = 'passed'
except Exception as exc:
    report['error'] = repr(exc)
    report['traceback'] = traceback.format_exc()
finally:
    sv.GeometryCache.invalidate_updates = invalidate_updates
    if renderer: renderer.close()
    if fresh: fresh.close()
    renderer = fresh = layers = reference = None
    sv.unregister()
    gc.collect()
    (out/'gpu-cache-smoke.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print('CROQUIS_GPU_CACHE_RESULT=' + json.dumps(report))
sys.exit(0 if report['status'] == 'passed' else 1)
