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
reference_cache = reference_source = None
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
    # Give one cube face the same alpha-image material used to identify a
    # figure on a sheet. The local asset must filter its two loop triangles
    # while keeping the world-space face-ID ordering used by the rest of the
    # renderer.
    cutout_image = bpy.data.images.new("GPU cache cutout", 2, 2, alpha=True)
    cutout_image.pixels.foreach_set(np.tile(
        np.array((1.0, 1.0, 1.0, 1.0), dtype=np.float32), 4))
    cutout_image.update()
    cutout_material = bpy.data.materials.new("GPU cache cutout material")
    cutout_material.use_nodes = True
    cutout_nodes = cutout_material.node_tree.nodes
    cutout_texture = cutout_nodes.new("ShaderNodeTexImage")
    cutout_texture.image = cutout_image
    cutout_bsdf = cutout_nodes["Principled BSDF"]
    cutout_material.node_tree.links.new(
        cutout_texture.outputs["Color"], cutout_bsdf.inputs["Base Color"])
    cutout_material.node_tree.links.new(
        cutout_texture.outputs["Alpha"], cutout_bsdf.inputs["Alpha"])
    cube = bpy.data.objects["Cube"]
    cube.data.materials.append(cutout_material)
    cutout_slot = len(cube.data.materials) - 1
    cube.data.polygons[0].material_index = cutout_slot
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
    for case in ('cold', 'strength', 'nib', 'paper', 'material', 'alpha', 'camera',
                 'instance_transform', 'geometry'):
        observed_updates.clear()
        core_reads_before = cache.core_foreach_get_calls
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
        if case == 'instance_transform':
            cube = bpy.data.objects['Cube']
            cube.location.x += .17
            cube.scale = (-1.1, .65, 1.25)
        if case == 'geometry':
            bpy.data.objects['Cube'].data.vertices[0].co.x += .19
            bpy.data.objects['Cube'].data.update()
        bpy.context.view_layer.update()
        graph = bpy.context.evaluated_depsgraph_get()
        camera = sv.camera_from_object(scene.camera, graph, scene)
        source = sv.BlenderView(bpy.context, graph, camera, cache=cache)
        core_capture_reads = cache.core_foreach_get_calls - core_reads_before
        evaluated_cube = bpy.data.objects["Cube"].evaluated_get(graph)
        filtered_slots = sv.cutout_slots(evaluated_cube, evaluated_cube.data)
        if filtered_slots != {cutout_slot}:
            raise AssertionError(f"{case}: alpha image did not produce the expected cutout slot")
        cutout_asset = cache.local_asset(evaluated_cube, evaluated_cube.data,
                                        filtered_slots)
        if cutout_asset is None or len(cutout_asset.triangles) != 10:
            raise AssertionError(f"{case}: local asset did not remove the cutout face triangles")
        cube_instance = next((item for item in source.gpu_local_instances
                              if item.asset.key == cutout_asset.key), None)
        if cube_instance is None:
            raise AssertionError(f"{case}: local instance table omitted the filtered cube")
        begin = cube_instance.triangle_offset
        end = begin + len(cube_instance.asset.triangles)
        expected_cutout_tris = (
            cube_instance.asset.vertices @ cube_instance.matrix[:3, :3].T
            + cube_instance.matrix[:3, 3])[cube_instance.asset.triangles]
        if not np.array_equal(source._tris[begin:end], expected_cutout_tris):
            raise AssertionError(f"{case}: cutout local order differs from world triangle order")
        request = RenderRequest(160, transparent=case in (
            'alpha', 'camera', 'instance_transform', 'geometry'))
        layers, _, metrics = renderer.render(source, request, settings)
        actual = GpuStrokePass.read(layers.gpu_texture)
        if not source.gpu_local_complete:
            raise AssertionError(f'{case}: fixture did not qualify for local mesh projection')
        if not metrics.get('depth', {}).get('local_geometry'):
            raise AssertionError(f'{case}: local mesh projection was not used')
        if case == 'camera':
            if core_capture_reads != 0:
                raise AssertionError('Camera edit recaptured unchanged mesh arrays')
            if metrics['depth'].get('local_mesh_upload_bytes') != 0:
                raise AssertionError('Camera edit re-uploaded unchanged local mesh data')
        if case == 'instance_transform' and metrics['depth'].get('local_mesh_upload_bytes') != 0:
            raise AssertionError('Instance transform re-uploaded unchanged local mesh data')
        fresh = GpuRenderer()
        fresh.stroke_pass.batch_threshold = 0
        reference_cache = sv.GeometryCache()
        reference_source = sv.BlenderView(bpy.context, graph, camera,
                                          cache=reference_cache)
        reference_source.gpu_local_complete = False
        reference, _, reference_metrics = fresh.render(reference_source, request, settings)
        if reference_metrics.get('depth', {}).get('local_geometry'):
            raise AssertionError(f'{case}: world-space comparison used local projection')
        expected = GpuStrokePass.read(reference.gpu_texture)
        error = float(np.abs(actual-expected).max())
        if error > 3e-6:
            raise AssertionError(f'{case}: incremental/rebuild mismatch {error}')
        if case in ('strength', 'nib', 'paper', 'alpha') and not metrics['view_cache_hit']:
            raise AssertionError(f'{case}: unchanged geometry/view was rebuilt')
        if case in ('camera', 'instance_transform', 'geometry') and metrics['view_cache_hit']:
            raise AssertionError(f'{case}: stale view survived an edit')
        if not getattr(renderer._view, '_exact_material_ids', False):
            raise AssertionError('Fixture did not exercise the coplanar material resolver')
        report['cases'][case] = {'status': 'passed', 'max_absolute_error': error,
                                  'view_cache_hit': metrics['view_cache_hit'],
                                  'depsgraph_events': list(observed_updates),
                                  'mesh_capture_foreach_get_calls': core_capture_reads,
                                  'material_surface_resolution_ms': metrics['material_surface_resolution_ms'],
                                  'local_mesh_upload_bytes': metrics['depth'].get('local_mesh_upload_bytes', 0),
                                  'world_space_reference_error': error,
                                  'coverage_cache_hit': renderer.stroke_pass.last_metrics['coverage_cache_hit']}
        fresh.close()
        reference_cache.clear()
        reference_cache = reference_source = None
        fresh = reference = layers = None
    report['status'] = 'passed'
except Exception as exc:
    report['error'] = repr(exc)
    report['traceback'] = traceback.format_exc()
finally:
    sv.GeometryCache.invalidate_updates = invalidate_updates
    if renderer: renderer.close()
    if fresh: fresh.close()
    if reference_cache: reference_cache.clear()
    renderer = fresh = layers = reference = None
    reference_cache = reference_source = None
    sv.unregister()
    gc.collect()
    (out/'gpu-cache-smoke.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print('CROQUIS_GPU_CACHE_RESULT=' + json.dumps(report))
sys.exit(0 if report['status'] == 'passed' else 1)
