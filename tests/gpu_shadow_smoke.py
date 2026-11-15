"""Real GPU ray reconstruction and four-sample shadow settling differential."""
import gc
import json
import math
import os
import sys
import traceback
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from croquis_blender import scene_view as sv
from croquis_blender.core import drawing, marker, shadow, vector
from croquis_blender.rendering.gpu.shadow import GpuShadowPass
from croquis_blender.rendering.gpu.depth import GpuDepthPass

out = Path(os.environ['CROQUIS_TEST_OUT'])
out.mkdir(parents=True, exist_ok=True)
report = {'status': 'failed', 'suite': 'gpu_shadow', 'cases': {}, 'cpu_fallback': False}
gpu_pass = None
depth_pass = None
try:
    import gpu
    gpu.init()
    backend = gpu.platform.backend_type_get().lower()
    requested = os.getenv('CROQUIS_GPU_BACKEND')
    if requested and requested != backend:
        raise AssertionError(f'Requested {requested}, got {backend}')
    report['backend'] = backend
    scene = bpy.context.scene
    for obj in list(scene.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    bpy.ops.mesh.primitive_cube_add(size=2, location=(0, 0, 1))
    bpy.ops.mesh.primitive_cylinder_add(vertices=32, radius=.6, depth=3, location=(2, .4, 1.5))
    bpy.ops.mesh.primitive_plane_add(size=12)
    floor = bpy.context.object
    bpy.ops.object.camera_add(location=(7, -10, 8))
    cam = bpy.context.object
    cam.rotation_euler = (Vector((.5, 0, 1)) - cam.location).to_track_quat('-Z', 'Y').to_euler()
    cam.data.ortho_scale = 12
    scene.camera = cam
    bpy.ops.object.light_add(type='SUN', rotation=(math.radians(40), math.radians(20), math.radians(-30)))
    scene.render.resolution_x, scene.render.resolution_y = 384, 240
    gpu_pass = GpuShadowPass()
    depth_pass = GpuDepthPass()
    for geometry in ('floor', 'virtual_ground'):
        if geometry == 'virtual_ground':
            bpy.data.objects.remove(floor, do_unlink=True)
        for projection in ('PERSP', 'ORTHO'):
            cam.data.type = projection
            bpy.context.view_layer.update()
            depsgraph = bpy.context.evaluated_depsgraph_get()
            camera = sv.camera_from_object(cam, depsgraph, scene)
            source = sv.BlenderView(bpy.context, depsgraph, camera)
            view = drawing.View(source, 384, 240)
            for kind in ('classic', 'sun'):
                light = marker.light_direction(camera, source.scene, kind)
                _, _, normals, _ = marker.face_values(view.index, view.tris, camera, light)
                pack = shadow.shadow_map(view.tris, light)
                model = view.index >= 0
                expected_cast = shadow.settled(lambda at: shadow.cast_shadow(view, normals, light, pack, at), model)
                expected_ground = shadow.settled(lambda at: shadow.ground_shadow(view, light, pack=pack, at=at), ~model)
                if geometry == 'virtual_ground' and not expected_ground.any():
                    raise AssertionError('Fixture must exercise nonempty ground shadows')
                gpu_pack = shadow.shadow_map(view.tris, light, depth_provider=depth_pass.render)
                for native in (False, True):
                    name = f'{geometry}_{projection.lower()}_{kind}_{"native" if native else "uploaded"}'
                    gpu_pass.shadow_texture = depth_pass.texture if native else None
                    actual_cast, actual_ground = gpu_pass.render(view, normals, light, gpu_pack if native else pack)
                    metrics = {}
                    for label, expected, actual in (('model', expected_cast, actual_cast),
                                                     ('ground', expected_ground, actual_ground)):
                        union = int((expected | actual).sum())
                        iou = float((expected & actual).sum() / union) if union else 1.0
                        metrics[label] = {'iou': iou, 'changed_pixels': int((expected != actual).sum()),
                                          'expected_pixels': int(expected.sum()), 'actual_pixels': int(actual.sum())}
                        rgb = np.stack((expected, actual, expected & actual), axis=2).astype(np.uint8) * 255
                        (out / f'{name}-{label}.png').write_bytes(vector.png_bytes(rgb))
                        if iou < .98:
                            raise AssertionError(f'{name} {label}: IoU {iou:.6g} < .98')
                    report['cases'][name] = {'status': 'passed', **metrics, 'metrics': dict(gpu_pass.last_metrics)}
    report['status'] = 'passed'
except Exception as exc:
    report['error'] = repr(exc)
    report['traceback'] = traceback.format_exc()
finally:
    if gpu_pass is not None:
        gpu_pass.close()
    gpu_pass = None
    if depth_pass is not None:
        depth_pass.close()
    depth_pass = None
    sv.unregister()
    gc.collect()
    (out / 'gpu-shadow-smoke.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print('CROQUIS_GPU_SHADOW_RESULT=' + json.dumps(report))
sys.exit(0 if report['status'] == 'passed' else 1)
