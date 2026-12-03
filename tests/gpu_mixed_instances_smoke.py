"""Compare the mixed local/world GPU drawing with a cold world-space render."""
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
out = Path(os.environ["CROQUIS_TEST_OUT"])
out.mkdir(parents=True, exist_ok=True)
result = {
    "status": "failed",
    "suite": "gpu",
    "scope": "mixed_local_collection_geometry_nodes_and_world_fallback_render",
    "backend_requested": os.getenv("CROQUIS_GPU_BACKEND") or None,
}
depth_pass = None
local_id_texture = None


def check(condition, message):
    if not condition:
        raise AssertionError(message)


try:
    import gpu
    gpu.init()
    backend = str(gpu.platform.backend_type_get()).lower()
    result.update({
        "blender": bpy.app.version_string,
        "backend_effective": backend,
        "gpu": str(gpu.platform.vendor_get()) + " / " + str(gpu.platform.renderer_get()),
    })
    requested = result["backend_requested"]
    if requested and backend != requested.lower():
        raise RuntimeError(f"GPU backend mismatch: requested {requested}, got {backend}")

    from croquis_blender.scene_view import BlenderView, camera_from_object
    from croquis_blender.scene_geometry import GeometryCache
    from croquis_blender.core import presets
    from croquis_blender.core.visibility import clip_matrix
    from croquis_blender.rendering import RenderRequest
    from croquis_blender.rendering.gpu.depth import GpuDepthPass
    from croquis_blender.rendering.gpu.renderer import GpuRenderer
    from croquis_blender.rendering.gpu.strokes import GpuStrokePass

    scene = bpy.context.scene
    scene.render.resolution_x = 256
    scene.render.resolution_y = 192
    scene.render.resolution_percentage = 100
    scene.render.pixel_aspect_x = 1.0
    scene.render.pixel_aspect_y = 1.0
    for obj in tuple(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)

    # One shared local mesh appears directly, through a collection instance,
    # and three times through Geometry Nodes.
    vertices = [
        (-0.5, -0.5, -0.5), (0.5, -0.5, -0.5),
        (0.5, 0.5, -0.5), (-0.5, 0.5, -0.5),
        (-0.5, -0.5, 0.5), (0.5, -0.5, 0.5),
        (0.5, 0.5, 0.5), (-0.5, 0.5, 0.5),
    ]
    faces = [
        (0, 1, 2, 3), (4, 7, 6, 5), (0, 4, 5, 1),
        (1, 5, 6, 2), (2, 6, 7, 3), (4, 0, 3, 7),
    ]
    shared_mesh = bpy.data.meshes.new("R6 GPU shared cube mesh")
    shared_mesh.from_pydata(vertices, [], faces)
    shared_mesh.update()
    direct = bpy.data.objects.new("R6 GPU direct shared mesh", shared_mesh)
    scene.collection.objects.link(direct)
    direct.location = (-4.0, 0.0, 0.0)

    source_collection = bpy.data.collections.new("R6 GPU collection source")
    collection_source = bpy.data.objects.new("R6 GPU collection mesh", shared_mesh)
    source_collection.objects.link(collection_source)
    collection_instancer = bpy.data.objects.new("R6 GPU collection placement", None)
    scene.collection.objects.link(collection_instancer)
    collection_instancer.instance_type = "COLLECTION"
    collection_instancer.instance_collection = source_collection
    collection_instancer.location = (-2.0, 0.0, 0.0)
    collection_instancer.scale = (-1.0, 1.0, 1.0)

    gn_source_collection = bpy.data.collections.new("R6 GPU Geometry Nodes source")
    gn_prototype = bpy.data.objects.new("R6 GPU Geometry Nodes prototype", shared_mesh)
    gn_source_collection.objects.link(gn_prototype)
    host_mesh = bpy.data.meshes.new("R6 GPU Geometry Nodes host mesh")
    gn_instancer = bpy.data.objects.new("R6 GPU Geometry Nodes placements", host_mesh)
    scene.collection.objects.link(gn_instancer)
    gn_group = bpy.data.node_groups.new("R6 GPU local source instances", "GeometryNodeTree")
    gn_group.interface.new_socket(name="Geometry", in_out="OUTPUT",
                                  socket_type="NodeSocketGeometry")
    line = gn_group.nodes.new("GeometryNodeMeshLine")
    line.inputs["Count"].default_value = 3
    line.inputs["Offset"].default_value = (2.0, 0.0, 0.0)
    object_info = gn_group.nodes.new("GeometryNodeObjectInfo")
    object_info.inputs["Object"].default_value = gn_prototype
    if "As Instance" in object_info.inputs:
        object_info.inputs["As Instance"].default_value = True
    instance_on_points = gn_group.nodes.new("GeometryNodeInstanceOnPoints")
    group_output = gn_group.nodes.new("NodeGroupOutput")
    gn_group.links.new(line.outputs["Mesh"], instance_on_points.inputs["Points"])
    gn_group.links.new(object_info.outputs["Geometry"],
                       instance_on_points.inputs["Instance"])
    gn_group.links.new(instance_on_points.outputs["Instances"],
                       group_output.inputs["Geometry"])
    modifier = gn_instancer.modifiers.new("R6 GPU Geometry Nodes instances", "NODES")
    modifier.node_group = gn_group

    # Blender exposes the legacy curve and may also expose a converted mesh
    # entry. The legacy entry uses a world-space fallback for its own range.
    curve_data = bpy.data.curves.new("R6 GPU fallback curve", "CURVE")
    curve_data.dimensions = "3D"
    spline = curve_data.splines.new("POLY")
    spline.points.add(1)
    spline.points[0].co = (-0.8, 0.0, 0.25, 1.0)
    spline.points[1].co = (0.8, 0.0, 0.25, 1.0)
    curve_data.bevel_depth = 0.12
    curve_data.bevel_resolution = 2
    curve = bpy.data.objects.new("R6 GPU ineligible curve", curve_data)
    scene.collection.objects.link(curve)
    curve.location = (2.0, -0.75, 0.0)

    camera_data = bpy.data.cameras.new("R6 GPU camera")
    camera_data.type = "ORTHO"
    camera_data.ortho_scale = 11.0
    camera_obj = bpy.data.objects.new("R6 GPU camera", camera_data)
    scene.collection.objects.link(camera_obj)
    camera_obj.location = (0.0, -16.0, 0.0)
    camera_obj.rotation_euler = (np.pi / 2.0, 0.0, 0.0)
    scene.camera = camera_obj

    bpy.context.view_layer.update()
    depsgraph = bpy.context.evaluated_depsgraph_get()
    curve_mesh_matrices = [np.asarray(item.matrix_world, dtype=np.float64).copy()
                           for item in depsgraph.object_instances
                           if item.object.original == curve and item.object.type == "MESH"]
    camera = camera_from_object(camera_obj.evaluated_get(depsgraph), depsgraph, scene)
    mixed = BlenderView(bpy.context, depsgraph, camera, cache=GeometryCache())
    cold = BlenderView(bpy.context, depsgraph, camera, cache=GeometryCache())
    check(np.array_equal(mixed.snapshot.triangles, cold.snapshot.triangles),
          "mixed capture exactly matches a second cold world-space capture")
    check(mixed.gpu_local_complete and mixed.snapshot.local_geometry_complete,
          "mixed local and fallback geometry is complete")

    live_instances = [instance for instance in mixed.gpu_local_instances
                      if len(instance.asset.triangles)]
    cursor = 0
    for instance in mixed.snapshot.instances:
        check(instance.triangle_offset == cursor,
              "snapshot instance ranges preserve world face-ID order")
        cursor += instance.triangle_count
    check(cursor == len(cold.snapshot.triangles),
          "snapshot local ranges cover the complete cold world capture")
    check(len(live_instances) >= 5,
          f"fixture has collection and Geometry Nodes mesh instances: {len(live_instances)}")

    direct_matrix = np.asarray(direct.matrix_world, dtype=np.float64).copy()
    direct_instance = next((instance for instance in live_instances
                             if np.array_equal(instance.matrix, direct_matrix)), None)
    check(direct_instance is not None,
          "direct shared mesh is present in the local instance table")
    shared_key = direct_instance.asset.key if direct_instance is not None else None
    shared_mesh_instances = [instance for instance in live_instances
                             if instance.asset.key == shared_key]
    unique_live_assets = {instance.asset.key for instance in live_instances}
    asset_inventory = []
    for key in sorted(unique_live_assets):
        entries = [instance for instance in live_instances if instance.asset.key == key]
        asset_inventory.append({
            "key_prefix": bytes(key).hex()[:12],
            "triangle_count": len(entries[0].asset.triangles),
            "instance_count": len(entries),
            "offsets": [int(instance.triangle_offset) for instance in entries],
            "translations": [instance.matrix[:3, 3].tolist() for instance in entries],
            "identity_matrix_count": sum(
                np.array_equal(instance.matrix, np.eye(4)) for instance in entries),
        })
    result["asset_inventory"] = asset_inventory
    check(len(shared_mesh_instances) >= 5,
          "collection and Geometry Nodes placements reuse the direct mesh asset")
    curve_instances = [instance for instance in live_instances
                       if instance.asset.key != shared_key]
    fallback_instances = [instance for instance in curve_instances
                          if np.array_equal(instance.matrix, np.eye(4))]
    check(len(fallback_instances) == 1,
          "legacy curve entry has one identity-matrix world fallback")
    converted_instances = [instance for instance in curve_instances
                           if not np.array_equal(instance.matrix, np.eye(4))]
    check(len(converted_instances) == len(curve_mesh_matrices)
          and all(np.array_equal(instance.matrix, matrix)
                  for instance, matrix in zip(converted_instances, curve_mesh_matrices)),
          f"converted curve meshes retain their evaluated placement: {asset_inventory}")

    order_mismatches = []
    for instance in live_instances:
        first = instance.triangle_offset
        last = first + len(instance.asset.triangles)
        world_vertices = (instance.asset.vertices @ instance.matrix[:3, :3].T
                          + instance.matrix[:3, 3])
        expected = world_vertices[instance.asset.triangles]
        if not np.array_equal(cold.snapshot.triangles[first:last], expected):
            order_mismatches.append({
                "offset": int(first),
                "triangles": int(len(expected)),
                "max_abs_error": float(np.max(np.abs(
                    cold.snapshot.triangles[first:last] - expected))),
            })
    check(not order_mismatches,
          f"local asset matrices retain world-space face order: {order_mismatches[:3]}")

    width, height = 192, 144
    mvp = clip_matrix(camera)
    depth_pass = GpuDepthPass()
    local_depth, local_ids, local_metrics = depth_pass.render(
        mixed.snapshot.triangles, mvp, width, height, camera.perspective,
        local_instances=mixed.gpu_local_instances)
    local_id_texture = depth_pass.id_texture
    cold_depth, cold_ids, cold_metrics = depth_pass.render(
        cold.snapshot.triangles, mvp, width, height, camera.perspective)
    if local_id_texture is None:
        raise AssertionError("local instance path did not retain the native R32UI ID texture")
    check(local_metrics.get("projection") == "gpu_fp64_local_instances"
          and local_metrics.get("local_geometry") is True
          and local_metrics.get("cpu_fallback") is False,
          f"local render did not use the GPU instance path: {local_metrics}")
    check(cold_metrics.get("cpu_fallback") is False,
          f"world-space reference did not use the GPU projector: {cold_metrics}")
    expected_asset_uploads = len(unique_live_assets)
    check(local_metrics.get("local_mesh_cache_misses") == expected_asset_uploads
          and local_metrics.get("local_mesh_cache_hits")
          == len(live_instances) - expected_asset_uploads,
          "GPU projector uploads each unique mesh once and reuses it for placements")

    local_mask = local_ids >= 0
    cold_mask = cold_ids >= 0
    union = local_mask | cold_mask
    interior = np.zeros_like(union)
    interior[1:-1, 1:-1] = (
        union[1:-1, 1:-1] & union[:-2, 1:-1] & union[2:, 1:-1]
        & union[1:-1, :-2] & union[1:-1, 2:])
    ring = union & ~interior
    mask_delta = local_mask ^ cold_mask
    outside_delta = int((mask_delta & ~ring).sum())
    common_interior = local_mask & cold_mask & interior
    id_mismatch = int((local_ids[common_interior] != cold_ids[common_interior]).sum())
    q_error = np.abs(local_depth[common_interior] - cold_depth[common_interior])
    q_ok = np.isclose(local_depth[common_interior], cold_depth[common_interior],
                      rtol=1e-4, atol=1e-6)
    result["comparison"] = {
        "reference": "GPU projection of cold captured world-space triangles",
        "cold_capture_triangles": int(len(cold.snapshot.triangles)),
        "live_local_instances": len(live_instances),
        "unique_nonempty_assets": len(unique_live_assets),
        "shared_mesh_instance_count": len(shared_mesh_instances),
        "fallback_instance_count": len(fallback_instances),
        "converted_curve_instance_count": len(converted_instances),
        "coverage_union_pixels": int(union.sum()),
        "coverage_delta_pixels": int(mask_delta.sum()),
        "coverage_delta_outside_boundary": outside_delta,
        "interior_pixels_compared": int(common_interior.sum()),
        "triangle_id_mismatch_pixels": id_mismatch,
        "depth_max_abs_error": float(q_error.max()) if q_error.size else 0.0,
        "depth_tolerance_failures": int((~q_ok).sum()),
        "local_gpu_metrics": local_metrics,
        "cold_world_gpu_metrics": cold_metrics,
    }
    check(outside_delta == 0,
          f"local/cold world coverage differs outside one-pixel boundary: {outside_delta}")
    check(id_mismatch == 0,
          f"local/cold world face IDs differ in the shared interior: {id_mismatch}")
    check(bool(np.all(q_ok)),
          f"local/cold world depth exceeds rtol=1e-4 / atol=1e-6: "
          f"{int((~q_ok).sum())} pixels")
    check(bool(local_mask.any()) and bool(cold_mask.any()),
          "both GPU paths rasterize the mixed fixture")

    # Exercise shading, shadows, strokes and final composition through the
    # renderer with the same captured inputs and camera on both paths.
    cold.gpu_local_complete = False
    settings = presets.apply_preset(presets.DEFAULTS, "colour_marker")
    settings["shadows"] = True
    renderer = GpuRenderer()
    eager_renderer = GpuRenderer(resident_outlines=False)
    fallback_renderer = GpuRenderer()
    try:
        def render_rgba(active_renderer, view):
            frame, _passes, metrics = active_renderer.render(view, RenderRequest(width), settings)
            return GpuStrokePass.read(frame.gpu_texture), metrics

        local_rgba, local_render = render_rgba(renderer, mixed)
        local_outlines = renderer._view.outline.copy()
        local_segments = renderer._view.segs.copy()
        cold_rgba, cold_render = render_rgba(renderer, cold)
        check(local_render["depth"].get("local_geometry") is True
              and cold_render["depth"].get("local_geometry") is not True,
              "renderer used distinct local and cold world-space projection paths")
        check(local_render["resident_face_maps_used"]
              and local_render["shadow_sampling"].get("resident_flags"),
              "mixed render exercised resident fill and shadows")
        for metrics in (local_render, cold_render):
            check(metrics["depth"]["readback_bytes"] == width * height * 4,
                  "camera readback contains the ID attachment only")
            check(metrics["outline_classification"].get("segments", 0) > 0,
                  "mixed render classified outlines against resident depth")
            check(metrics["depth"]["depth_readback_bytes"] == 0,
                  "mixed render left camera depth on the GPU")
        eager_rgba, eager_metrics = render_rgba(eager_renderer, mixed)
        check(eager_metrics["depth"]["depth_readback_bytes"] == width * height * 4,
              "eager baseline read the full depth attachment")
        check(np.array_equal(eager_renderer._view.outline, local_outlines)
              and np.array_equal(eager_renderer._view.segs, local_segments)
              and np.array_equal(eager_rgba, local_rgba),
              "resident outline flags, segments and final RGBA match eager readback exactly")

        # Refuse the outline dispatch while leaving the resident edge runs
        # available. The hybrid renderer must recover the original raster.
        fallback_renderer.visibility_pass.classify_outlines = lambda *_args: None
        fallback_rgba, fallback_metrics = render_rgba(fallback_renderer, mixed)
        check(fallback_metrics["depth"].get("depth_fallback_readback") is True
              and fallback_metrics["depth"]["depth_readback_bytes"] == width * height * 4,
              "outline failure materialized exactly one camera depth attachment")
        check(np.array_equal(fallback_renderer._view.zbuf, eager_renderer._view.zbuf)
              and np.array_equal(fallback_rgba, eager_rgba),
              "deferred fallback preserves depth orientation and final RGBA")
        max_rgba_error = float(np.max(np.abs(local_rgba - cold_rgba)))
        check(max_rgba_error == 0.0,
              f"mixed renderer differs from the cold world drawing: max RGBA error {max_rgba_error}")
        result["render_comparison"] = {
            "max_rgba_error": max_rgba_error,
            "local_projection": local_render["depth"]["projection"],
            "cold_projection": cold_render["depth"]["projection"],
            "resident_face_maps": local_render["resident_face_maps_used"],
            "eager_and_fallback_rgba_exact": True,
            "depth_readback_bytes_avoided": eager_metrics["depth"]["depth_readback_bytes"],
            "local_outline_classification": local_render["outline_classification"],
        }
    finally:
        fallback_renderer.close()
        eager_renderer.close()
        renderer.close()
    result["status"] = "passed"
except Exception as exc:
    result["error"] = repr(exc)
    result["traceback"] = traceback.format_exc()
finally:
    if depth_pass is not None:
        # Drop aliases before closing the framebuffer/projector resources.
        try:
            local_id_texture = None
            depth_pass.texture = None
            depth_pass.id_texture = None
            depth_pass.close()
        except Exception:
            result.setdefault("cleanup_errors", []).append(traceback.format_exc())
    gc.collect()
    (out / "gpu-mixed-instances-smoke.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8")
    print("CROQUIS_GPU_MIXED_INSTANCES_RESULT=" + json.dumps(result, sort_keys=True))

sys.exit(0 if result["status"] == "passed" else 1)
