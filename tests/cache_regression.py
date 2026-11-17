"""Incremental geometry cache versus rebuild and image-content invalidation."""
import math
import os
import struct
import sys
from types import SimpleNamespace
import zlib
from pathlib import Path

import bpy
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from croquis_blender import scene_view as sv  # noqa: E402

failures = []


def check(condition, message):
    print(("ok   " if condition else "FAIL ") + message)
    if not condition:
        failures.append(message)


def mesh_arrays(view):
    return (view._tris, *view._geom[1:], *view.croquis_colours)


def compare_views(label, incremental, rebuilt):
    left, right = mesh_arrays(incremental), mesh_arrays(rebuilt)
    equal = len(left) == len(right) and all(np.array_equal(a, b) for a, b in zip(left, right))
    if not equal:
        for index, (a, b) in enumerate(zip(left, right)):
            if a.shape != b.shape or not np.array_equal(a, b):
                print(f"{label}: array {index}, incremental={a.shape}, rebuild={b.shape}, "
                      f"max_abs_diff={float(np.max(np.abs(a-b))) if a.shape == b.shape and a.size else 'shape mismatch'}")
    return equal


scene = bpy.context.scene
for obj in list(scene.objects):
    bpy.data.objects.remove(obj, do_unlink=True)
bpy.ops.mesh.primitive_cube_add(size=2, location=(0, 0, 0))
model = bpy.context.object
image = bpy.data.images.new("same-size-content-change", 2, 2, alpha=True)
image.pixels.foreach_set(np.tile(np.array((1.0, 0.0, 0.0, 1.0), dtype=np.float32), 4))
image.update()
material = bpy.data.materials.new("image material")
material.use_nodes = True
image_node = material.node_tree.nodes.new("ShaderNodeTexImage")
image_node.image = image
bsdf = material.node_tree.nodes.get("Principled BSDF")
material.node_tree.links.new(image_node.outputs["Color"], bsdf.inputs["Base Color"])
model.data.materials.append(material)
bpy.ops.object.camera_add(location=(6, -7, 5))
camera_obj = bpy.context.object
from mathutils import Vector  # noqa: E402
camera_obj.rotation_euler = (Vector((0, 0, 0)) - camera_obj.location).to_track_quat("-Z", "Y").to_euler()
depsgraph = bpy.context.evaluated_depsgraph_get()
camera = sv.camera_from_object(camera_obj, depsgraph, scene)

def image_rgba(colour):
    return np.tile(np.asarray((*colour, 1.0), dtype=np.float32), 4)


def write_fixed_png(path, colour):
    """Write a 2×2 RGBA PNG whose encoded size is independent of its pixels."""
    rgba = bytes(int(round(max(0.0, min(1.0, value)) * 255))
                 for value in (*colour, 1.0))
    raw = b"".join(b"\0" + rgba * 2 for _ in range(2))

    def chunk(kind, data):
        return (struct.pack(">I", len(data)) + kind + data
                + struct.pack(">I", zlib.crc32(kind + data) & 0xffffffff))

    png = (b"\x89PNG\r\n\x1a\n"
           + chunk(b"IHDR", struct.pack(">IIBBBBB", 2, 2, 8, 6, 0, 0, 0))
           + chunk(b"IDAT", zlib.compress(raw, level=0))
           + chunk(b"IEND", b""))
    path.write_bytes(png)


def compare_image_cache(cache, img, label):
    cache.begin_capture()
    actual = cache.read(img)
    fresh = sv._image_colour(img, {})
    same = (actual is None and fresh is None) or (
        actual is not None and fresh is not None
        and np.allclose(np.asarray(actual), np.asarray(fresh), atol=1e-6, rtol=0.0))
    check(same, f"{label}: ImageColourCache matches fresh _image_colour")
    return actual, fresh


# Clean file-backed image tests write only inside the runner's workspace output.
test_out = Path(os.environ["CROQUIS_TEST_OUT"]).resolve()
if not test_out.is_relative_to(ROOT.resolve()):
    raise RuntimeError(f"CROQUIS_TEST_OUT must stay inside the workspace: {test_out}")
test_out.mkdir(parents=True, exist_ok=True)
image_path = test_out / "image-colour-cache.png"
write_fixed_png(image_path, (1.0, 0.0, 0.0))
sv._image_avg.clear()
file_image = bpy.data.images.load(str(image_path), check_existing=False)
file_image.name = "same-name-file-cache"
image_cache = sv.ImageColourCache()
red_cached, red_fresh = compare_image_cache(image_cache, file_image,
                                             "clean FILE image initial read")
check(file_image.source == "FILE" and not file_image.is_dirty,
      "image fixture is a clean FILE datablock")

# Reusing a clean image in a later capture must hit the persistent clean cache.
image_cache.begin_capture()
red_second_capture = image_cache.read(file_image)
check(red_second_capture is red_cached,
      "clean FILE average is reused across captures")
check(np.allclose(red_second_capture, red_fresh, atol=1e-6, rtol=0.0),
      "reused clean FILE average still matches a fresh read")

# Replacing content while preserving path, encoded size and nanosecond mtime
# catches stale averages that a metadata-only clean FILE key cannot detect.
old_stat = image_path.stat()
write_fixed_png(image_path, (0.0, 0.0, 1.0))
new_stat = image_path.stat()
check(new_stat.st_size == old_stat.st_size,
      "same-size PNG replacement preserves the encoded file size")
os.utime(image_path, ns=(old_stat.st_atime_ns, old_stat.st_mtime_ns))
restored_stat = image_path.stat()
check(restored_stat.st_mtime_ns == old_stat.st_mtime_ns,
      "same-size PNG replacement restores the original mtime_ns")
file_image.reload()
blue_cached, blue_fresh = compare_image_cache(image_cache, file_image,
                                               "same-metadata FILE update")
check(not np.allclose(red_cached, blue_cached, atol=1e-3, rtol=0.0),
      "same-name same-size file replacement invalidates the cached colour")

# Pixel edits are checked within a new capture and compared against an
# uncached read. This also catches hosts where image.is_dirty is not set.
file_image.pixels.foreach_set(image_rgba((0.0, 1.0, 0.0)))
file_image.update()
green_cached, green_fresh = compare_image_cache(image_cache, file_image,
                                                 "in-memory same-size pixel edit")
check(not np.allclose(blue_cached, green_cached, atol=1e-3, rtol=0.0),
      "same-name same-size pixel edit changes the averaged colour")

# Packing contributes packed bytes to the clean key; repacking changed pixels
# must agree with the fresh read and must not retain the previous average.
file_image.pack()
green_packed, green_packed_fresh = compare_image_cache(
    image_cache, file_image, "packed FILE image")
check(file_image.packed_file is not None,
      "FILE image is packed for packed-content cache coverage")
check(not file_image.is_dirty,
      "packed FILE image is clean and eligible for persistent caching")
check(np.allclose(green_packed, green_packed_fresh, atol=1e-6, rtol=0.0),
      "packed image average matches a fresh read")
image_cache.begin_capture()
green_packed_second_capture = image_cache.read(file_image)
check(green_packed_second_capture is green_packed,
      "clean packed average is reused across captures")
file_image.unpack(method="REMOVE")
file_image.pixels.foreach_set(image_rgba((1.0, 1.0, 0.0)))
file_image.update()
file_image.pack()
yellow_packed, yellow_fresh = compare_image_cache(
    image_cache, file_image, "repacked changed FILE image")
check(not file_image.is_dirty,
      "repacked changed FILE image is clean for packed-key validation")
check(not np.allclose(green_packed, yellow_packed, atol=1e-3, rtol=0.0),
      "repacking changed pixels invalidates the previous packed average")
check(np.allclose(yellow_packed, yellow_fresh, atol=1e-6, rtol=0.0),
      "repacked changed image average matches a fresh read")
bpy.data.images.remove(file_image)

cache = sv.GeometryCache()
base_view = sv.BlenderView(bpy.context, depsgraph, camera, cache=cache)
first_misses = cache.misses
repeat_view = sv.BlenderView(bpy.context, depsgraph, camera, cache=cache)
model_core_key = next(iter(cache._core_entries))
model_core_signature = cache._core_entries[model_core_key].signature
check(cache.hits > 0 and cache.misses == first_misses,
      "an unchanged evaluated mesh reuses the geometry cache")
check(repeat_view.geometry_key == base_view.geometry_key,
      "unchanged captured geometry keeps the same content key")

# An object/depsgraph notice does not by itself prove that its geometry
# changed. Keep its world-space result only as a candidate until local bytes
# have been recaptured and compared exactly.
hits_before_candidate = cache.hits
misses_before_candidate = cache.misses
revalidations_before_candidate = cache.core_revalidations
signature_computations_before_candidate = cache.core_signature_computations
cache.invalidate_updates((SimpleNamespace(
    id=model, is_updated_transform=False,
    is_updated_geometry=True, is_updated_shading=True),))
candidate_view = sv.BlenderView(bpy.context, depsgraph, camera, cache=cache)
check(cache.hits > hits_before_candidate
      and cache.misses == misses_before_candidate
      and cache.core_revalidations == revalidations_before_candidate + 1,
      "geometry notification revalidates exact local content before reusing world arrays")
check(compare_views("unchanged update candidate", candidate_view, base_view),
      "unchanged geometry candidate returns byte-identical world arrays")
check(cache.core_signature_computations == signature_computations_before_candidate,
      "unchanged geometry candidate avoids recomputing its content hash")
check(cache._core_entries[model_core_key].signature == model_core_signature,
      "exactly unchanged core retains its cache identity")

# A material-only image colour edit changes the paint key, while the exact
# captured geometry buffers and their key remain unchanged.
image.pixels.foreach_set(np.tile(np.array((0.0, 0.0, 1.0, 1.0), dtype=np.float32), 4))
image.update()
bpy.context.view_layer.update()
depsgraph = bpy.context.evaluated_depsgraph_get()
camera = sv.camera_from_object(camera_obj.evaluated_get(depsgraph), depsgraph, scene)
material_color_view = sv.BlenderView(bpy.context, depsgraph, camera, cache=cache)
check(material_color_view.geometry_key == base_view.geometry_key,
      "material-color-only change keeps the exact geometry content key")
check(material_color_view.material_key != base_view.material_key,
      "material-color-only change updates the material key")

# A changed cutout set has a distinct world-cache key and must be regenerated.
cutout_cache = sv.GeometryCache()
evaluated_model = model.evaluated_get(depsgraph)
mesh_parts_before_cutout = cutout_cache.geometry(
    evaluated_model, evaluated_model.data, evaluated_model.matrix_world,
    cutouts=(), reusable_core=True)
mesh_parts_with_cutout = cutout_cache.geometry(
    evaluated_model, evaluated_model.data, evaluated_model.matrix_world,
    cutouts={0}, reusable_core=True)
fresh_cutout_parts = sv.mesh_parts(evaluated_model.data,
                                  evaluated_model.matrix_world, {0})
check(cutout_cache.misses == 2 and cutout_cache.core_hits == 1,
      "cutout signature change rejects the old world-space cache entry")
check(all(np.array_equal(actual, expected)
          for actual, expected in zip(mesh_parts_with_cutout, fresh_cutout_parts))
      and len(mesh_parts_with_cutout[0]) < len(mesh_parts_before_cutout[0]),
      "changed cutout output is regenerated exactly")
cutout_cache.clear()

# Twenty-four linked objects share one mesh datablock and evaluated mesh core.
# Their world-space outputs must match an independent, cold cache exactly.
linked_objects = []
for index in range(23):
    linked = model.copy()
    linked.data = model.data
    linked.name = f"linked geometry cache instance {index:02d}"
    scene.collection.objects.link(linked)
    linked.location = (3.5 + (index % 6) * 2.5, (index // 6) * 2.5, 0.0)
    linked_objects.append(linked)
bpy.context.view_layer.update()
depsgraph = bpy.context.evaluated_depsgraph_get()
camera = sv.camera_from_object(camera_obj.evaluated_get(depsgraph), depsgraph, scene)
linked_cache = sv.GeometryCache()
linked_view = sv.BlenderView(bpy.context, depsgraph, camera, cache=linked_cache)
linked_rebuilt = sv.BlenderView(bpy.context, depsgraph, camera,
                                cache=sv.GeometryCache())
linked_instances = sum(
    1 for inst in depsgraph.object_instances
    if inst.object.type == "MESH"
    and int(inst.object.original.data.as_pointer()) == int(model.data.as_pointer()))
check(linked_instances == 24,
      "linked fixture contains 24 objects sharing the mesh datablock")
check(compare_views("linked instances", linked_view, linked_rebuilt),
      "linked-instance incremental capture equals a fresh geometry rebuild")
check(linked_view.gpu_local_complete
      and len(linked_view.gpu_local_instances) == linked_instances
      and sum(len(instance.asset.triangles)
              for instance in linked_view.gpu_local_instances) == len(linked_view),
      "local instance table covers every linked world-space triangle")
local_asset_keys = {instance.asset.key for instance in linked_view.gpu_local_instances}
check(len(local_asset_keys) == 1,
      "24 linked placements share one immutable local GPU asset")
check(linked_view.snapshot.local_geometry_complete
      and len(linked_view.snapshot.local_assets) == 1
      and len(linked_view.snapshot.instances) == linked_instances
      and np.shares_memory(linked_view.snapshot.triangles, linked_view._tris),
      "SceneSnapshot preserves world arrays and deduplicated local instance metadata")
local_order_matches = True
for instance in linked_view.gpu_local_instances:
    start = instance.triangle_offset
    stop = start + len(instance.asset.triangles)
    transformed_vertices = (instance.asset.vertices @ instance.matrix[:3, :3].T
                            + instance.matrix[:3, 3])
    expected_world = transformed_vertices[instance.asset.triangles]
    local_order_matches &= np.array_equal(linked_view._tris[start:stop], expected_world)
check(local_order_matches,
      "local indexed triangles preserve flattened world-space face-ID ordering")
check(linked_cache.core_misses == 1
      and linked_cache.core_hits == linked_instances - 1,
      "linked instances capture one owned local core and reuse it per instance")
check(linked_cache.core_signature_computations == 1,
      "24 linked instances compute the expensive local-core signature once")
uncached_foreach_get_calls = linked_cache.core_foreach_get_calls * linked_instances
check(linked_cache.core_foreach_get_calls < uncached_foreach_get_calls,
      "shared core reduces vertex/topology foreach_get capture calls")

# Moving one placement changes only its matrix and world-space output. The
# shared local asset remains resident and does not re-read evaluated mesh RNA.
linked_objects[1].location.x += 0.31
bpy.context.view_layer.update()
depsgraph = bpy.context.evaluated_depsgraph_get()
camera = sv.camera_from_object(camera_obj.evaluated_get(depsgraph), depsgraph, scene)
transform_reads_before = linked_cache.core_foreach_get_calls
transformed_linked_view = sv.BlenderView(bpy.context, depsgraph, camera,
                                         cache=linked_cache)
transformed_rebuilt_view = sv.BlenderView(bpy.context, depsgraph, camera,
                                          cache=sv.GeometryCache())
check(compare_views("linked instance transform", transformed_linked_view,
                    transformed_rebuilt_view),
      "one linked transform matches a cold world-space rebuild")
check(transformed_linked_view.gpu_local_complete
      and {instance.asset.key for instance in transformed_linked_view.gpu_local_instances}
      == local_asset_keys,
      "a linked transform keeps the same local asset identity")
check(linked_cache.core_foreach_get_calls == transform_reads_before,
      "a linked transform does not recapture the shared local mesh")

# Budget the shared core plus one world-space instance, forcing the unified
# LRU to evict one instance payload while retaining the reusable core.
core_bytes = linked_cache._core_bytes
world_sizes = [entry.size for entry in linked_cache._world_entries.values()]
small_cache = sv.GeometryCache(max_bytes=core_bytes + max(world_sizes))
small_view = sv.BlenderView(bpy.context, depsgraph, camera, cache=small_cache)
small_rebuilt = sv.BlenderView(bpy.context, depsgraph, camera,
                               cache=sv.GeometryCache())
check(small_cache._world_bytes + small_cache._core_bytes <= small_cache.max_bytes,
      "shared core and world arrays remain within one aggregate cache budget")
check(len(small_cache._core_entries) == 1 and len(small_cache._world_entries) == 1,
      "small aggregate budget evicts one world instance and retains its shared core")
check(small_cache.core_misses == 1
      and small_cache.core_hits == linked_instances - 1,
      "aggregate eviction preserves local-core sharing for linked instances")
check(small_cache.core_signature_computations == 1,
      "aggregate world-entry eviction does not recompute the shared core signature")
check(compare_views("linked instances under aggregate eviction", small_view,
                    small_rebuilt),
      "aggregate eviction leaves returned linked-instance arrays exact")
small_cache.clear()

# An Object geometry update for one linked instance must not fan out through
# the shared source Mesh ID. Its modifier creates a distinct evaluated core;
# the other linked objects should keep their cached world arrays.
modifier_target = linked_objects[0]
modifier = modifier_target.modifiers.new("single linked instance wave", "WAVE")
modifier.height = 0.025
modifier.width = 0.8
bpy.context.view_layer.update()
depsgraph = bpy.context.evaluated_depsgraph_get()
camera = sv.camera_from_object(camera_obj.evaluated_get(depsgraph), depsgraph, scene)
modifier_core_captures_before = linked_cache.core_signature_computations
modifier_core_misses_before = linked_cache.core_misses
modifier_revalidations_before = linked_cache.core_revalidations
modifier_world_hits_before = linked_cache.hits
modifier_world_misses_before = linked_cache.misses
modifier_incremental = sv.BlenderView(bpy.context, depsgraph, camera, cache=linked_cache)
modifier_rebuilt = sv.BlenderView(bpy.context, depsgraph, camera,
                                  cache=sv.GeometryCache())
check(compare_views("single linked modifier update", modifier_incremental,
                    modifier_rebuilt),
      "single-instance modifier update equals a full linked geometry rebuild")
check(linked_cache.core_signature_computations
      == modifier_core_captures_before + 1
      and linked_cache.core_misses == modifier_core_misses_before + 1
      and linked_cache.core_revalidations
      == modifier_revalidations_before + 1
      and linked_cache.misses == modifier_world_misses_before + 1,
      "modifier edit captures one changed core plus one unchanged shared-Mesh validation")
check(linked_cache.hits >= modifier_world_hits_before + linked_instances - 1,
      "unaffected linked instances reuse their existing world arrays")

# A direct shared Mesh update remains global, even when its contents compare
# byte-identically. Every linked world entry is nominated, then exact core
# validation proves reuse is safe.
mesh_update_world_entries = len(linked_cache._world_entries)
mesh_update_invalidations_before = linked_cache.invalidations
mesh_update_core_revalidations_before = linked_cache.core_revalidations
mesh_update_hits_before = linked_cache.hits
model.data.update()
bpy.context.view_layer.update()
depsgraph = bpy.context.evaluated_depsgraph_get()
camera = sv.camera_from_object(camera_obj.evaluated_get(depsgraph), depsgraph, scene)
mesh_update_incremental = sv.BlenderView(bpy.context, depsgraph, camera,
                                         cache=linked_cache)
mesh_update_rebuilt = sv.BlenderView(bpy.context, depsgraph, camera,
                                     cache=sv.GeometryCache())
check(compare_views("shared Mesh update", mesh_update_incremental,
                    mesh_update_rebuilt),
      "shared Mesh update remains exactly equal to a full geometry rebuild")
check(linked_cache.invalidations - mesh_update_invalidations_before
      >= mesh_update_world_entries,
      "shared Mesh update nominates all linked world entries for validation")
check(linked_cache.core_revalidations - mesh_update_core_revalidations_before >= 1,
      "shared Mesh update exactly validates its affected shared core")
check(linked_cache.hits - mesh_update_hits_before >= linked_instances - 1,
      "unchanged shared Mesh update reuses unaffected linked world arrays after exact validation")

linked_cache.clear()
for linked in linked_objects:
    bpy.data.objects.remove(linked, do_unlink=True)
bpy.context.view_layer.update()
depsgraph = bpy.context.evaluated_depsgraph_get()
camera = sv.camera_from_object(camera_obj.evaluated_get(depsgraph), depsgraph, scene)

misses_before_transform = cache.misses
model.location.x += 0.37
bpy.context.view_layer.update()
depsgraph = bpy.context.evaluated_depsgraph_get()
camera = sv.camera_from_object(camera_obj, depsgraph, scene)
incremental = sv.BlenderView(bpy.context, depsgraph, camera, cache=cache)
rebuilt = sv.BlenderView(bpy.context, depsgraph, camera, cache=sv.GeometryCache())
check(compare_views("transform", incremental, rebuilt),
      "transform incremental result equals a full geometry-cache rebuild")
check(cache.misses > misses_before_transform,
      "object transform rejects the prior world-space cache entry")
check(incremental.geometry_key != material_color_view.geometry_key,
      "object transform changes the captured geometry content key")

geometry_key_before_vertex_edit = incremental.geometry_key
core_signature_before_vertex_edit = cache._core_entries[model_core_key].signature
model.data.vertices[0].co.x += 0.19
model.data.update()
bpy.context.view_layer.update()
depsgraph = bpy.context.evaluated_depsgraph_get()
updates = [(getattr(getattr(update, "id", None), "bl_rna", None).identifier
            if getattr(getattr(update, "id", None), "bl_rna", None) else "unknown",
            getattr(getattr(update, "id", None), "name", ""),
            bool(getattr(update, "is_updated_geometry", False)),
            bool(getattr(update, "is_updated_transform", False))) for update in depsgraph.updates]
print("mesh edit depsgraph updates:", updates)
invalidations_before = cache.invalidations
misses_before = cache.misses
camera = sv.camera_from_object(camera_obj, depsgraph, scene)
incremental = sv.BlenderView(bpy.context, depsgraph, camera, cache=cache)
rebuilt = sv.BlenderView(bpy.context, depsgraph, camera, cache=sv.GeometryCache())
print("mesh edit cache stats:", {"invalidations_before": invalidations_before,
                                "invalidations_after": cache.invalidations,
                                "misses_before": misses_before, "misses_after": cache.misses,
                                "hits": cache.hits})
check(compare_views("mesh edit", incremental, rebuilt),
      "edited mesh incremental result equals a full geometry-cache rebuild")
check(cache.misses > misses_before,
      "vertex edit rejects the stale world-space cache candidate")
check(incremental.geometry_key != geometry_key_before_vertex_edit,
      "vertex edit changes the captured geometry content key")
check(cache._core_entries[model_core_key].signature != core_signature_before_vertex_edit,
      "exactly changed core receives a new cache identity")
check(cache.invalidations > 0,
      "depsgraph geometry changes invalidate stale cached mesh arrays")

# A separate two-face mesh probes mesh shading data which is stored in the
# cached mesh_parts arrays, not only vertex-coordinate geometry.
face_mesh = bpy.data.meshes.new("cache shading edit fixture")
face_mesh.from_pydata(((-1, 0, 0), (1, 0, 0), (-1, 2, 0), (1, 2, 0)), (),
                      ((0, 1, 2), (1, 3, 2)))
face_mesh.update()
dark_material = bpy.data.materials.new("cache face dark")
dark_material.use_nodes = True
dark_material.node_tree.nodes.get("Principled BSDF").inputs["Base Color"].default_value = (
    0.02, 0.02, 0.02, 1.0)
light_material = bpy.data.materials.new("cache face light")
light_material.use_nodes = True
light_material.node_tree.nodes.get("Principled BSDF").inputs["Base Color"].default_value = (
    0.95, 0.95, 0.95, 1.0)
face_mesh.materials.append(dark_material)
face_mesh.materials.append(light_material)
face_mesh.polygons[0].material_index = 0
face_mesh.polygons[1].material_index = 0
face_obj = bpy.data.objects.new("cache shading edit object", face_mesh)
scene.collection.objects.link(face_obj)
face_obj.location.x = 100.0

face_cache = sv.GeometryCache()


def capture_face_fixture(active_cache):
    current_depsgraph = bpy.context.evaluated_depsgraph_get()
    current_camera = sv.camera_from_object(
        camera_obj.evaluated_get(current_depsgraph), current_depsgraph, scene)
    return sv.BlenderView(bpy.context, current_depsgraph, current_camera,
                          cache=active_cache)


material_warm = capture_face_fixture(face_cache)
face_triangles = material_warm._tris.mean(axis=1)
face_mask = face_triangles[:, 0] > 99.0
check(int(face_mask.sum()) == 2,
      "shading fixture contributes exactly two evaluated triangles")
old_marker = material_warm.croquis_colours[1][face_mask].copy()
old_tone = material_warm.croquis_colours[2][face_mask].copy()
face_mesh.polygons[1].material_index = 1
face_mesh.update()
bpy.context.view_layer.update()
material_incremental = capture_face_fixture(face_cache)
material_rebuilt = capture_face_fixture(sv.GeometryCache())
check(compare_views("material-index-only", material_incremental, material_rebuilt),
      "material-index-only incremental capture equals a fresh geometry rebuild")
new_marker = material_incremental.croquis_colours[1][face_mask]
new_tone = material_incremental.croquis_colours[2][face_mask]
check(not (np.array_equal(old_marker, new_marker)
          and np.array_equal(old_tone, new_tone)),
      "changing one polygon material index changes its captured face colour")

hard_before = len(material_incremental._geom[1])
misses_before_sharp_edit = face_cache.misses
shared_edge_index = next(
    i for i, edge in enumerate(face_mesh.edges)
    if set(edge.vertices) == {1, 2})
sharp = face_mesh.attributes.get("sharp_edge")
if sharp is None:
    sharp = face_mesh.attributes.new(name="sharp_edge", type="BOOLEAN", domain="EDGE")
sharp.data[shared_edge_index].value = True
face_mesh.update()
bpy.context.view_layer.update()
sharp_incremental = capture_face_fixture(face_cache)
sharp_rebuilt = capture_face_fixture(sv.GeometryCache())
check(compare_views("sharp-edge-only", sharp_incremental, sharp_rebuilt),
      "sharp-edge-only incremental capture equals a fresh geometry rebuild")
check(face_cache.misses > misses_before_sharp_edit,
      "sharp-edge edit rejects the stale world-space cache candidate")
check(sharp_incremental.geometry_key != material_incremental.geometry_key,
      "sharp-edge edit changes the captured geometry content key")
check(len(sharp_incremental._geom[1]) > hard_before,
      "marking the coplanar shared edge sharp increases hard-edge count")
face_cache.clear()

# GeometryPreparation LRU is also exercised in this isolated Blender check so
# its NumPy behavior is validated with Blender 5.3's bundled dependencies.
from croquis_blender.core import marker as marker_core  # noqa: E402
from croquis_blender.rendering.preparation import GeometryPreparation  # noqa: E402

rng = np.random.default_rng(4207)
base_triangles = rng.normal(size=(40, 3, 3))
triangles_a = np.concatenate((base_triangles, base_triangles[:6],
                              base_triangles[6:12, ::-1]))
triangles_b = triangles_a.copy()
triangles_b[:, :, 0] += .375
triangles_c = triangles_a.copy()
triangles_c[:, :, 1] -= .625

fresh_a = GeometryPreparation().prepare(triangles_a, "fresh-a")
fresh_b = GeometryPreparation().prepare(triangles_b, "fresh-b")
fresh_c = GeometryPreparation().prepare(triangles_c, "fresh-c")

def prep_payload_bytes(preparation):
    return GeometryPreparation._entry_bytes((
        preparation.normals, preparation.centres, preparation.distances,
        preparation.positive, preparation.negative, preparation.bounds,
        preparation._key_count, preparation.ground_z))

def check_same_preparation(actual, expected, label):
    names = ("normals", "centres", "distances", "positive", "negative")
    same = all(np.array_equal(getattr(actual, name), getattr(expected, name))
               for name in names)
    same = same and all(np.array_equal(a, b)
                        for a, b in zip(actual.bounds, expected.bounds))
    same = same and actual.ground_z == expected.ground_z
    same = same and actual._key_count == expected._key_count
    check(same, label)

overlap_face = np.asarray([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]])
overlap_triangles = np.stack((overlap_face, overlap_face[::-1]))
separated_triangles = overlap_triangles.copy()
separated_triangles[1, :, 2] += 1.0
overlap_fresh = GeometryPreparation().prepare(overlap_triangles, "fresh-overlap")
prep_cache = GeometryPreparation(max_bytes=prep_payload_bytes(fresh_a)
                                             + prep_payload_bytes(fresh_b),
                                 max_entries=2)
prep_cache.prepare(overlap_triangles, "overlap")
prep_colours = np.array([0, 1])
prep_tones = np.array([.8, .8])
check(prep_cache.needs_material_resolution(prep_colours, prep_tones, "same-layout"),
      "overlapping material layout requests exact resolution")
prep_cache.prepare(separated_triangles, "separated")
check(not prep_cache.needs_material_resolution(prep_colours, prep_tones, "same-layout"),
      "material-resolution state resets when geometry changes")
prep_cache.prepare(overlap_triangles, "overlap")
check_same_preparation(prep_cache, overlap_fresh,
                       "A-B-A preparation cache equals fresh cached fields")
check(prep_cache.needs_material_resolution(prep_colours, prep_tones, "same-layout"),
      "A-B-A geometry restores correct material ambiguity result")

prep_cache.clear()
prep_cache = GeometryPreparation(max_bytes=prep_payload_bytes(fresh_a)
                                             + prep_payload_bytes(fresh_b),
                                 max_entries=2)
prep_cache.prepare(triangles_a, "a")
prep_cache.prepare(triangles_b, "b")
prep_cache.prepare(triangles_a, "a")
prep_cache.prepare(triangles_c, "c")
check(list(prep_cache._items) == ["a", "c"]
      and prep_cache._bytes <= prep_cache.max_bytes,
      "preparation LRU evicts the oldest entry within its byte budget")
prep_cache.prepare(triangles_b, "b")
check(prep_cache.misses == 4 and prep_cache._bytes <= prep_cache.max_bytes,
      "preparation cache miss and byte accounting remain bounded after eviction")
check_same_preparation(prep_cache, fresh_b,
                       "evicted preparation rebuild equals fresh fields")

prep_camera_matrix = np.eye(4)
prep_camera_matrix[:3, 3] = (-4., 2., -3.)
prep_camera = sv.Camera(np.eye(4), prep_camera_matrix, True, 1.)
prep_index = np.asarray([[0, 1, -1], [1, 0, 1]], dtype=np.int64)
prep_light = np.asarray((.5, -.2, .8))
actual_values = prep_cache.face_values(prep_index, triangles_b,
                                       prep_camera, prep_light)
expected_values = marker_core.face_values(prep_index, triangles_b,
                                          prep_camera, prep_light)
check(all(np.array_equal(a, b) for a, b in zip(actual_values, expected_values)),
      "cached face values equal the existing core implementation")
check(all(not array.flags.writeable for array in
          (prep_cache.normals, prep_cache.centres, prep_cache.distances,
           prep_cache.positive, prep_cache.negative, *prep_cache.bounds)),
      "cached preparation arrays are immutable")

# Exercise the persistent reset hooks in isolation from Blender's broader
# undo stack and file state. Old snapshots own immutable data and remain safe;
# the next capture must rebuild a new local asset from the changed mesh.
lifecycle_cache = sv.GeometryCache()
lifecycle_events = (
    ("undo_post", bpy.app.handlers.undo_post, (None,)),
    ("redo_post", bpy.app.handlers.redo_post, (None,)),
    ("load_pre", bpy.app.handlers.load_pre, ()),
)
lifecycle_delta = 0.11
for event_name, handler_list, args in lifecycle_events:
    current_graph = bpy.context.evaluated_depsgraph_get()
    current_camera = sv.camera_from_object(camera_obj.evaluated_get(current_graph),
                                           current_graph, scene)
    old_view = sv.BlenderView(bpy.context, current_graph, current_camera,
                              cache=lifecycle_cache)
    old_snapshot = old_view.snapshot
    old_asset = old_snapshot.local_assets[0]
    old_asset_keys = {asset.key for asset in old_snapshot.local_assets}
    old_vertices = old_asset.vertices.copy()
    old_revision = old_snapshot.revision
    check(bool(lifecycle_cache._core_entries)
          and old_snapshot.local_geometry_complete
          and len(old_snapshot.instances) == sum(
              obj.type == "MESH" for obj in scene.objects),
          f"{event_name}: fixture has a cached local snapshot")
    callback = next((fn for collection, fn in sv._cache_hooks
                     if collection is handler_list), None)
    check(callback is not None and callback in handler_list,
          f"{event_name}: persistent geometry reset handler is registered")
    if callback is None:
        continue
    callback(*args)
    check(not lifecycle_cache._core_entries and not lifecycle_cache._world_entries,
          f"{event_name}: local and world geometry caches are cleared")

    model.data.vertices[0].co.x += lifecycle_delta
    lifecycle_delta += 0.07
    model.data.update()
    bpy.context.view_layer.update()
    current_graph = bpy.context.evaluated_depsgraph_get()
    current_camera = sv.camera_from_object(camera_obj.evaluated_get(current_graph),
                                           current_graph, scene)
    rebuilt_snapshot_view = sv.BlenderView(bpy.context, current_graph, current_camera,
                                           cache=lifecycle_cache)
    fresh_snapshot_view = sv.BlenderView(bpy.context, current_graph, current_camera,
                                         cache=sv.GeometryCache())
    check(rebuilt_snapshot_view.snapshot.local_geometry_complete
          and rebuilt_snapshot_view.snapshot.revision != old_revision
          and {asset.key for asset in rebuilt_snapshot_view.snapshot.local_assets}
          != old_asset_keys,
          f"{event_name}: next snapshot reflects the changed local mesh")
    check(compare_views(f"{event_name} snapshot rebuild", rebuilt_snapshot_view,
                        fresh_snapshot_view),
          f"{event_name}: rebuilt snapshot matches an uncached capture")
    check(np.array_equal(old_asset.vertices, old_vertices)
          and not old_asset.vertices.flags.writeable,
          f"{event_name}: retained snapshot asset stays immutable after cache reset")
    lifecycle_cache.clear()

# A collection instance exposes evaluated mesh entries with per-entry world
# matrices. Keep their local cores resident while preserving the same flattened
# arrays as a cold world-space capture, including negative/nonuniform scale.
instance_collection = bpy.data.collections.new("R6 local instance source")
collection_source = bpy.data.objects.new("R6 shared source mesh", model.data)
instance_collection.objects.link(collection_source)
collection_source.location = (0.19, -0.28, 0.11)
collection_instancer = bpy.data.objects.new("R6 collection placement", None)
scene.collection.objects.link(collection_instancer)
collection_instancer.instance_type = "COLLECTION"
collection_instancer.instance_collection = instance_collection
collection_instancer.location = (-3.2, 1.7, 0.6)
collection_instancer.rotation_euler = (0.13, -0.21, 0.17)
collection_instancer.scale = (-1.15, 0.72, 1.31)
bpy.context.view_layer.update()
depsgraph = bpy.context.evaluated_depsgraph_get()
camera = sv.camera_from_object(camera_obj.evaluated_get(depsgraph), depsgraph, scene)
source_data_id = int(model.data.as_pointer())
collection_matrices = [
    np.asarray(item.matrix_world, dtype=np.float64).copy()
    for item in depsgraph.object_instances
    if item.is_instance and item.object.type == "MESH"
    and int(item.object.original.data.as_pointer()) == source_data_id
]
collection_target_matrix = collection_matrices[0] if len(collection_matrices) == 1 else None
collection_cache = sv.GeometryCache()
collection_view = sv.BlenderView(bpy.context, depsgraph, camera, cache=collection_cache)
collection_rebuilt = sv.BlenderView(bpy.context, depsgraph, camera,
                                    cache=sv.GeometryCache())
check(len(collection_matrices) == 1,
      "collection fixture contributes one evaluated mesh instance")
check(compare_views("collection local instance", collection_view, collection_rebuilt),
      "collection instance local capture equals a cold world-space rebuild")
check(collection_view.gpu_local_complete
      and len(collection_view.gpu_local_instances) == sum(
          item.object.type == "MESH" for item in depsgraph.object_instances),
      "collection mesh instance remains eligible for local GPU geometry")
instance_record = None
if collection_target_matrix is not None:
    instance_record = next((item for item in collection_view.gpu_local_instances
                            if np.array_equal(item.matrix, collection_target_matrix)), None)
instance_order_matches = instance_record is not None
if instance_record is not None:
    first = instance_record.triangle_offset
    last = first + len(instance_record.asset.triangles)
    local_world_vertices = (instance_record.asset.vertices
                            @ instance_record.matrix[:3, :3].T
                            + instance_record.matrix[:3, 3])
    instance_order_matches = np.array_equal(
        collection_view._tris[first:last],
        local_world_vertices[instance_record.asset.triangles])
check(instance_order_matches,
      "collection instance keeps face IDs aligned under negative/nonuniform scale")
instance_asset_key = None if instance_record is None else instance_record.asset.key
instance_core_reads = collection_cache.core_foreach_get_calls
collection_instancer.location.x += 0.37
bpy.context.view_layer.update()
depsgraph = bpy.context.evaluated_depsgraph_get()
camera = sv.camera_from_object(camera_obj.evaluated_get(depsgraph), depsgraph, scene)
transformed_collection = sv.BlenderView(bpy.context, depsgraph, camera,
                                        cache=collection_cache)
transformed_collection_rebuilt = sv.BlenderView(
    bpy.context, depsgraph, camera, cache=sv.GeometryCache())
check(compare_views("collection instance transform", transformed_collection,
                    transformed_collection_rebuilt),
      "collection placement transform equals a cold world-space rebuild")
check(transformed_collection.gpu_local_complete
      and any(item.asset.key == instance_asset_key
              for item in transformed_collection.gpu_local_instances)
      and collection_cache.core_foreach_get_calls == instance_core_reads,
      "collection placement edit reuses its immutable local mesh core")

# One unsupported curve is materialized as its own world-space fallback asset;
# it must not replace the local assets used by eligible mesh peers.
local_keys_before_mixed = {
    item.asset.key for item in transformed_collection.gpu_local_instances
}
fallback_curve = bpy.data.curves.new("R6 mixed fallback curve", "CURVE")
fallback_curve.dimensions = "3D"
fallback_spline = fallback_curve.splines.new("POLY")
fallback_spline.points.add(1)
fallback_spline.points[0].co = (-0.7, 0.0, 0.0, 1.0)
fallback_spline.points[1].co = (0.7, 0.0, 0.2, 1.0)
fallback_curve.bevel_depth = 0.075
fallback_curve.bevel_resolution = 1
fallback_object = bpy.data.objects.new("R6 ineligible mixed curve", fallback_curve)
scene.collection.objects.link(fallback_object)
fallback_object.location = (4.2, -0.8, 1.4)
bpy.context.view_layer.update()
depsgraph = bpy.context.evaluated_depsgraph_get()
camera = sv.camera_from_object(camera_obj.evaluated_get(depsgraph), depsgraph, scene)
mixed_cache = sv.GeometryCache()
mixed_view = sv.BlenderView(bpy.context, depsgraph, camera, cache=mixed_cache)
mixed_rebuilt = sv.BlenderView(bpy.context, depsgraph, camera, cache=sv.GeometryCache())
check(compare_views("mixed eligible meshes and curve", mixed_view, mixed_rebuilt),
      "mixed local/fallback capture equals a cold world-space rebuild")
mixed_asset_keys = {item.asset.key for item in mixed_view.gpu_local_instances}
mixed_fallbacks = [item for item in mixed_view.gpu_local_instances
                   if np.array_equal(item.matrix, np.eye(4, dtype=np.float64))
                   and item.asset.key not in local_keys_before_mixed]
fallback_order_matches = bool(mixed_fallbacks)
for fallback in mixed_fallbacks:
    first = fallback.triangle_offset
    last = first + len(fallback.asset.triangles)
    fallback_world_triangles = fallback.asset.vertices[fallback.asset.triangles]
    fallback_order_matches &= np.array_equal(mixed_view._tris[first:last],
                                             fallback_world_triangles)
check(mixed_view.gpu_local_complete
      and local_keys_before_mixed.issubset(mixed_asset_keys)
      and bool(mixed_view.snapshot.local_assets),
      "one ineligible curve preserves the eligible scene's local mesh assets")
check(fallback_order_matches,
      "ineligible curve uses a per-object world fallback with aligned triangle IDs")
check(mixed_view.snapshot.local_geometry_complete
      and len(mixed_view.snapshot.instances) == len(mixed_view.gpu_local_instances),
      "mixed snapshot marks every local and fallback asset as represented")
mixed_cache.clear()

# Geometry Nodes instances have one evaluated placement each. Keep their source
# mesh local and prove its instance matrices map back to the flattened face-ID
# ordering, alongside the collection and curve paths already in the scene.
gn_source_collection = bpy.data.collections.new("R6 Geometry Nodes source")
gn_prototype = bpy.data.objects.new("R6 Geometry Nodes prototype", model.data)
gn_source_collection.objects.link(gn_prototype)
gn_points_mesh = bpy.data.meshes.new("R6 Geometry Nodes point host")
gn_instancer = bpy.data.objects.new("R6 Geometry Nodes placements", gn_points_mesh)
scene.collection.objects.link(gn_instancer)
gn_instancer.location = (-2.3, -3.4, 1.1)
gn_instancer.rotation_euler = (0.1, 0.22, -0.08)
gn_group = bpy.data.node_groups.new("R6 local source instances", "GeometryNodeTree")
gn_group.interface.new_socket(name="Geometry", in_out="OUTPUT",
                              socket_type="NodeSocketGeometry")
gn_line = gn_group.nodes.new("GeometryNodeMeshLine")
gn_line.inputs["Count"].default_value = 3
gn_line.inputs["Offset"].default_value = (2.4, 0.0, 0.0)
gn_info = gn_group.nodes.new("GeometryNodeObjectInfo")
gn_info.inputs["Object"].default_value = gn_prototype
if "As Instance" in gn_info.inputs:
    gn_info.inputs["As Instance"].default_value = True
gn_instances = gn_group.nodes.new("GeometryNodeInstanceOnPoints")
gn_output = gn_group.nodes.new("NodeGroupOutput")
gn_group.links.new(gn_line.outputs["Mesh"], gn_instances.inputs["Points"])
gn_group.links.new(gn_info.outputs["Geometry"], gn_instances.inputs["Instance"])
gn_group.links.new(gn_instances.outputs["Instances"], gn_output.inputs["Geometry"])
gn_modifier = gn_instancer.modifiers.new("R6 Geometry Nodes instance modifier", "NODES")
gn_modifier.node_group = gn_group
bpy.context.view_layer.update()
depsgraph = bpy.context.evaluated_depsgraph_get()
camera = sv.camera_from_object(camera_obj.evaluated_get(depsgraph), depsgraph, scene)
gn_prototype_id = int(gn_prototype.as_pointer())
gn_matrices = [
    np.asarray(item.matrix_world, dtype=np.float64).copy()
    for item in depsgraph.object_instances
    if item.is_instance and item.object.type == "MESH"
    and int(item.object.original.as_pointer()) == gn_prototype_id
]
gn_cache = sv.GeometryCache()
gn_view = sv.BlenderView(bpy.context, depsgraph, camera, cache=gn_cache)
gn_rebuilt = sv.BlenderView(bpy.context, depsgraph, camera, cache=sv.GeometryCache())
check(len(gn_matrices) == 3,
      "Geometry Nodes fixture exposes three evaluated prototype instances")
check(compare_views("Geometry Nodes local instances", gn_view, gn_rebuilt),
      "Geometry Nodes instance capture equals a cold world-space rebuild")
gn_records = [item for item in gn_view.gpu_local_instances
              if len(item.asset.triangles)
              and any(np.array_equal(item.matrix, matrix) for matrix in gn_matrices)]
gn_order_matches = len(gn_records) == len(gn_matrices)
for instance_record in gn_records:
    first = instance_record.triangle_offset
    last = first + len(instance_record.asset.triangles)
    local_world_vertices = (instance_record.asset.vertices
                            @ instance_record.matrix[:3, :3].T
                            + instance_record.matrix[:3, 3])
    expected_triangles = local_world_vertices[instance_record.asset.triangles]
    actual_triangles = gn_view._tris[first:last]
    gn_order_matches &= np.array_equal(actual_triangles, expected_triangles)
check(gn_view.gpu_local_complete
      and sum(len(item.asset.triangles) for item in gn_view.gpu_local_instances)
          == len(gn_view),
      "Geometry Nodes placements are represented without dropping other scene geometry")
check(gn_order_matches,
      "Geometry Nodes local instance matrices preserve flattened face-ID order")
gn_cache.clear()
collection_cache.clear()

print("FAILURES:", len(failures))
sys.exit(1 if failures else 0)
