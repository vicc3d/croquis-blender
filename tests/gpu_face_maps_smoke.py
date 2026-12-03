"""GPU depth-ID to resident marker maps and fill differential smoke."""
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
report = {"status": "failed", "suite": "gpu_face_maps",
          "scope": "native_depth_id_to_resident_face_maps_and_marker_fill"}
depth_pass = face_pass = paint_pass = None
fade_pass = fade_image = None
resident = fill = framebuffer = None
reuse_framebuffer = None
actual_maps = actual_fill = expected_fill = index = zbuf = None
resident_reuse = resident_stable = None
deferred_fill = deferred_actual = None
contrast_fill = contrast_actual = expected_contrast = None
shadow_face_pass = shadow_flags_texture = shadow_flags_initial = None
shadow_facebuffer = shadow_flag_framebuffer = shadow_face_maps = shadow_flag_pixels = None
moments_pass = moments_texture = moments_shader = None
carry_pass = carry_texture = carry_shader = carry_metrics = None

try:
    import gpu
    gpu.init()
    backend = str(gpu.platform.backend_type_get()).lower()
    report["gpu_storage_buffer_api"] = {
        "methods": sorted(name for name in dir(gpu.types.GPUStorageBuf)
                          if not name.startswith("_") and callable(getattr(gpu.types.GPUStorageBuf, name, None))),
        "update_doc": getattr(getattr(gpu.types.GPUStorageBuf, "update", None), "__doc__", None),
    }
    requested = os.getenv("CROQUIS_GPU_BACKEND")
    if requested and backend != requested:
        raise RuntimeError(f"GPU backend mismatch: requested {requested}, got {backend}")

    from croquis_blender.core import compose, drawing, marker, palette, visibility
    from croquis_blender import scene_view as scene_view_module
    from croquis_blender.core import presets
    from croquis_blender.rendering import RenderRequest
    from croquis_blender.rendering.gpu.depth import GpuDepthPass
    from croquis_blender.rendering.gpu.face_maps import GpuFaceMapPass
    from croquis_blender.rendering.gpu.face_moments import GpuFaceMomentsPass
    from croquis_blender.rendering.gpu.fade import GpuFadePass
    from croquis_blender.rendering.gpu.paint import GpuPaintPass
    from croquis_blender.rendering.gpu.renderer import GpuRenderer
    from croquis_blender.rendering.gpu.strokes import GpuStrokePass

    def assert_gpu_fill_matches_cpu(layers, renderer, cpu_view, style, label, fade=None):
        cpu_maps = drawing.shade_maps(cpu_view, style)
        expected = drawing.fill_layer(cpu_view, style, maps=cpu_maps, fade=fade)
        actual = renderer.paint_pass.readback(layers.gpu_fill_texture)[:, :, :3]
        error = np.abs(actual - expected)
        maximum = float(error.max(initial=0.0))
        pixel_errors = np.any(error > 2.0 / 255.0, axis=2)
        gpu_map_framebuffer = gpu.types.GPUFrameBuffer(
            color_slots=[renderer.face_map_pass._maps])
        with gpu_map_framebuffer.bind():
            gpu_maps = np.asarray(gpu_map_framebuffer.read_color(
                0, 0, cpu_view.bw, cpu_view.bh, 4, 0, "FLOAT"),
                dtype=np.float32).reshape(cpu_view.bh, cpu_view.bw, 4)[::-1].copy()
        gpu_map_framebuffer = None
        map_errors = {}
        tone_error = None
        for channel, name, cpu_name in ((0, "values", "values"),
                                        (1, "planes", "plane"),
                                        (2, "colours", "colour"),
                                        (3, "tones", "tone")):
            expected_map = cpu_maps[cpu_name]
            if expected_map is not None:
                actual_map = np.asarray(gpu_maps[:, :, channel])
                expected_map = np.asarray(expected_map)
                changed = (np.abs(actual_map - expected_map) > 1e-6
                           if name == "tones" else actual_map != expected_map)
                map_errors[name] = int(changed.sum())
                if name == "tones":
                    tone_error = float(np.abs(actual_map - expected_map).max(initial=0.0))
        index_changed = int(np.count_nonzero(renderer._view.index != cpu_view.index))
        shadow_framebuffer = gpu.types.GPUFrameBuffer(
            color_slots=[renderer.shadow_pass._flags_texture])
        with shadow_framebuffer.bind():
            gpu_flags = np.asarray(shadow_framebuffer.read_color(
                0, 0, cpu_view.bw, cpu_view.bh, 1, 0, "FLOAT"),
                dtype=np.float32).reshape(cpu_view.bh, cpu_view.bw)
        shadow_framebuffer = None
        cpu_shadow_mask = np.asarray(cpu_maps["values"]) == 3
        shadow_changed = int(np.count_nonzero(
            ((gpu_flags == 1.0) | (gpu_flags == 2.0)) != cpu_shadow_mask))
        light = marker.light_direction(cpu_view.camera, cpu_view.scene, style.light)
        table_values, _table_normals, table_planes = renderer.preparation.face_tables(
            renderer._view.tris, renderer._view.camera, light)
        gpu_indices = renderer._view.index
        visible = gpu_indices >= 0
        table_value_pixels = np.full(gpu_indices.shape, -1.0, dtype=np.float32)
        table_plane_pixels = np.full(gpu_indices.shape, -1.0, dtype=np.float32)
        if len(table_values):
            table_value_pixels[visible] = table_values[gpu_indices[visible]]
            table_plane_pixels[visible] = table_planes[gpu_indices[visible]]
        table_values_changed = int(np.count_nonzero(
            (table_value_pixels != gpu_maps[:, :, 0]) & ~cpu_shadow_mask))
        table_planes_changed = int(np.count_nonzero(
            (table_plane_pixels != gpu_maps[:, :, 1]) & ~cpu_shadow_mask))
        mismatch_coords = np.argwhere(
            (gpu_maps[:, :, 0] != np.asarray(cpu_maps["values"])) & ~cpu_shadow_mask)
        sample_mismatches = []
        for y, x in mismatch_coords[:5]:
            sample_mismatches.append((int(y), int(x),
                                      int(cpu_view.index[y, x]),
                                      int(gpu_indices[y, x]),
                                      float(cpu_maps["values"][y, x]),
                                      float(gpu_maps[y, x, 0]),
                                      float(table_value_pixels[y, x])))
        if maximum > 2.0 / 255.0:
            raise AssertionError(
                f"{label}: resident shadow fill max error {maximum:.8g} exceeds "
                f"{2.0 / 255.0:.8g}; pixels_over_tolerance={int(pixel_errors.sum())}; "
                f"resident_map_changed_pixels={map_errors}; "
                f"tone_max_error={tone_error}; depth_id_changed_pixels={index_changed}; "
                f"shadow_mask_changed_pixels={shadow_changed}; "
                f"table_value_changed_pixels={table_values_changed}; "
                f"table_plane_changed_pixels={table_planes_changed}; "
                f"samples={sample_mismatches}")
        return maximum

    class Vector:
        def __init__(self, values): self.values = values
        def x(self): return self.values[0]
        def y(self): return self.values[1]
        def z(self): return self.values[2]

    class Camera:
        perspective = False
        def forward(self): return Vector((0.0, 0.0, -1.0))

    tris = np.asarray([
        [[-0.92, -0.72, -0.20], [-0.08, -0.72, -0.20], [-0.50, 0.74, -0.20]],
        [[0.08, -0.72, 0.25], [0.92, -0.72, 0.25], [0.50, 0.74, 0.25]],
        [[-0.35, -0.25, -0.55], [0.40, -0.25, -0.55], [0.02, 0.50, -0.55]],
    ], dtype=np.float64)
    width, height = 96, 72
    light = np.asarray((0.3, 0.4, 0.8660254037844386), dtype=np.float64)
    light /= np.linalg.norm(light)
    style = marker.MarkerStyle(colour_mode="colour", offset=2, width=6, strength=0.9)
    depth_pass = GpuDepthPass()
    zbuf, index, depth_metrics = depth_pass.render(
        tris, np.eye(4), width, height, False, geometry_key=("face-map-smoke", width, height))
    if (depth_pass.texture is None or depth_pass.id_texture is None
            or depth_metrics.get("cpu_fallback")
            or depth_metrics.get("triangle_id_format") != "R32UI"):
        raise AssertionError("face-map smoke requires the native integer GPU ID attachment")

    expected_values, expected_planes, normals, plane_of = marker.face_values(
        index, tris, Camera(), light)
    fade_pass = GpuFadePass()
    fade_image = fade_pass.render(depth_pass.id_texture, tris, normals, height / 1000.0)
    if fade_image is None:
        raise AssertionError(f"resident fade failed: {fade_pass.last_metrics}")
    subject = compose.subject_mask(index, tris, normals=normals)
    if fade_pass.last_metrics["subject_box"] != compose.subject_box(subject):
        raise AssertionError("GPU subject reduction changed the reference bounding box")
    gpu_fade = np.frombuffer(fade_image.read(), dtype=np.float32).reshape(height, width)
    cpu_fade = compose.fade_map(subject, height / 1000.0).astype(np.float32)
    np.testing.assert_allclose(gpu_fade, cpu_fade, atol=1e-7, rtol=0)
    report["subject_and_fade"] = {
        **fade_pass.last_metrics, "fade_max_error": float(np.abs(gpu_fade - cpu_fade).max()),
    }
    base_angles = np.linspace(-0.5, 0.7, max(1, len(plane_of)))
    expected_long_angles = marker.long_axis_angles(expected_planes, base_angles)
    face_id_long_angles = marker.long_axis_angles_from_face_ids(
        index, plane_of, base_angles)
    if not np.array_equal(face_id_long_angles, expected_long_angles):
        raise AssertionError("face-ID long-axis reduction differs from plane-map reference")
    synthetic_index = np.full((80, 110), -1, dtype=np.int64)
    synthetic_index[4:39, 5:14] = 0
    synthetic_index[5:15, 30:72] = 1
    synthetic_index[50:57, 75:85] = 2
    synthetic_plane_of = np.asarray((0, 1, 2, 3), dtype=np.int64)
    synthetic_planes = np.full(synthetic_index.shape, -1, dtype=np.int64)
    synthetic_visible = synthetic_index >= 0
    synthetic_planes[synthetic_visible] = synthetic_plane_of[
        synthetic_index[synthetic_visible]]
    synthetic_angles = np.asarray((0.1, 0.2, 0.3, 0.4), dtype=np.float64)
    synthetic_reference = marker.long_axis_angles(synthetic_planes, synthetic_angles)
    synthetic_deferred = marker.long_axis_angles_from_face_ids(
        synthetic_index, synthetic_plane_of, synthetic_angles)
    if (not np.array_equal(synthetic_deferred, synthetic_reference)
            or np.any(np.isclose(synthetic_reference[:2], synthetic_angles[:2]))
            or synthetic_reference[3] != synthetic_angles[3]):
        raise AssertionError("long-axis parity fixture did not exercise elongated plane regions")
    moments_texture = gpu.types.GPUTexture(
        (synthetic_index.shape[1], synthetic_index.shape[0]),
        format="R32UI")
    moments_info = gpu.types.GPUShaderCreateInfo()
    moments_info.local_group_size(8, 8, 1)
    moments_info.image(0, "R32UI", "UINT_2D", "ids_out", qualifiers={"WRITE"})
    moments_info.push_constant("IVEC2", "image_size")
    moments_info.compute_source(r"""
        void main() {
            ivec2 p = ivec2(gl_GlobalInvocationID.xy);
            if (p.x >= image_size.x || p.y >= image_size.y) return;
            ivec2 top = ivec2(p.x, image_size.y - 1 - p.y);
            uint id = 0u;
            if (top.y >= 4 && top.y < 39 && top.x >= 5 && top.x < 14) id = 1u;
            if (top.y >= 5 && top.y < 15 && top.x >= 30 && top.x < 72) id = 2u;
            if (top.y >= 50 && top.y < 57 && top.x >= 75 && top.x < 85) id = 3u;
            imageStore(ids_out, p, uvec4(id));
        }
    """)
    moments_shader = gpu.shader.create_from_info(moments_info)
    moments_shader.bind()
    moments_shader.image("ids_out", moments_texture)
    moments_shader.uniform_int("image_size", (synthetic_index.shape[1], synthetic_index.shape[0]))
    gpu.compute.dispatch(moments_shader,
                         (synthetic_index.shape[1] + 7) // 8,
                         (synthetic_index.shape[0] + 7) // 8, 1)
    moments_pass = GpuFaceMomentsPass()
    actual_moments = moments_pass.render(
        moments_texture, synthetic_plane_of, len(synthetic_angles))
    expected_moments = np.zeros((len(synthetic_angles), 6), dtype=np.uint64)
    for plane_id in range(len(synthetic_angles)):
        ys, xs = np.nonzero(synthetic_planes == plane_id)
        if len(xs):
            expected_moments[plane_id] = (
                len(xs), xs.sum(dtype=np.uint64), ys.sum(dtype=np.uint64),
                np.square(xs.astype(np.uint64)).sum(dtype=np.uint64),
                np.square(ys.astype(np.uint64)).sum(dtype=np.uint64),
                (xs * ys).sum(dtype=np.uint64))
    moment_metrics = dict(moments_pass.last_metrics)
    gpu_moment_angles = marker.long_axis_angles_from_moments(
        actual_moments, synthetic_angles)
    if not np.array_equal(actual_moments, expected_moments):
        raise AssertionError(
            f"GPU face moments differ from exact CPU totals: {moment_metrics}; "
            f"actual={actual_moments.tolist()} expected={expected_moments.tolist()}")
    if not np.allclose(gpu_moment_angles, synthetic_reference, rtol=0.0, atol=1e-12):
        raise AssertionError(
            f"GPU face-moment long-axis angles differ from the pixel reference: "
            f"{gpu_moment_angles.tolist()} != {synthetic_reference.tolist()}")
    if (moment_metrics.get("dispatches") != 1
            or moment_metrics.get("pixel_id_upload_bytes") != 0
            or moment_metrics.get("cpu_reference_pixel_scan")
            or moment_metrics.get("readback_bytes")
                != len(synthetic_angles) * 6 * np.dtype(np.uint64).itemsize):
        raise AssertionError(f"GPU face moments were not compact and resident: {moment_metrics}")
    moments_texture = moments_shader = None
    moments_pass.close()
    if moments_pass._moment_storage is not None or moments_pass._plane_storage is not None:
        raise AssertionError("GpuFaceMomentsPass.close did not release retained resources")
    moments_pass = None

    # Exercise the high word of the split 64-bit GPU atomics with a compact
    # image and only 1,089 visible pixels, avoiding a large benchmark fixture.
    carry_width, carry_height = 2048, 64
    carry_texture = gpu.types.GPUTexture((carry_width, carry_height), format="R32UI")
    carry_info = gpu.types.GPUShaderCreateInfo()
    carry_info.local_group_size(8, 8, 1)
    carry_info.image(0, "R32UI", "UINT_2D", "ids_out", qualifiers={"WRITE"})
    carry_info.push_constant("IVEC2", "image_size")
    carry_info.compute_source(r"""
        void main() {
            ivec2 p = ivec2(gl_GlobalInvocationID.xy);
            if (p.x >= image_size.x || p.y >= image_size.y) return;
            int y_top = image_size.y - 1 - p.y;
            uint id = (p.x >= 2015 && y_top < 33) ? 1u : 0u;
            imageStore(ids_out, p, uvec4(id));
        }
    """)
    carry_shader = gpu.shader.create_from_info(carry_info)
    carry_shader.bind()
    carry_shader.image("ids_out", carry_texture)
    carry_shader.uniform_int("image_size", (carry_width, carry_height))
    gpu.compute.dispatch(carry_shader, (carry_width + 7) // 8,
                         (carry_height + 7) // 8, 1)
    carry_pass = GpuFaceMomentsPass()
    carry_actual = carry_pass.render(carry_texture, np.asarray((0,), dtype=np.int32), 1)
    carry_x = np.arange(2015, 2048, dtype=np.uint64)
    carry_y = np.arange(33, dtype=np.uint64)
    carry_expected = np.asarray([[
        len(carry_x) * len(carry_y),
        carry_x.sum(dtype=np.uint64) * len(carry_y),
        carry_y.sum(dtype=np.uint64) * len(carry_x),
        np.square(carry_x).sum(dtype=np.uint64) * len(carry_y),
        np.square(carry_y).sum(dtype=np.uint64) * len(carry_x),
        carry_x.sum(dtype=np.uint64) * carry_y.sum(dtype=np.uint64),
    ]], dtype=np.uint64)
    carry_metrics = dict(carry_pass.last_metrics)
    if (carry_expected[0, 3] <= np.iinfo(np.uint32).max
            or not np.array_equal(carry_actual, carry_expected)):
        raise AssertionError(
            f"GPU 64-bit carry moments are wrong: actual={carry_actual.tolist()} "
            f"expected={carry_expected.tolist()} metrics={carry_metrics}")
    carry_texture = carry_shader = None
    carry_pass.close()
    if carry_pass._moment_storage is not None or carry_pass._plane_storage is not None:
        raise AssertionError("high-carry GpuFaceMomentsPass.close retained resources")
    carry_pass = None
    lit = normals @ light
    face_values = np.where(lit > .45, 0, np.where(lit > -.05, 1, 2)).astype(np.float32)
    face_planes = np.asarray(plane_of, dtype=np.float32)
    face_colours = np.asarray([0.0, 1.0, 2.0], dtype=np.float32)
    face_tones = np.asarray([0.72, 0.48, 0.28], dtype=np.float32)
    face_pass = GpuFaceMapPass()
    resident = face_pass.render(depth_pass.id_texture, face_values, face_planes,
                                face_colours, face_tones)
    first_table_metrics = dict(face_pass.last_metrics)
    if (first_table_metrics.get("face_table_allocations") != 4
            or not first_table_metrics.get("output_texture_recreated")):
        raise AssertionError("first face-map render did not allocate the expected resources")
    original_table_ids = tuple(id(buffer) for buffer in face_pass._table_buffers)
    original_texture_id = id(resident)

    framebuffer = gpu.types.GPUFrameBuffer(color_slots=[resident])
    with framebuffer.bind():
        actual_maps = np.asarray(framebuffer.read_color(
            0, 0, width, height, 4, 0, "FLOAT"), dtype=np.float32).reshape(
                height, width, 4)[::-1].copy()
    visible = index >= 0
    values_match = np.array_equal(actual_maps[:, :, 0][visible],
                                  expected_values.astype(np.float32)[visible])
    planes_match = np.array_equal(actual_maps[:, :, 1][visible],
                                  expected_planes.astype(np.float32)[visible])
    expected_colours = np.where(visible, face_colours[np.clip(index, 0, None)], -1.0)
    expected_tones = np.where(visible, face_tones[np.clip(index, 0, None)], -1.0)
    colours_match = np.array_equal(actual_maps[:, :, 2], expected_colours)
    tones_match = np.array_equal(actual_maps[:, :, 3], expected_tones)
    background_match = np.all(actual_maps[~visible] == -1.0)
    if not (values_match and planes_match and colours_match and tones_match and background_match):
        raise AssertionError("resident maps differ from CPU marker face maps")

    # Compose cast and ground shadow classes into resident face maps without
    # materializing a CPU value/plane image.
    shadow_flag_source = np.zeros((height, width), dtype=np.float32)
    shadow_flag_source[0, 0] = 1.0
    shadow_flag_source[0, 1] = 2.0
    shadow_flags_initial = gpu.types.Buffer(
        "FLOAT", [height, width], shadow_flag_source.reshape(-1))
    shadow_flags_texture = gpu.types.GPUTexture(
        (width, height), format="R32F", data=shadow_flags_initial)
    shadow_face_pass = GpuFaceMapPass()
    ground_plane_id = int(np.max(face_planes)) + 1
    shadow_face_maps = shadow_face_pass.render(
        depth_pass.id_texture, face_values, face_planes, face_colours, face_tones,
        shadow_flags=shadow_flags_texture, ground_plane_id=ground_plane_id)
    shadow_facebuffer = gpu.types.GPUFrameBuffer(color_slots=[shadow_face_maps])
    with shadow_facebuffer.bind():
        shadow_maps_gpu = np.asarray(shadow_facebuffer.read_color(
            0, 0, width, height, 4, 0, "FLOAT"), dtype=np.float32).reshape(
                height, width, 4).copy()
    shadow_flag_framebuffer = gpu.types.GPUFrameBuffer(color_slots=[shadow_flags_texture])
    with shadow_flag_framebuffer.bind():
        shadow_flag_pixels = np.asarray(shadow_flag_framebuffer.read_color(
            0, 0, width, height, 1, 0, "FLOAT"), dtype=np.float32).reshape(
                height, width).copy()
    shadow_expected_gpu = actual_maps[::-1].copy()
    cast_flag_pixels = shadow_flag_pixels == 1.0
    ground_flag_pixels = shadow_flag_pixels == 2.0
    shadow_expected_gpu[:, :, 0][cast_flag_pixels | ground_flag_pixels] = 3.0
    shadow_expected_gpu[:, :, 1][ground_flag_pixels] = float(ground_plane_id)
    if (not cast_flag_pixels.any() or not ground_flag_pixels.any()
            or not np.array_equal(shadow_maps_gpu, shadow_expected_gpu)
            or not shadow_face_pass.last_metrics.get("shadow_flags_composited")
            or shadow_face_pass.last_metrics.get("shadow_flag_readback_bytes") != 0):
        raise AssertionError("resident face map shadow composition differs from its flags")
    shadow_composition_metrics = dict(shadow_face_pass.last_metrics)
    shadow_facebuffer = shadow_flag_framebuffer = None
    shadow_face_maps = shadow_flags_texture = shadow_flags_initial = None
    shadow_face_pass.close()
    shadow_face_pass = None

    base = np.full((height, width, 3), 255.0, dtype=np.float64)
    expected_fill = marker.paint(base, expected_values, expected_planes,
                                 np.zeros(max(1, len(face_planes))), style, 1.0,
                                 colour=expected_colours, tone=expected_tones) / 255.0
    paint_pass = GpuPaintPass()
    fill = paint_pass.render(expected_values, plane=expected_planes, angles=np.zeros(
        max(1, len(face_planes))), style=style, scale=1.0, medium="marker",
        colour=expected_colours, tone=expected_tones, resident_maps=resident)
    actual_fill = paint_pass.readback(fill)[:, :, :3]
    fill_error = np.abs(actual_fill - expected_fill)
    tolerance = 2.0 / 255.0
    if float(fill_error.max(initial=0.0)) > tolerance:
        raise AssertionError(f"resident marker fill max error {fill_error.max():.8g} exceeds {tolerance:.8g}")
    paint_metrics = dict(paint_pass.last_diagnostics)
    if paint_metrics.get("map_upload_bytes") != 0 or paint_metrics.get("resident_map_readback_bytes") != 0:
        raise AssertionError("resident paint path transferred a full-resolution map")
    deferred_fill = paint_pass.render(
        None, plane=None, angles=np.zeros(max(1, len(face_planes))), style=style,
        scale=1.0, medium="marker", resident_maps=resident,
        resident_colour_available=True, resident_tone_available=True)
    deferred_actual = paint_pass.readback(deferred_fill)[:, :, :3]
    deferred_fill_error = np.abs(deferred_actual - expected_fill)
    if float(deferred_fill_error.max(initial=0.0)) > tolerance:
        raise AssertionError(
            f"deferred resident marker fill max error {deferred_fill_error.max():.8g} "
            f"exceeds {tolerance:.8g}")
    deferred_paint_metrics = dict(paint_pass.last_diagnostics)
    if (deferred_paint_metrics.get("resident_layer_bounds_dispatches") != 1
            or deferred_paint_metrics.get("resident_layer_bounds_readback_bytes") != 0
            or deferred_paint_metrics.get("map_upload_bytes") != 0
            or deferred_paint_metrics.get("resident_map_readback_bytes") != 0):
        raise AssertionError("deferred paint path transferred per-pixel maps or bounds")
    contrast_style = marker.MarkerStyle(colour_mode="contrast", offset=0, width=6,
                                        strength=style.strength, ink_texture=False)
    from croquis_blender.core import ink
    expected_contrast = ink.paint(base, expected_values, expected_tones, 1.0,
                                  texture=False, strength=contrast_style.strength) / 255.0
    contrast_fill = paint_pass.render(
        None, plane=None, angles=np.zeros(max(1, len(face_planes))),
        style=contrast_style, scale=1.0, medium="marker", resident_maps=resident,
        resident_colour_available=True, resident_tone_available=True)
    contrast_actual = paint_pass.readback(contrast_fill)[:, :, :3]
    contrast_error = np.abs(contrast_actual - expected_contrast)
    if float(contrast_error.max(initial=0.0)) > tolerance:
        raise AssertionError(
            f"resident contrast max error {contrast_error.max():.8g} exceeds {tolerance:.8g}")
    contrast_paint_metrics = dict(paint_pass.last_diagnostics)
    if (contrast_paint_metrics.get("map_upload_bytes") != 0
            or contrast_paint_metrics.get("resident_map_readback_bytes") != 0):
        raise AssertionError("resident contrast transferred full-resolution face maps")
    if first_table_metrics.get("map_upload_bytes") != 0 or first_table_metrics.get("map_readback_bytes") != 0:
        raise AssertionError("face-map producer transferred a full-resolution map")

    # Change table contents without changing their active size. Blender 5.3's
    # GPUStorageBuf.update accepts a Buffer and preserves the allocated store;
    # this must reuse all four table buffers and the output texture.
    changed_colours = np.asarray([2.0, 0.0, 1.0], dtype=np.float32)
    changed_tones = np.asarray([0.22, 0.52, 0.82], dtype=np.float32)
    resident_reuse = face_pass.render(depth_pass.id_texture, face_values, face_planes,
                                      changed_colours, changed_tones)
    if resident_reuse is not resident or id(resident_reuse) != original_texture_id:
        raise AssertionError("same-size face map render recreated its output texture")
    if tuple(id(buffer) for buffer in face_pass._table_buffers) != original_table_ids:
        raise AssertionError("same-capacity face map render recreated a table buffer")
    reuse_framebuffer = gpu.types.GPUFrameBuffer(color_slots=[resident_reuse])
    with reuse_framebuffer.bind():
        changed_maps = np.asarray(reuse_framebuffer.read_color(
            0, 0, width, height, 4, 0, "FLOAT"), dtype=np.float32).reshape(
                height, width, 4)[::-1].copy()
    changed_expected_colours = np.where(visible, changed_colours[np.clip(index, 0, None)], -1.0)
    changed_expected_tones = np.where(visible, changed_tones[np.clip(index, 0, None)], -1.0)
    if (not np.array_equal(changed_maps[:, :, 2], changed_expected_colours)
            or not np.array_equal(changed_maps[:, :, 3], changed_expected_tones)):
        raise AssertionError("GPUStorageBuf.update did not refresh changed face-table contents")
    face_metrics = dict(face_pass.last_metrics)
    if (face_metrics.get("face_table_reuses") != 4
            or face_metrics.get("face_table_allocations") != 0
            or face_metrics.get("face_table_updates") != 2
            or face_metrics.get("face_table_upload_bytes") <= 0
            or face_metrics.get("face_table_unchanged_slots") != 2
            or face_metrics.get("output_texture_recreated")):
        raise AssertionError("face map update did not reuse buffers and upload only changed tables")
    resident_stable = face_pass.render(depth_pass.id_texture, face_values, face_planes,
                                       changed_colours, changed_tones)
    stable_metrics = dict(face_pass.last_metrics)
    if (resident_stable is not resident or stable_metrics.get("face_table_updates") != 0
            or stable_metrics.get("face_table_upload_bytes") != 0
            or stable_metrics.get("face_table_unchanged_slots") != 4):
        raise AssertionError("unchanged face tables were uploaded again")

    # When the hardware depth test collapses near-coincident surfaces to the
    # same float value, upload the exact hybrid reference IDs and prove the
    # resident consumers see the repaired attachment.
    tie_triangles = np.stack((tris[0], tris[0].copy()))
    tie_triangles[1, :, 2] -= 1.0e-13
    _tie_cpu_z, tie_cpu_ids = visibility.depth_buffer(
        tie_triangles, np.eye(4), width, height, persp=False)
    _tie_gpu_z, tie_gpu_ids, _tie_metrics = depth_pass.render(
        tie_triangles, np.eye(4), width, height, False,
        geometry_key=("face-map-near-tie", width, height))
    tie_visible = tie_cpu_ids >= 0
    tie_mismatches = int(np.count_nonzero(tie_cpu_ids[tie_visible]
                                          != tie_gpu_ids[tie_visible]))
    if tie_mismatches == 0 or not depth_pass.upload_reference_ids(tie_cpu_ids):
        raise AssertionError("near-tie fixture did not exercise CPU ID repair upload")
    tie_values = np.asarray((0.0, 2.0), dtype=np.float32)
    tie_planes = np.asarray((3.0, 7.0), dtype=np.float32)
    tie_colours = np.asarray((1.0, 2.0), dtype=np.float32)
    tie_tones = np.asarray((0.72, 0.28), dtype=np.float32)
    tie_resident = face_pass.render(depth_pass.id_texture, tie_values, tie_planes,
                                    tie_colours, tie_tones)
    tie_framebuffer = gpu.types.GPUFrameBuffer(color_slots=[tie_resident])
    with tie_framebuffer.bind():
        tie_maps = np.asarray(tie_framebuffer.read_color(
            0, 0, width, height, 4, 0, "FLOAT"), dtype=np.float32).reshape(
                height, width, 4)[::-1].copy()
    tie_indices = np.clip(tie_cpu_ids, 0, None)
    if (not np.array_equal(tie_maps[:, :, 0][tie_visible], tie_values[tie_indices][tie_visible])
            or not np.array_equal(tie_maps[:, :, 1][tie_visible], tie_planes[tie_indices][tie_visible])
            or not np.array_equal(tie_maps[:, :, 2][tie_visible], tie_colours[tie_indices][tie_visible])
            or not np.array_equal(tie_maps[:, :, 3][tie_visible], tie_tones[tie_indices][tie_visible])):
        raise AssertionError("resident face maps ignored uploaded CPU reference IDs")
    tie_framebuffer = tie_resident = tie_maps = None
    reuse_framebuffer = None
    framebuffer = None
    changed_maps = None
    resident_reuse = None
    resident_stable = None
    face_pass.close()
    face_close_cleared = (not face_pass._table_buffers and not face_pass._table_uploads
                          and not face_pass._table_snapshots
                          and face_pass._table_capacity == 0 and face_pass._maps is None)
    if not face_close_cleared:
        raise AssertionError("GpuFaceMapPass.close did not release retained resources")

    # Exercise the selection gate through the real scene adapter and renderer.
    # BlenderView supplies material marker/tone arrays even for default faces;
    # the resident path must map those per-face tables too.
    scene = bpy.context.scene
    for obj in list(scene.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    bpy.ops.mesh.primitive_cube_add(size=1.5, location=(0.0, 0.0, 0.0))
    bpy.ops.object.camera_add(location=(0.0, -4.0, 0.0), rotation=(np.pi / 2.0, 0.0, 0.0))
    scene.camera = bpy.context.object
    scene.render.resolution_x, scene.render.resolution_y = width, height
    scene.render.resolution_percentage = 100
    graph = bpy.context.evaluated_depsgraph_get()
    camera = scene_view_module.camera_from_object(scene.camera, graph, scene)
    source = scene_view_module.BlenderView(bpy.context, graph, camera)
    settings = presets.apply_preset(presets.DEFAULTS, "colour_marker")
    settings.update(shadows=False, hatching=False, unfinished=False,
                    construction=True, ground=False, weight=0)
    renderer = GpuRenderer()
    shadow_resident_pass = None
    contrast_resident_pass = None
    ambiguous_renderer_metrics = None
    shadow_renderer_metrics = None
    contrast_shadow_renderer_metrics = None
    construction_fallback_renderer = None
    construction_fallback_layers = None
    construction_fallback_metrics = None
    construction_geometry_opacity_exact = False
    construction_rgba_exact = False
    construction_stroke_count = 0
    paper_lifecycle_pass = None
    paper_cache_lifecycle = None
    shadow_fill_error = contrast_shadow_fill_error = None
    try:
        settings["weight"] = 20
        _layers, _passes, integration_metrics = renderer.render(
            source, RenderRequest(width), settings)
        if not integration_metrics.get("resident_face_maps_used"):
            raise AssertionError("GpuRenderer did not select resident face maps for the eligible BlenderView")
        if not integration_metrics.get("cpu_face_maps_deferred"):
            raise AssertionError("GpuRenderer still materialized eligible CPU value/colour/tone maps")
        if integration_metrics["depth"]["readback_bytes"] != 0:
            raise AssertionError("resident fill read back camera attachments without a CPU consumer")
        construction_visibility = integration_metrics.get("construction_visibility", {})
        if (construction_visibility.get("cpu_fallback") is not False
                or integration_metrics.get("camera_id_readback_bytes") != 0):
            raise AssertionError(
                "construction strokes materialized camera IDs instead of sampling the resident attachment: "
                f"{construction_visibility}")
        if (not construction_visibility.get("resident")
                or construction_visibility.get("rays", 0) <= 0
                or construction_visibility.get("samples", 0) <= 0):
            raise AssertionError(
                f"integrated construction fixture did not exercise resident probe rays: "
                f"{construction_visibility}")
        integration_angle_metrics = integration_metrics.get("long_axis_reduction", {})
        if (integration_angle_metrics.get("backend") != "gpu_integer_moments"
                or integration_angle_metrics.get("dispatches") != 1
                or integration_angle_metrics.get("pixel_id_upload_bytes") != 0
                or integration_angle_metrics.get("cpu_reference_pixel_scan")):
            raise AssertionError(
                f"GpuRenderer did not reduce long-axis moments on the GPU: "
                f"{integration_angle_metrics}")
        integration_paint = renderer.paint_pass.last_diagnostics
        if integration_paint.get("map_upload_bytes") != 0:
            raise AssertionError("GpuRenderer uploaded per-pixel face maps in the resident path")
        stroke_first_pass = integration_metrics.get("stroke_rasterization", {})
        if (not stroke_first_pass.get("paper_copy_resident")
                or stroke_first_pass.get("base_initialization_upload_bytes") != 0
                or stroke_first_pass.get("paper_texture_upload_bytes", 0) <= 0):
            raise AssertionError(
                f"GPU stroke composition uploaded its full image base: {stroke_first_pass}")
        first_rgba = renderer.stroke_pass.read(_layers.gpu_texture)
        _paper_cache_layers, _, paper_cache_metrics = renderer.render(
            source, RenderRequest(width), settings)
        cached_rgba = renderer.stroke_pass.read(_paper_cache_layers.gpu_texture)
        stroke_cached_pass = paper_cache_metrics.get("stroke_rasterization", {})
        if (not stroke_cached_pass.get("paper_cache_hit")
                or stroke_cached_pass.get("paper_texture_upload_bytes") != 0
                or stroke_cached_pass.get("base_initialization_upload_bytes") != 0
                or not np.array_equal(first_rgba, cached_rgba)):
            raise AssertionError(
                "cached GPU paper changed the image or required an image-base upload: "
                f"{stroke_cached_pass}")

        construction_fallback_renderer = GpuRenderer()
        construction_fallback_renderer.visibility_pass.first_occupied_samples = (
            lambda *_args: None)
        construction_fallback_layers, _, construction_fallback_metrics = (
            construction_fallback_renderer.render(
                source, RenderRequest(width), settings))
        fallback_construction_visibility = construction_fallback_metrics.get(
            "construction_visibility", {})
        resident_construction_strokes = next(iter(renderer._construction_cache.values()), None)
        fallback_construction_strokes = next(
            iter(construction_fallback_renderer._construction_cache.values()), None)
        construction_stroke_count = (len(resident_construction_strokes)
                                     if resident_construction_strokes is not None else 0)

        def exact_strokes(left, right):
            return (left is not None and right is not None and len(left) == len(right)
                    and all(a.opacity == b.opacity
                            and np.array_equal(a.outline, b.outline)
                            for a, b in zip(left, right)))

        construction_geometry_opacity_exact = exact_strokes(
            resident_construction_strokes, fallback_construction_strokes)
        fallback_rgba = construction_fallback_renderer.stroke_pass.read(
            construction_fallback_layers.gpu_texture)
        construction_rgba_exact = np.array_equal(first_rgba, fallback_rgba)
        if (construction_stroke_count <= 0
                or not construction_geometry_opacity_exact or not construction_rgba_exact
                or not fallback_construction_visibility.get("cpu_fallback")
                or construction_fallback_metrics.get("camera_id_readback_bytes", 0) <= 0):
            raise AssertionError(
                "resident construction differs from the CPU fallback or the fallback "
                "did not read camera IDs: "
                f"resident={construction_visibility}, fallback={fallback_construction_visibility}, "
                f"camera_id_readback_bytes="
                f"{construction_fallback_metrics.get('camera_id_readback_bytes')}, "
                f"geometry_opacity_exact={construction_geometry_opacity_exact}, "
                f"rgba_exact={construction_rgba_exact}, "
                f"construction_stroke_count={construction_stroke_count}")

        paper_lifecycle_pass = GpuStrokePass()
        max_paper_entries = 0
        max_paper_gpu_bytes = 0
        for cycle in range(30):
            sheet = np.full((24 + cycle, 32 + cycle, 3), cycle, dtype=np.uint8)
            paper_texture, _paper_upload_bytes = paper_lifecycle_pass._paper_texture(gpu, sheet)
            max_paper_entries = max(max_paper_entries, len(paper_lifecycle_pass._paper_cache))
            max_paper_gpu_bytes = max(max_paper_gpu_bytes,
                                      paper_lifecycle_pass._paper_cache_gpu_bytes)
            if (len(paper_lifecycle_pass._paper_cache) > 2
                    or paper_lifecycle_pass._paper_cache_gpu_bytes > 64 * 1024 * 1024):
                raise AssertionError("resized GPU paper cache exceeded its entry or byte limit")
            paper_texture = sheet = None
        paper_lifecycle_pass.close()
        paper_cache_lifecycle = {
            "resize_cycles": 30,
            "max_entries": max_paper_entries,
            "max_gpu_bytes": max_paper_gpu_bytes,
            "cache_entries_after_close": len(paper_lifecycle_pass._paper_cache),
            "gpu_bytes_after_close": paper_lifecycle_pass._paper_cache_gpu_bytes,
        }
        if (paper_cache_lifecycle["cache_entries_after_close"] != 0
                or paper_cache_lifecycle["gpu_bytes_after_close"] != 0):
            raise AssertionError("GPU paper textures remained cached after close")
        paper_lifecycle_pass = None
        settings["weight"] = 0

        # Resolve overlapping materials directly into the resident ID map.
        for obj in list(scene.objects):
            bpy.data.objects.remove(obj, do_unlink=True)
        tie_vertices = [(-0.8, 0.0, -0.7), (0.8, 0.0, -0.7), (0.0, 0.0, 0.7)]
        for name, marker_id in (("CroquisTieRed", 0), ("CroquisTieBlue", 15)):
            mesh = bpy.data.meshes.new(name + "Mesh")
            mesh.from_pydata(tie_vertices, [], [(0, 1, 2)])
            material = bpy.data.materials.new(name)
            material.use_nodes = True
            srgb = np.asarray(palette.MARKERS[marker_id], dtype=np.float64) / 255.0
            linear = np.where(srgb <= 0.04045, srgb / 12.92,
                              ((srgb + 0.055) / 1.055) ** 2.4)
            colour = (*linear, 1.0)
            material.diffuse_color = colour
            material.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = colour
            mesh.materials.append(material)
            tie_object = bpy.data.objects.new(name, mesh)
            if marker_id == 15:
                # Keep the planes in the same rounded ambiguity group while
                # making exact CPU depth prefer the second face. Hardware
                # depth collapses this offset, exercising the resident repair.
                tie_object.location.y = -1.0e-13
            scene.collection.objects.link(tie_object)
        bpy.ops.object.camera_add(location=(0.0, -4.0, 0.0),
                                  rotation=(np.pi / 2.0, 0.0, 0.0))
        scene.camera = bpy.context.object
        bpy.context.view_layer.update()
        graph = bpy.context.evaluated_depsgraph_get()
        camera = scene_view_module.camera_from_object(scene.camera, graph, scene)
        tie_source = scene_view_module.BlenderView(bpy.context, graph, camera)
        if len(np.unique(tie_source.croquis_colours[1])) < 2:
            raise AssertionError(
                "near-tie materials did not map to distinct Croquis markers: "
                f"{tie_source.croquis_colours[1]!r}, tones={tie_source.croquis_colours[2]!r}")
        _tie_layers, tie_passes, ambiguous_renderer_metrics = renderer.render(
            tie_source, RenderRequest(width), settings)
        integrated_id_repair = ambiguous_renderer_metrics.get(
            "material_id_repair", {})
        if (ambiguous_renderer_metrics["depth"]["readback_bytes"] != 0
                or integrated_id_repair.get("readback_bytes") != 0):
            raise AssertionError("resident fill read back native or resolved camera IDs")
        if (not ambiguous_renderer_metrics.get("resident_face_maps_used")
                or not ambiguous_renderer_metrics.get("cpu_face_maps_deferred")
                or integrated_id_repair.get("strategy") != "gpu_exact_tiles"
                or integrated_id_repair.get("candidate_face_count", 0) <= 0
                or integrated_id_repair.get("reference_face_count") != 0
                or ambiguous_renderer_metrics["cpu_reference_material_ids"]
                or tie_passes.get("triangle_id") != "gpu_fp64_tiles_r32ui"):
            raise AssertionError(
                "ambiguous material IDs did not use the exact GPU raster before "
                f"resident-map use: {integrated_id_repair}")

        # The unfinished fill uses resident IDs, even on an ambiguous view.
        settings["unfinished"] = True
        _resident_fade_layers, _, fade_metrics = renderer.render(tie_source, RenderRequest(width), settings)
        _resident_fade_layers = None
        if (not fade_metrics["fade"].get("resident") or fade_metrics["fade"]["pixel_upload_bytes"]
                or fade_metrics["camera_id_readback_bytes"]):
            raise AssertionError(f"unfinished fill materialized camera IDs or fade: {fade_metrics['fade']}")
        resident_fade_pixels = renderer.paint_pass.readback()
        _resident_fade_layers, _, cached_fade_metrics = renderer.render(tie_source, RenderRequest(width), settings)
        _resident_fade_layers = None
        if (not cached_fade_metrics["fade"].get("cache_hit")
                or cached_fade_metrics["fade"]["readback_bytes"] != 0):
            raise AssertionError("unchanged subject and fade were reduced again")
        settings["unfinished"] = False

        # Opaque mask on a transparent sheet still needs IDs on the CPU.
        settings["opacity"] = 50
        for expected_bytes in (width * height * 4, 0):
            _subject_layers, _, subject_metrics = renderer.render(
                tie_source, RenderRequest(width, transparent=True), settings)
            _subject_layers = None
            if (not subject_metrics["view_cache_hit"]
                    or subject_metrics["camera_id_readback_bytes"] != expected_bytes
                    or subject_metrics["depth"]["native_id_readback_bytes"] != 0
                    or subject_metrics["material_id_repair"]["readback_bytes"] != expected_bytes):
                raise AssertionError(f"cached subject read the wrong ID attachment: {subject_metrics['depth']}")
        _, tie_reference_ids = visibility.depth_buffer(
            renderer._view.tris, renderer._view.M, width, height,
            bool(renderer._view.camera.perspective))
        if not np.array_equal(renderer._view.index, tie_reference_ids):
            raise AssertionError("cached CPU consumer did not receive the reference IDs")
        settings["opacity"] = 0

        from croquis_blender.rendering.gpu import fade as fade_module
        fade_budget = fade_module._MAX_BOUNDS_BYTES
        settings["unfinished"] = True
        renderer.fade_pass._view_key = None
        fade_module._MAX_BOUNDS_BYTES = 0
        try:
            _resident_fade_layers, _, fallback_fade_metrics = renderer.render(
                tie_source, RenderRequest(width), settings)
            _resident_fade_layers = None
        finally:
            fade_module._MAX_BOUNDS_BYTES = fade_budget
            settings["unfinished"] = False
        if (fallback_fade_metrics["fade"].get("fallback_reason") !=
                "subject bounds table exceeds the readback budget"
                or fallback_fade_metrics["fade"]["pixel_upload_bytes"] != width * height * 4):
            raise AssertionError("rejected subject table did not use the legacy fade")
        np.testing.assert_allclose(renderer.paint_pass.readback(), resident_fade_pixels, atol=1e-7, rtol=0)

        # Reject the tile budget and give the CPU fallback an incomplete mask.
        # The fallback must still upload the exact IDs in place.
        from croquis_blender.rendering.gpu import material_ids
        renderer._view = renderer._view_key = None
        upload_candidates = renderer.depth_pass.upload_reference_id_candidates
        tile_budget = material_ids._MAX_TILE_REFERENCES

        def force_candidate_miss(reference_index, current_index, candidate_faces):
            return upload_candidates(reference_index, current_index,
                                      np.zeros_like(candidate_faces))

        renderer.depth_pass.upload_reference_id_candidates = force_candidate_miss
        material_ids._MAX_TILE_REFERENCES = 0
        try:
            _fallback_layers, _fallback_passes, fallback_renderer_metrics = renderer.render(
                tie_source, RenderRequest(width), settings)
        finally:
            material_ids._MAX_TILE_REFERENCES = tile_budget
            renderer.depth_pass.upload_reference_id_candidates = upload_candidates
        integrated_fallback = fallback_renderer_metrics.get("material_id_repair", {})
        if (integrated_fallback.get("strategy") != "full_reference_upload"
                or integrated_fallback.get("gpu_fallback_reason") != "exact ID tile reference budget exceeded"
                or integrated_fallback.get("fallback_reason")
                    != "reference_mismatch_outside_candidate_faces"
                or integrated_fallback.get("upload_bytes")
                    != integrated_fallback.get("full_upload_bytes")):
            raise AssertionError(
                "hybrid renderer did not fail closed on a missed material candidate: "
                f"{integrated_fallback}")
        if (fallback_renderer_metrics["depth"]["native_id_readback_bytes"] != width * height * 4
                or fallback_renderer_metrics["camera_id_readback_bytes"] != width * height * 4
                or not np.array_equal(renderer._view.index, tie_reference_ids)):
            raise AssertionError("CPU recovery did not read native IDs once and preserve resolved IDs")
        if (renderer.depth_pass._projector is not None
                and renderer.depth_pass.id_texture
                    is not renderer.depth_pass._projector.id_texture):
            raise AssertionError(
                "full ID fallback replaced the projector's resident texture alias")

        # Continue the existing fallback checks with a fresh eligible view.
        for obj in list(scene.objects):
            bpy.data.objects.remove(obj, do_unlink=True)
        bpy.ops.mesh.primitive_cube_add(size=1.5, location=(0.0, 0.0, 0.0))
        bpy.ops.object.camera_add(location=(0.0, -4.0, 0.0),
                                  rotation=(np.pi / 2.0, 0.0, 0.0))
        scene.camera = bpy.context.object
        graph = bpy.context.evaluated_depsgraph_get()
        camera = scene_view_module.camera_from_object(scene.camera, graph, scene)
        source = scene_view_module.BlenderView(bpy.context, graph, camera)
        cpu_shadow_view = drawing.View(source, width, height)
        settings["shadows"] = True
        _shadow_layers, _shadow_passes, shadow_metrics = renderer.render(
            source, RenderRequest(width), settings)
        shadow_fill_error = assert_gpu_fill_matches_cpu(
            _shadow_layers, renderer, cpu_shadow_view,
            presets.marker_style(settings), "colour marker")
        shadow_visible_runs = shadow_metrics.get("visible_runs", {})
        if (not shadow_metrics.get("resident_face_maps_used")
                or not shadow_metrics.get("cpu_face_maps_deferred")):
            raise AssertionError("shadow rendering did not keep face maps resident")
        if (shadow_visible_runs.get("dispatches", 0) <= 0
                or shadow_visible_runs.get("fallbacks", 0) != 0):
            raise AssertionError(
                f"renderer did not use compact GPU visible runs: {shadow_visible_runs}")
        shadow_sampling_metrics = shadow_metrics.get("shadow_sampling", {})
        if (not shadow_sampling_metrics.get("resident_flags")
                or shadow_sampling_metrics.get("readback_bytes") != 0):
            raise AssertionError("GPU shadow flags were read back to CPU")
        if (not shadow_sampling_metrics.get("view_id_texture_used")
                or shadow_sampling_metrics.get("index_upload_bytes") != 0
                or shadow_sampling_metrics.get("view_index_pixels_avoided", 0) <= 0):
            raise AssertionError(
                "resident shadow sampling uploaded camera IDs instead of using the R32UI texture")
        shadow_depth_passes = shadow_metrics.get("shadow_depth_passes", [])
        if any(item.get("readback_bytes") != 0 for item in shadow_depth_passes):
            raise AssertionError("GPU shadow depth attachments were read back to CPU")
        if not shadow_metrics.get("face_maps", {}).get("shadow_flags_composited"):
            raise AssertionError("resident face maps did not compose GPU shadow flags")
        if renderer.paint_pass.last_diagnostics.get("map_upload_bytes") != 0:
            raise AssertionError("shadowed resident paint uploaded CPU face maps")
        shadow_resident_pass = _shadow_passes.get("face_value_plane_angle_maps")
        shadow_renderer_metrics = {
            "cpu_face_maps_deferred": shadow_metrics.get("cpu_face_maps_deferred"),
            "resident_face_maps_used": shadow_metrics.get("resident_face_maps_used"),
            "visible_runs": shadow_visible_runs,
            "shadow_depth_passes": shadow_metrics.get("shadow_depth_passes"),
            "shadow_sampling": shadow_sampling_metrics,
            "face_maps": shadow_metrics.get("face_maps"),
            "paint_map_upload_bytes": renderer.paint_pass.last_diagnostics.get(
                "map_upload_bytes"),
        }
        settings.update(shadows=False, materials="contrast")
        _contrast_layers, _contrast_passes, contrast_metrics = renderer.render(
            source, RenderRequest(width), settings)
        if (not contrast_metrics.get("resident_face_maps_used")
                or not contrast_metrics.get("cpu_face_maps_deferred")):
            raise AssertionError("contrast without shadows did not use resident face maps")
        if _contrast_passes.get("face_value_plane_angle_maps") != (
                "gpu_resident_face_value_colour_tone_cpu_plane_angles"):
            raise AssertionError("contrast without shadows did not report resident face maps")
        if renderer.paint_pass.last_diagnostics.get("map_upload_bytes") != 0:
            raise AssertionError("resident contrast uploaded CPU face maps")
        contrast_resident_pass = _contrast_passes.get("face_value_plane_angle_maps")

        settings["shadows"] = True
        _contrast_shadow_layers, _contrast_shadow_passes, contrast_shadow_metrics = renderer.render(
            source, RenderRequest(width), settings)
        contrast_shadow_fill_error = assert_gpu_fill_matches_cpu(
            _contrast_shadow_layers, renderer, cpu_shadow_view,
            presets.marker_style(settings), "contrast")
        if (not contrast_shadow_metrics.get("cpu_face_maps_deferred")
                or not contrast_shadow_metrics.get("resident_face_maps_used")
                or not contrast_shadow_metrics.get("face_maps", {}).get("shadow_flags_composited")):
            raise AssertionError("contrast with shadows did not use resident shadow composition")
        if any(item.get("readback_bytes") != 0
               for item in contrast_shadow_metrics.get("shadow_depth_passes", [])):
            raise AssertionError("contrast shadow depth attachments were read back to CPU")
        contrast_shadow_sampling = contrast_shadow_metrics.get("shadow_sampling", {})
        if (not contrast_shadow_sampling.get("view_id_texture_used")
                or contrast_shadow_sampling.get("index_upload_bytes") != 0
                or contrast_shadow_sampling.get("view_index_pixels_avoided", 0) <= 0):
            raise AssertionError(
                "resident contrast shadows uploaded camera IDs instead of using the R32UI texture")
        contrast_shadow_renderer_metrics = {
            "cpu_face_maps_deferred": contrast_shadow_metrics.get("cpu_face_maps_deferred"),
            "resident_face_maps_used": contrast_shadow_metrics.get("resident_face_maps_used"),
            "shadow_depth_passes": contrast_shadow_metrics.get("shadow_depth_passes"),
            "shadow_sampling": contrast_shadow_metrics.get("shadow_sampling"),
            "face_maps": contrast_shadow_metrics.get("face_maps"),
            "paint_map_upload_bytes": renderer.paint_pass.last_diagnostics.get(
                "map_upload_bytes"),
        }

        watercolour_settings = presets.apply_preset(presets.DEFAULTS, "watercolour")
        watercolour_settings.update(shadows=True, hatching=False, unfinished=True,
                                    construction=False, ground=False, weight=0)
        _watercolour_layers, _watercolour_passes, watercolour_metrics = renderer.render(
            source, RenderRequest(width), watercolour_settings)
        watercolour_paint = dict(renderer.paint_pass.last_diagnostics)
        if (not watercolour_metrics["cpu_face_maps_deferred"]
                or not watercolour_metrics["resident_face_maps_used"]
                or not watercolour_metrics["face_maps"].get("shadow_flags_composited")
                or not watercolour_metrics["fade"].get("resident")
                or watercolour_metrics["camera_id_readback_bytes"] != 0
                or watercolour_paint.get("fade_upload_bytes") != 0
                or watercolour_paint.get("pixel_map_upload_bytes") != 0
                or watercolour_paint.get("resident_map_readback_bytes") != 0):
            raise AssertionError("watercolour sent CPU pixel maps or read back resident maps")
        palette_size = int(np.count_nonzero(np.unique(source.croquis_colours[1]) >= 0))
        if watercolour_paint["wash_layers"] > 2 * palette_size + 3:
            raise AssertionError("watercolour scheduled palette colours absent from the scene")
        watercolour_error = assert_gpu_fill_matches_cpu(
            _watercolour_layers, renderer, cpu_shadow_view,
            presets.marker_style(watercolour_settings), "watercolour",
            fade=compose.fade_map(compose.subject_mask(cpu_shadow_view.index, cpu_shadow_view.tris),
                                  cpu_shadow_view.bh / 1000.0))
        report["watercolour_renderer"] = {
            "fill_max_absolute_error": watercolour_error,
            "scene_palette_size": palette_size,
            "paint": watercolour_paint,
            "shadow_sampling": watercolour_metrics["shadow_sampling"],
        }
    finally:
        _layers = _passes = _paper_cache_layers = None
        construction_fallback_layers = None
        paper_texture = sheet = None
        _shadow_layers = _shadow_passes = None
        _contrast_layers = _contrast_passes = _contrast_shadow_layers = _contrast_shadow_passes = None
        _watercolour_layers = _watercolour_passes = None
        _fallback_layers = _fallback_passes = None
        _tie_layers = tie_passes = tie_source = source = None
        if paper_lifecycle_pass:
            paper_lifecycle_pass.close()
        if construction_fallback_renderer:
            construction_fallback_renderer.close()
        renderer.close()

    report.update({"status": "passed", "backend": backend,
        "resolution": [width, height], "triangles": len(tris),
        "visible_pixels": int(visible.sum()), "values_exact": values_match,
        "planes_exact": planes_match, "colours_exact": colours_match,
        "tones_exact": tones_match, "background_exact": bool(background_match),
        "fill_max_abs_error": float(fill_error.max(initial=0.0)),
        "fill_mean_abs_error": float(fill_error.mean()),
        "fill_tolerance": tolerance, "depth_metrics": depth_metrics,
        "deferred_fill_max_abs_error": float(deferred_fill_error.max(initial=0.0)),
        "deferred_paint_metrics": deferred_paint_metrics,
        "resident_contrast_max_abs_error": float(contrast_error.max(initial=0.0)),
        "resident_contrast_metrics": contrast_paint_metrics,
        "resident_shadow_composition": {
            "gpu_map_matches_flags": True,
            "ground_plane_id": ground_plane_id,
            "cast_pixels": int(cast_flag_pixels.sum()),
            "ground_pixels": int(ground_flag_pixels.sum()),
            "metrics": shadow_composition_metrics},
        "face_map_metrics": face_metrics, "paint_metrics": paint_metrics,
        "long_axis_moments": {
            "exact_synthetic_moments": True,
            "angles_match_cpu": True,
            "metrics": moment_metrics,
            "high_word_carry_exact": True,
            "high_word_metrics": carry_metrics,
        },
        "material_tie_id_repair": {"gpu_mismatch_pixels_before_repair": tie_mismatches,
                                    "upload_bytes": depth_pass.last_id_upload_bytes,
                                    "resident_maps_match_reference": True},
        "face_table_first_render": first_table_metrics,
        "face_table_reuse": {"reused_buffers": face_metrics.get("face_table_reuses"),
                              "updated_tables": face_metrics.get("face_table_updates"),
                              "updated_bytes": face_metrics.get("face_table_upload_bytes"),
                              "unchanged_tables": stable_metrics.get("face_table_unchanged_slots"),
                              "capacity": face_metrics.get("face_table_capacity"),
                              "output_texture_recreated": face_metrics.get("output_texture_recreated"),
                              "close_cleared_resources": face_close_cleared},
        "renderer_integration": {"resident_face_maps_used": True,
                                  "map_upload_bytes": int(integration_paint.get("map_upload_bytes", -1)),
                                  "construction_visibility": construction_visibility,
                                  "construction_fallback_visibility": (
                                      construction_fallback_metrics.get("construction_visibility", {})
                                      if construction_fallback_metrics else {}),
                                  "construction_fallback_camera_id_readback_bytes": (
                                      construction_fallback_metrics.get("camera_id_readback_bytes", 0)
                                      if construction_fallback_metrics else 0),
                                  "construction_geometry_and_opacity_exact":
                                      construction_geometry_opacity_exact,
                                  "construction_stroke_count": construction_stroke_count,
                                  "construction_rgba_exact": construction_rgba_exact,
                                  "paper_first_pass": stroke_first_pass,
                                  "paper_cached_pass": stroke_cached_pass,
                                  "paper_cache_rgba_exact": True,
                                  "paper_cache_lifecycle": paper_cache_lifecycle,
                                  "ambiguous_material_ids": ambiguous_renderer_metrics,
                                  "cached_subject_id_readback_once": True,
                                  "ambiguous_material_id_fail_closed":
                                      fallback_renderer_metrics.get("material_id_repair", {}),
                                  "long_axis_reduction": integration_angle_metrics,
                                  "face_maps": integration_metrics.get("face_maps", {}),
                                  "shadowed_colour_marker": shadow_renderer_metrics,
                                  "shadowed_contrast": contrast_shadow_renderer_metrics,
                                  "shadowed_colour_fill_max_abs_error": shadow_fill_error,
                                  "shadowed_contrast_fill_max_abs_error": contrast_shadow_fill_error,
                                  "shadow_resident_face_map_pass": shadow_resident_pass,
                                  "contrast_resident_face_map_pass": contrast_resident_pass},
        "passes": {"depth_id": "gpu_raster", "face_maps": "gpu_compute",
                   "face_moments": "gpu_integer_atomics_compact_table",
                   "marker_fill": "gpu_compute",
                   "cpu_reference": "core.marker.face_values + core.marker.paint"}})
except Exception as exc:
    report["error"] = repr(exc)
    report["traceback"] = traceback.format_exc()
finally:
    fade_image = None
    if fade_pass: fade_pass.close()
    resident = fill = framebuffer = reuse_framebuffer = None
    resident_reuse = resident_stable = tie_resident = tie_framebuffer = tie_maps = None
    deferred_fill = deferred_actual = contrast_fill = contrast_actual = expected_contrast = None
    shadow_facebuffer = shadow_flag_framebuffer = shadow_face_maps = None
    shadow_flags_texture = shadow_flags_initial = shadow_flag_pixels = None
    actual_maps = actual_fill = expected_fill = index = zbuf = None
    moments_texture = moments_shader = None
    carry_texture = carry_shader = None
    if shadow_face_pass: shadow_face_pass.close()
    if moments_pass: moments_pass.close()
    if carry_pass: carry_pass.close()
    if paint_pass: paint_pass.close()
    if face_pass: face_pass.close()
    if depth_pass: depth_pass.close()
    gc.collect()
    (out / "gpu-face-maps-smoke.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("CROQUIS_GPU_FACE_MAP_RESULT=" + json.dumps(report, sort_keys=True))

sys.exit(0 if report["status"] == "passed" else 1)
