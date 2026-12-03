"""Compare native, repaired and exact GPU surface IDs with the CPU raster."""
import gc
import json
import os
import sys
import traceback
from collections import Counter
from pathlib import Path

import bpy
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
out = Path(os.environ["CROQUIS_TEST_OUT"])
out.mkdir(parents=True, exist_ok=True)
report = {"status": "failed", "suite": "gpu_material_ties",
          "scope": "gpu_depth_ids_against_exact_cpu_reference_for_material_ties",
          "cases": {}}
depth_pass = None


def fixture(kind):
    tri = np.asarray(((-0.78, -0.68, -0.25), (0.78, -0.68, -0.25),
                      (0.0, 0.78, -0.25)), dtype=np.float64)
    second = tri.copy()
    matrix = np.eye(4, dtype=np.float64)
    perspective = False
    if kind == "separated_material_planes":
        second[:, 2] += 0.10
    elif kind == "near_coincident":
        second[:, 2] -= 1.0e-8
    elif kind == "distant_origin_near_coincident":
        origin = 1.0e7
        tri += origin
        second = tri.copy()
        second[:, 2] -= 1.0e-8
        matrix[:3, 3] = -origin
    elif kind == "small_scale_near_coincident":
        scale = 1.0e-5
        tri *= scale
        second = tri.copy()
        second[:, 2] -= 1.0e-13
        matrix[:3, :3] *= 1.0 / scale
    elif kind == "partial_overlap":
        second[:, :2] = tri[:, :2] * 0.45 + np.asarray((0.04, -0.03))
    elif kind == "perspective_partial_overlap":
        second[:, :2] = tri[:, :2] * 0.45 + np.asarray((0.04, -0.03))
        matrix[3, 2] = 0.2
        matrix[3, 3] = 1.0
        perspective = True
    elif kind == "coincident_reverse_order":
        return np.ascontiguousarray(np.stack((second, tri))), matrix, perspective
    elif kind == "multiple_coplanar_materials":
        third = tri.copy()
        third[:, :2] = tri[:, :2] * 0.35 + np.asarray((-0.03, 0.02))
        return np.ascontiguousarray(np.stack((tri, second, third))), matrix, perspective
    elif kind == "many_separated_one_tie":
        planes = []
        for index, offset in enumerate(np.linspace(-0.45, 0.45, 10)):
            separated = tri.copy()
            column, row = index % 4, index // 4
            centre = np.asarray((-0.66 + 0.44 * column,
                                 -0.63 + 0.63 * row))
            separated[:, :2] = separated[:, :2] * 0.20 + centre
            separated[:, 2] += offset
            planes.append(separated)
        planes.append(planes[-1].copy())
        return np.ascontiguousarray(np.stack(planes)), matrix, perspective
    elif kind != "coincident":
        raise ValueError(f"unknown fixture: {kind}")
    return np.ascontiguousarray(np.stack((tri, second))), matrix, perspective


try:
    import gpu
    gpu.init()
    backend = str(gpu.platform.backend_type_get()).lower()
    requested = os.getenv("CROQUIS_GPU_BACKEND")
    if requested and backend != requested:
        raise RuntimeError(f"GPU backend mismatch: requested {requested}, got {backend}")

    from croquis_blender.core import visibility
    from croquis_blender.rendering.gpu.depth import GpuDepthPass
    from croquis_blender.rendering.preparation import GeometryPreparation

    width, height = 96, 72
    depth_pass = GpuDepthPass()
    for kind in ("coincident", "near_coincident",
                 "distant_origin_near_coincident", "small_scale_near_coincident",
                 "separated_material_planes", "partial_overlap",
                 "perspective_partial_overlap", "coincident_reverse_order",
                 "multiple_coplanar_materials", "many_separated_one_tie"):
        triangles, matrix, perspective = fixture(kind)
        # Distinct colours and identical tone classes make ambiguity depend on
        # material identity; the three-face fixture exercises more than a pair.
        colours = np.arange(len(triangles), dtype=np.int64)
        tones = np.full(len(triangles), 0.5, dtype=np.float64)
        cpu_z, cpu_ids = visibility.depth_buffer(
            triangles, matrix, width, height, persp=perspective)
        gpu_z, gpu_ids, metrics = depth_pass.render(
            triangles, matrix, width, height, perspective,
            geometry_key=("gpu-material-ties", kind, width, height))
        if metrics.get("cpu_fallback") or not str(metrics.get("projection", "")).startswith("gpu_fp64"):
            raise AssertionError(f"{kind}: expected native GPU depth/ID path, got {metrics}")

        prep = GeometryPreparation(max_bytes=2 * 1024 * 1024)
        prep.prepare(triangles, key=("material-tie", kind))
        requires_reference = prep.needs_material_resolution(
            colours, tones, material_key=("two-materials", kind))
        candidate_faces = prep.material_resolution_candidates(
            colours, tones, material_key=("two-materials", kind))
        if not candidate_faces.flags.writeable:
            candidate_cache_hit = prep.material_resolution_candidates(
                colours, tones, material_key=("two-materials", kind)) is candidate_faces
        else:
            candidate_cache_hit = False
        if (candidate_faces.shape != (len(triangles),)
                or bool(candidate_faces.any()) != bool(requires_reference)
                or not candidate_cache_hit):
            raise AssertionError(
                f"{kind}: ambiguous-face candidate cache disagrees with classifier")
        visible = (cpu_ids >= 0) | (gpu_ids >= 0)
        mismatch = visible & (cpu_ids != gpu_ids)
        mismatch_count = int(mismatch.sum())
        if not requires_reference and mismatch_count:
            raise AssertionError(
                f"{kind}: GPU IDs differ at {mismatch_count} pixels but the material gate did not request CPU IDs")
        if kind == "separated_material_planes" and requires_reference:
            raise AssertionError("separated material planes unexpectedly require CPU reference IDs")
        if kind != "separated_material_planes" and not requires_reference:
            raise AssertionError(f"{kind}: overlapping material tie was not classified for CPU reference IDs")
        mismatched_ids = np.unique(np.r_[cpu_ids[mismatch], gpu_ids[mismatch]])
        mismatched_ids = mismatched_ids[mismatched_ids >= 0]
        mismatch_faces_outside_candidates = int(
            np.count_nonzero(~candidate_faces[mismatched_ids]))
        if mismatch_faces_outside_candidates:
            raise AssertionError(
                f"{kind}: candidate face groups missed {mismatch_faces_outside_candidates} "
                "faces participating in GPU/CPU ID mismatches")
        if kind == "many_separated_one_tie":
            candidate_fraction = float(candidate_faces.mean())
            if candidate_fraction >= 0.25:
                raise AssertionError(
                    f"one material tie marked too many faces as candidates: "
                    f"{candidate_faces.sum()}/{len(candidate_faces)}")
        else:
            candidate_fraction = float(candidate_faces.mean()) if len(candidate_faces) else 0.0

        if not depth_pass.upload_reference_id_candidates(
                cpu_ids, gpu_ids, candidate_faces):
            raise AssertionError(f"{kind}: candidate ID repair could not access R32UI")
        repair_metrics = dict(depth_pass.last_id_repair_metrics)
        repaired_framebuffer = gpu.types.GPUFrameBuffer(
            color_slots=[depth_pass.id_texture])
        with repaired_framebuffer.bind():
            encoded = np.frombuffer(repaired_framebuffer.read_color(
                0, 0, width, height, 1, 0, "UINT"), dtype=np.uint32,
                count=width * height).reshape(height, width)[::-1].copy()
        repaired_framebuffer = None
        repaired_ids = np.where(encoded == 0, -1,
                                encoded.astype(np.int64) - 1)
        if not np.array_equal(repaired_ids, cpu_ids):
            raise AssertionError(
                f"{kind}: candidate repair did not make R32UI authoritative; "
                f"metrics={repair_metrics}")
        if (mismatch_count and repair_metrics.get("strategy") != "sparse_candidate_pixels"):
            raise AssertionError(
                f"{kind}: sparse candidate repair unexpectedly used a full upload: "
                f"{repair_metrics}")
        if (repair_metrics.get("upload_bytes", 0)
                > repair_metrics.get("full_upload_bytes", 0)):
            raise AssertionError(f"{kind}: ID repair transferred more than the full map")

        fallback_metrics = None
        if mismatch_count:
            # Simulate an incomplete candidate classifier. The repair must
            # fail closed to the established full reference upload rather
            # than leave even one divergent resident ID behind.
            if not depth_pass.upload_reference_id_candidates(
                    cpu_ids, gpu_ids, np.zeros_like(candidate_faces)):
                raise AssertionError(f"{kind}: fail-closed ID repair could not access R32UI")
            fallback_metrics = dict(depth_pass.last_id_repair_metrics)
            if (fallback_metrics.get("strategy") != "full_reference_upload"
                    or fallback_metrics.get("fallback_reason")
                    != "reference_mismatch_outside_candidate_faces"):
                raise AssertionError(
                    f"{kind}: incomplete candidates did not trigger a full ID repair: "
                    f"{fallback_metrics}")
            repaired_framebuffer = gpu.types.GPUFrameBuffer(
                color_slots=[depth_pass.id_texture])
            with repaired_framebuffer.bind():
                encoded = np.frombuffer(repaired_framebuffer.read_color(
                    0, 0, width, height, 1, 0, "UINT"), dtype=np.uint32,
                    count=width * height).reshape(height, width)[::-1].copy()
            repaired_framebuffer = None
            repaired_ids = np.where(encoded == 0, -1,
                                    encoded.astype(np.int64) - 1)
            if not np.array_equal(repaired_ids, cpu_ids):
                raise AssertionError(
                    f"{kind}: full fallback did not make R32UI authoritative")
            if (depth_pass._projector is not None
                    and depth_pass.id_texture is not depth_pass._projector.id_texture):
                raise AssertionError(
                    f"{kind}: full fallback replaced the projector's resident texture alias")

        pixel_pairs = Counter((int(cpu_ids[y, x]), int(gpu_ids[y, x]))
                              for y, x in zip(*np.nonzero(mismatch)))
        exact_ids = depth_pass.resolve_exact_ids(triangles, matrix, width, height, perspective)
        if exact_ids is None or not np.array_equal(exact_ids, cpu_ids):
            changed = None if exact_ids is None else int(np.count_nonzero(exact_ids != cpu_ids))
            raise AssertionError(
                f"{kind}: exact GPU ID raster differs from CPU at {changed} pixels, "
                f"metrics={depth_pass.last_exact_id_metrics}")
        report["cases"][kind] = {
            "exact_gpu_ids": depth_pass.last_exact_id_metrics.copy(),
            "requires_cpu_reference_material_ids": bool(requires_reference),
            "candidate_face_ids": np.flatnonzero(candidate_faces).astype(int).tolist(),
            "candidate_face_count": int(candidate_faces.sum()),
            "candidate_face_fraction": candidate_fraction,
            "candidate_mask_cached_read_only": bool(candidate_cache_hit),
            "mismatch_faces_outside_candidates": mismatch_faces_outside_candidates,
            "repaired_attachment_matches_cpu_reference": True,
            "id_repair": repair_metrics,
            "fail_closed_fallback": fallback_metrics,
            "cpu_gpu_id_mismatch_pixels": mismatch_count,
            "mismatch_pairs_cpu_then_gpu": [
                {"cpu_id": pair[0], "gpu_id": pair[1], "pixels": count}
                for pair, count in sorted(pixel_pairs.items())],
            "visible_pixels_cpu": int((cpu_ids >= 0).sum()),
            "visible_pixels_gpu": int((gpu_ids >= 0).sum()),
            "max_abs_depth_error_on_common_ids": float(
                np.max(np.abs(cpu_z[(cpu_ids == gpu_ids) & (cpu_ids >= 0)]
                              - gpu_z[(cpu_ids == gpu_ids) & (cpu_ids >= 0)]),
                       initial=0.0)),
            "perspective": bool(perspective),
            "triangle_count": len(triangles),
            "projection": metrics.get("projection"),
        }

    # Exercise near-plane clipping and the reference's small/large tie order
    # at a size with partial tiles on both axes.
    sample_triangles, matrix, _ = fixture("coincident")
    sample_triangles[:, :, 2] = 0.0
    sizes = np.array([0.15, 0.8, 0.08, 0.8, 0.22, 0.04, 0.015])
    bucket_ties = sample_triangles[0] * sizes[:, None, None]
    crossing = sample_triangles.copy()
    crossing[:, 0, 2] = -1.4
    crossing[1, :, 2] -= 1e-8
    all_clipped = sample_triangles.copy()
    all_clipped[:, :, 2] = -1.4
    for name, faces in (("depth_bucket_ties", bucket_ties), ("near_clip", crossing),
                        ("empty_after_clip", all_clipped)):
        _, reference = visibility.depth_buffer(faces, matrix, 127, 91, False)
        depth_pass.render(faces, matrix, 127, 91, False)
        exact = depth_pass.resolve_exact_ids(faces, matrix, 127, 91, False)
        if not np.array_equal(exact, reference):
            raise AssertionError(f"{name}: exact GPU IDs differ from CPU after clipping/binning")
        report["cases"][name] = {"exact_gpu_ids": depth_pass.last_exact_id_metrics.copy()}

    # Exercise candidate resolution through the renderer's public generator.
    # The test fails if its material ambiguity path asks the CPU reference to
    # rasterize all faces instead of the two faces in the selected group.
    from croquis_blender.core import presets
    from croquis_blender.rendering.contracts import RenderRequest
    from croquis_blender.rendering.gpu.renderer import GpuRenderer
    from croquis_blender.scene_view import Camera

    triangles, matrix, perspective = fixture("many_separated_one_tie")
    triangles[-1, :, 2] -= 1e-8
    colours = np.arange(len(triangles), dtype=np.int64)
    tones = np.full(len(triangles), 0.5, dtype=np.float64)
    camera = Camera(np.eye(4), np.eye(4), perspective, width / height)

    class CandidateViewport:
        scene = bpy.context.scene
        geometry_key = ("material-candidate-resolution", width, height)
        material_key = ("material-candidate-resolution", width, height)
        gpu_local_complete = False
        gpu_local_instances = None
        croquis_colours = (triangles, colours, tones)

        def hlr_geometry(self):
            empty_edges = np.empty((0, 2, 3), dtype=np.float64)
            return self.croquis_colours[0], empty_edges, empty_edges, empty_edges

    viewport = CandidateViewport()
    viewport.camera = camera
    renderer = GpuRenderer(gpu_material_ids=False)
    depth_calls = []
    reference_depth_buffer = visibility.depth_buffer

    def track_reference_faces(candidate_triangles, *args, **kwargs):
        depth_calls.append(len(candidate_triangles))
        return reference_depth_buffer(candidate_triangles, *args, **kwargs)

    steps = None
    try:
        visibility.depth_buffer = track_reference_faces
        steps = renderer.render_steps(
            viewport, RenderRequest(width),
            presets.apply_preset(presets.DEFAULTS, "colour_marker"))
        if next(steps) != "depth_visibility":
            raise AssertionError("renderer did not reach depth visibility")
        if next(steps) != "geometry_preparation":
            raise AssertionError("renderer did not finish material ID preparation")
        expected_candidate_count = int(np.count_nonzero(
            renderer.preparation.material_resolution_candidates(
                colours, tones, material_key=viewport.material_key)))
        if expected_candidate_count != 2:
            raise AssertionError(
                f"separated fixture should select two faces, got {expected_candidate_count}")
        if depth_calls != [expected_candidate_count]:
            raise AssertionError(
                "material resolution rasterized a full frame of faces instead of "
                f"only candidates: calls={depth_calls}, candidates={expected_candidate_count}, "
                f"total_faces={len(triangles)}")
        candidate_resolution = dict(renderer._view.depth_metrics)
        if (candidate_resolution.get("triangle_id_repair")
                not in ("no_id_changes", "sparse_candidate_pixels")):
            raise AssertionError(
                f"candidate-only material resolution did not reach the safe path: "
                f"{candidate_resolution}")
        _, full_ids = reference_depth_buffer(triangles, matrix, width, height, perspective)
        if not np.array_equal(renderer._view.index, full_ids):
            raise AssertionError("disjoint candidate repair differs from the full CPU IDs")
        if candidate_resolution["triangle_id_repair_changed_pixels"] <= 0:
            raise AssertionError("disjoint test did not exercise a resident ID update")
        report["candidate_only_renderer_resolution"] = {
            "status": "passed",
            "total_faces": len(triangles),
            "candidate_faces": expected_candidate_count,
            "cpu_depth_buffer_face_counts": depth_calls.copy(),
            "depth_metrics": candidate_resolution,
        }
        steps.close()

        # Changing only materials can remove the ambiguity. The GPU attachment
        # and the CPU index must then both return to the native raster result.
        viewport.croquis_colours = (triangles, np.zeros_like(colours), tones)
        viewport.material_key = "material-no-tie"
        depth_calls.clear()
        steps = renderer.render_steps(viewport, RenderRequest(width),
                                      presets.apply_preset(presets.DEFAULTS, "colour_marker"))
        next(steps)
        next(steps)
        native_index = renderer._view.index
        framebuffer = gpu.types.GPUFrameBuffer(color_slots=[renderer.depth_pass.id_texture])
        with framebuffer.bind():
            encoded = np.frombuffer(framebuffer.read_color(
                0, 0, width, height, 1, 0, "UINT"), dtype=np.uint32,
                count=width * height).reshape(height, width)[::-1].copy()
        framebuffer = None
        if (depth_calls or np.array_equal(native_index, full_ids)
                or not np.array_equal(native_index, encoded.astype(np.int64) - 1)):
            raise AssertionError("material-only edit reused the repaired triangle IDs")
        steps.close()

        # A different plane in front of the ambiguity needs the full reference
        # so that candidate-only rasterization cannot paint over its winner.
        occluder = triangles[-1].copy()
        occluder[:, :2] = (occluder[:, :2] + occluder[:, :2].mean(axis=0)) / 2
        occluder[:, 2] -= 0.073
        occluded_triangles = np.concatenate((triangles, occluder[None]))
        viewport.croquis_colours = (occluded_triangles, np.append(colours, 11),
                                    np.append(tones, 0.5))
        viewport.geometry_key = viewport.material_key = "material-occluder"
        depth_calls.clear()
        steps = renderer.render_steps(viewport, RenderRequest(width),
                                      presets.apply_preset(presets.DEFAULTS, "colour_marker"))
        next(steps)
        next(steps)
        _, occluded_ids = reference_depth_buffer(occluded_triangles, matrix,
                                                 width, height, perspective)
        if (depth_calls != [len(occluded_triangles)]
                or not np.any(occluded_ids == len(occluded_triangles) - 1)
                or not np.array_equal(renderer._view.index, occluded_ids)):
            raise AssertionError(
                "overlapping noncandidate was not resolved by full CPU raster: "
                f"face_counts={depth_calls}, occluder_pixels="
                f"{np.count_nonzero(occluded_ids == len(occluded_triangles) - 1)}, "
                f"different_ids={np.count_nonzero(renderer._view.index != occluded_ids)}")
        report["candidate_overlap_full_reference"] = {
            "cpu_depth_buffer_face_counts": depth_calls.copy(),
            "occluder_pixels": int(np.count_nonzero(occluded_ids == len(triangles))),
        }
        steps.close()

        # The default renderer must resolve the same occluder on the GPU, and
        # keep the resolved view available for style-only edits.
        renderer._gpu_material_ids = True
        renderer._view = renderer._view_key = None
        depth_calls.clear()
        settings = presets.apply_preset(presets.DEFAULTS, "colour_marker")
        for _ in range(2):
            steps = renderer.render_steps(viewport, RenderRequest(width), settings)
            next(steps)
            next(steps)
            if (depth_calls or renderer._view._material_id_source != "gpu_fp64_tiles"
                    or not np.array_equal(renderer._view.index, occluded_ids)):
                raise AssertionError("default render did not resolve the occluded IDs on the GPU")
            steps.close()
        if not renderer._view.depth_metrics.get("cache_hit"):
            raise AssertionError("style render did not reuse the exact GPU IDs")
        report["default_renderer_no_cpu_raster"] = True
    finally:
        visibility.depth_buffer = reference_depth_buffer
        if steps is not None:
            steps.close()
        renderer.close()

    report.update({"status": "passed", "backend": backend,
                   "resolution": [width, height],
                   "material_ids": colours.tolist(),
                   "candidate_scope": (
                       "disjoint projected candidates, with full hybrid reference "
                       "for overlapping bounds or unsupported projections"),
                   "reference": "croquis_blender.core.visibility.depth_buffer"})
except Exception as exc:
    report["error"] = repr(exc)
    report["traceback"] = traceback.format_exc()
finally:
    if depth_pass:
        depth_pass.close()
    gc.collect()
    (out / "gpu-material-ties-smoke.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8")
    print("CROQUIS_GPU_MATERIAL_TIES_RESULT=" + json.dumps(report, sort_keys=True))

sys.exit(0 if report["status"] == "passed" else 1)
