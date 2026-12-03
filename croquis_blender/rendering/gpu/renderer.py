"""Hybrid first GPU renderer: GPU depth/ID, shared Croquis CPU techniques."""
from __future__ import annotations

import hashlib
import time
from collections import OrderedDict

import numpy as np

from .. import contracts
from ..preparation import FrameFields, GeometryPreparation
from ...core import compose, drawing, marker as marker_core, presets, strokes
from .depth import GpuDepthPass
from .paint import GpuPaintPass
from .strokes import GpuStrokePass
from .visibility import GpuVisibilityPass
from .shadow import GpuShadowPass
from .face_maps import GpuFaceMapPass
from .face_moments import GpuFaceMomentsPass
from .fade import GpuFadePass


_SIMPLIFIED_CACHE_MAX_ENTRIES = 4
_SIMPLIFIED_CACHE_MAX_BYTES = 64 * 1024 * 1024


def _exact_array_match(left, right):
    if left is None or right is None:
        return left is right
    a, b = np.asarray(left), np.asarray(right)
    return (a.dtype == b.dtype and a.shape == b.shape
            and np.array_equal(np.ascontiguousarray(a).view(np.uint8).reshape(-1),
                               np.ascontiguousarray(b).view(np.uint8).reshape(-1)))


class GpuRenderer:
    """Use hardware raster depth and the existing CPU drawing techniques.

    The pass map is part of the return value so this hybrid can never be
    mistaken for a completed all-GPU renderer or a CPU fallback.
    """

    backend = "gpu_hybrid"

    def __init__(self, depth_pass=None, *, resident_outlines=True, gpu_material_ids=True,
                 resident_ids=True, resident_fade=True):
        self.depth_pass = depth_pass or GpuDepthPass()
        self._resident_outlines = resident_outlines
        self._gpu_material_ids = gpu_material_ids
        self._resident_ids = resident_ids
        self._resident_fade = resident_fade
        self.shadow_depth_pass = GpuDepthPass()
        self.visibility_pass = GpuVisibilityPass()
        self.paint_pass = GpuPaintPass()
        self.stroke_pass = GpuStrokePass()
        self.shadow_pass = GpuShadowPass()
        self.face_map_pass = GpuFaceMapPass()
        self.face_moments_pass = GpuFaceMomentsPass()
        self.fade_pass = GpuFadePass()
        self.shadow_depth_metrics = []
        self.preparation = GeometryPreparation()
        self.fields = FrameFields()
        self._view = self._view_key = None
        self._line_cache = OrderedDict()
        self.line_stroke_cache_hits = 0
        self.line_stroke_cache_misses = 0
        self._construction_cache = {}
        self._simplified_cache = OrderedDict()
        self._simplified_cache_bytes = 0
        self._simplified_cache_hits = 0
        self._simplified_cache_misses = 0
        self._simplified_frame_hits = 0
        self._simplified_frame_misses = 0
        self.watercolour_deferred = False

    def close(self):
        if self._view is not None:
            self._view.release_index_readback()
        self.depth_pass.close()
        self.shadow_depth_pass.close()
        self.visibility_pass.close()
        self.paint_pass.close()
        self.stroke_pass.close()
        self.shadow_pass.close()
        self.face_map_pass.close()
        self.face_moments_pass.close()
        self.fade_pass.close()
        self.shadow_depth_metrics.clear()
        self.preparation.clear()
        self.fields.clear()
        self._view = self._view_key = None
        self._line_cache.clear()
        self._construction_cache.clear()
        self._simplified_cache.clear()
        self._simplified_cache_bytes = 0

    def render(self, viewport, request: contracts.RenderRequest, settings):
        steps = self.render_steps(viewport, request, settings)
        while True:
            try:
                next(steps)
            except StopIteration as completed:
                return completed.value

    def _resolve_material_ids(self, view, candidates):
        perspective = bool(view.camera.perspective)
        gpu_fallback_reason = None
        if self._gpu_material_ids:
            rasterized = self.depth_pass.rasterize_exact_ids(
                view.tris, view.M, view.bw, view.bh, perspective)
            gpu_raster = self.depth_pass.last_exact_id_metrics
            if rasterized:
                return None, 'gpu_fp64_tiles', {
                    'strategy': 'gpu_exact_tiles', 'reference_face_count': 0,
                    'changed_pixels': None,
                    'upload_bytes': gpu_raster['upload_bytes'],
                    'gpu_raster': dict(gpu_raster),
                }
            gpu_fallback_reason = gpu_raster.get('fallback_reason')

        native_ids = np.asarray(view.index, dtype=np.int64)
        isolated = None
        if self.depth_pass.id_texture is not None:
            isolated = drawing.vis.disjoint_depth_candidates(view.tris, view.M, native_ids, candidates)
        if isolated is not None:
            selected, gpu_candidates = isolated
            _, candidate_index = drawing.vis.depth_buffer(
                view.tris[selected], view.M, view.bw, view.bh, perspective)
            cpu_candidates = candidate_index >= 0
            if np.any(cpu_candidates & (native_ids >= 0) & ~gpu_candidates):
                isolated = None
            else:
                index = native_ids.copy()
                index[gpu_candidates] = -1
                index[cpu_candidates] = selected[candidate_index[cpu_candidates]]
        if isolated is None:
            _, index = drawing.vis.depth_buffer(view.tris, view.M, view.bw, view.bh, perspective)

        if self.depth_pass.upload_reference_id_candidates(index, native_ids, candidates):
            metrics = dict(self.depth_pass.last_id_repair_metrics)
        else:
            metrics = {'strategy': 'cpu_reference_only_no_r32ui',
                       'fallback_reason': 'resident_id_texture_unavailable'}
        metrics['reference_face_count'] = len(view.tris) if isolated is None else len(selected)
        metrics['gpu_fallback_reason'] = gpu_fallback_reason
        return index, 'cpu_reference', metrics

    def render_steps(self, viewport, request: contracts.RenderRequest, settings):
        """Advance at pass boundaries; GPU calls stay on Blender's draw thread."""
        started = time.perf_counter()
        self.visibility_pass.dispatches = 0
        self.visibility_pass.upload_bytes = 0
        self.visibility_pass.readback_bytes = 0
        self.visibility_pass.run_dispatches = 0
        self.visibility_pass.run_upload_bytes = 0
        self.visibility_pass.run_readback_bytes = 0
        self.visibility_pass.run_uncompacted_readback_bytes = 0
        self.visibility_pass.run_compact_records = 0
        self.visibility_pass.run_sample_count = 0
        self.visibility_pass.run_fallbacks = 0
        self.visibility_pass.run_last_ms = 0.0
        self.visibility_pass.run_total_ms = 0.0
        self.visibility_pass.run_edge_dispatches = 0
        self.visibility_pass.run_edge_upload_bytes = 0
        self.visibility_pass.run_depth_upload_bytes = 0
        self.visibility_pass.run_full_sample_upload_bytes = 0
        self.visibility_pass.last_outline_metrics = {}
        self.visibility_pass.last_construction_metrics = {}
        self.shadow_depth_metrics = []
        self.face_map_pass.last_metrics = {}
        self.face_moments_pass.last_metrics = {}
        self.fade_pass.last_metrics = {}
        angle_reduction_metrics = {}
        self.watercolour_deferred = False
        self._simplified_frame_hits = 0
        self._simplified_frame_misses = 0
        line_cache_frame = {"hits": 0, "misses": 0}
        s = presets.clean(settings)
        marker_style = presets.marker_style(s)
        width, height = drawing.drawing_size(viewport.camera, request.width)
        geometry_key = getattr(viewport, 'geometry_key', None)
        material_key = getattr(viewport, 'material_key', None)
        local_instances = (getattr(viewport, 'gpu_local_instances', None)
                           if getattr(viewport, 'gpu_local_complete', False) else None)
        def view_depth_provider(triangles, matrix, w, h, perspective):
            result = self.depth_pass.render(triangles, matrix, w, h, perspective,
                                            geometry_key=geometry_key,
                                            local_instances=local_instances,
                                            readback=not (self._resident_outlines and self._resident_ids),
                                            readback_depth=not self._resident_outlines)
            self.visibility_pass.depth_texture = self.depth_pass.texture
            self.visibility_pass.depth_id_texture = self.depth_pass.id_texture
            return result
        view_key = (geometry_key, width, height, tuple(drawing.vis.clip_matrix(viewport.camera).reshape(-1)))
        reused_view = geometry_key is not None and view_key == self._view_key
        if (reused_view and getattr(self._view, '_exact_material_ids', False)
                and (material_key is None or material_key != self._view._resolved_material_key)):
            reused_view = False
        if reused_view:
            view = self._view
            view.camera, view.scene = viewport.camera, viewport.scene
            view.tris, view.colour, view.tone = viewport.croquis_colours
            view.depth_metrics = {**view.depth_metrics, 'cache_hit': True,
                                  'total_ms': 0.0, 'upload_bytes': 0, 'readback_bytes': 0,
                                  'depth_readback_bytes': 0, 'depth_fallback_readback': False,
                                  'native_id_readback_bytes': 0, 'id_readback_ms': 0.0,
                                  'triangle_id_repair_upload_bytes': 0,
                                  'triangle_id_repair_readback_bytes': 0}
        else:
            if self._view is not None:
                self._view.release_index_readback()
            self._view = self._view_key = None
            view = drawing.View(viewport, width, height,
                            depth_provider=view_depth_provider,
                            visibility_provider=self.visibility_pass,
                            depth_readback=(self.depth_pass.read_depth if self._resident_outlines else None),
                            index_readback=self.depth_pass.read_ids)
            self._view, self._view_key = view, view_key
            self._construction_cache.clear()
        view_ms = (time.perf_counter() - started) * 1000.0
        yield 'depth_visibility'
        preparation_started = time.perf_counter()
        self.preparation.prepare(view.tris, geometry_key)
        exact_material_ids = self.preparation.needs_material_resolution(
            view.colour, view.tone, material_key)
        material_resolution_ms = 0.0
        material_id_repair_upload_bytes = 0
        material_id_repair_metrics = {
            'strategy': 'not_required', 'changed_pixels': 0,
            'candidate_pixels': 0, 'upload_bytes': 0,
            'full_upload_bytes': 0, 'fallback_reason': None,
            'candidate_face_count': 0, 'candidate_face_fraction': 0.0,
        }
        candidate_faces = self.preparation.material_resolution_candidates(
            view.colour, view.tone, material_key)
        candidate_face_count = int(candidate_faces.sum())
        candidate_face_fraction = (candidate_face_count / len(candidate_faces)
                                   if len(candidate_faces) else 0.0)
        if exact_material_ids:
            material_id_repair_metrics.update({
                'candidate_face_count': candidate_face_count,
                'candidate_face_fraction': float(candidate_face_fraction),
            })
            if getattr(view, '_exact_material_ids', False):
                material_id_repair_metrics.update({
                    'strategy': ('cached_gpu_exact_ids' if view._material_id_source == 'gpu_fp64_tiles'
                                 else 'cached_reference_ids'),
                })
            else:
                resolved_started = time.perf_counter()
                index, source, metrics = self._resolve_material_ids(view, candidate_faces)
                self.visibility_pass.depth_id_texture = self.depth_pass.id_texture
                material_id_repair_metrics.update(metrics)
                material_id_repair_upload_bytes = material_id_repair_metrics['upload_bytes']
                view.depth_metrics = {
                    **view.depth_metrics,
                    'triangle_id_repair_upload_bytes': material_id_repair_upload_bytes,
                    'triangle_id_repair_readback_bytes': metrics.get('readback_bytes', 0),
                    'triangle_id_repair': metrics['strategy'],
                    'triangle_id_reference_face_count': metrics['reference_face_count'],
                    'triangle_id_repair_changed_pixels': material_id_repair_metrics['changed_pixels'],
                    'triangle_id_repair_candidate_pixels': material_id_repair_metrics['candidate_pixels'],
                    'triangle_id_repair_fallback_reason': material_id_repair_metrics['fallback_reason'],
                }
                view.index = index
                if index is None and not self._resident_ids:
                    view.index = self.depth_pass.read_ids(view.depth_metrics)
                view._exact_material_ids = True
                view._material_id_source = source
                view._resolved_material_key = material_key
                self._construction_cache.clear()
                material_resolution_ms = (
                    time.perf_counter() - resolved_started) * 1000
        defer_face_maps = (
            marker_style.enabled and not marker_style.hatching
            and marker_style.medium in ("marker", "watercolour")
            and self.depth_pass.id_texture is not None)
        self.shadow_pass.preparation = self.preparation
        face_tables = {}

        def face_tables_provider(triangles, camera, light):
            face_values, normals, plane_of = self.preparation.face_tables(triangles, camera, light)
            face_tables["values"] = np.asarray(face_values, dtype=np.float32)
            face_tables["planes"] = np.asarray(plane_of, dtype=np.float32)
            material_tables = getattr(viewport, "croquis_colours", None)
            if material_tables is not None and len(material_tables) >= 3:
                face_tables["colours"] = np.asarray(material_tables[1], dtype=np.float32)
                face_tables["tones"] = np.asarray(material_tables[2], dtype=np.float32)
            else:
                face_tables["colours"] = face_tables["tones"] = None
            return normals, plane_of

        def long_axis_angles_provider(angle_view, plane_of, angles):
            id_texture = self.depth_pass.id_texture
            if defer_face_maps and id_texture is not None:
                moments = self.face_moments_pass.render(
                    id_texture, plane_of, len(angles))
                angle_reduction_metrics.update(self.face_moments_pass.last_metrics)
                angle_reduction_metrics["backend"] = "gpu_integer_moments"
                return marker_core.long_axis_angles_from_moments(moments, angles)
            angle_reduction_metrics.update({
                "backend": "cpu_reference", "dispatches": 0,
                "pixel_id_upload_bytes": 0, "cpu_fallback": True})
            return marker_core.long_axis_angles_from_face_ids(
                angle_view.index, plane_of, angles)
        preparation_ms = (time.perf_counter() - preparation_started) * 1000.0
        yield 'geometry_preparation'

        def fill_fade_provider(fill_view, scale):
            fade_key = (view_key, material_key) if geometry_key is not None and material_key is not None else None
            return self.fade_pass.render(self.depth_pass.id_texture, fill_view.tris,
                                         self.preparation.normals, scale, geometry_key, fade_key)

        def fill_provider(fill_view, marker, maps, fade, *, resident_fade=None):
            resident_maps = None
            resident_marker_ids = None
            if defer_face_maps:
                face_planes = np.asarray(face_tables["planes"], dtype=np.float32)
                resident_maps = self.face_map_pass.render(
                    self.depth_pass.id_texture, face_tables["values"], face_planes,
                    face_tables.get("colours"), face_tables.get("tones"),
                    shadow_flags=maps.get("resident_shadow_flags"),
                    ground_plane_id=(int(face_planes.max()) + 1
                                     if maps.get("resident_shadow_flags") is not None
                                     else -1))
                if marker.medium == "watercolour" and marker_core.colour_mode(marker) == "colour":
                    colours = fill_view.colour
                    if colours is not None:
                        resident_marker_ids = np.unique(colours[colours >= 0])
            texture = self.paint_pass.render(
                maps["values"], plane=maps["plane"], angles=maps["angles"],
                jitter=maps["jitter"], colour=maps["colour"], tone=maps["tone"],
                style=marker, scale=fill_view.bh / 1000.0, fade=fade,
                medium=marker.medium, resident_maps=resident_maps,
                resident_colour_available=face_tables.get("colours") is not None,
                resident_tone_available=face_tables.get("tones") is not None,
                resident_marker_ids=resident_marker_ids, resident_fade=resident_fade)
            return texture

        def shadow_depth_provider(triangles, matrix, width, height, perspective):
            result = self.shadow_depth_pass.render(triangles, matrix, width, height, perspective,
                                                   geometry_key=geometry_key,
                                                   local_instances=local_instances,
                                                   readback=False)
            self.shadow_pass.shadow_texture = self.shadow_depth_pass.texture
            self.shadow_pass.shadow_id_texture = self.shadow_depth_pass.id_texture
            self.shadow_depth_metrics.append(result[2])
            return result

        def shadow_sample_provider(shadow_view, normals, light, pack):
            result = self.shadow_pass.render(
                shadow_view, normals, light, pack,
                view_id_texture=(self.depth_pass.id_texture if defer_face_maps else None),
                return_texture=defer_face_maps)
            if defer_face_maps:
                return {"resident_shadow_flags": result}
            return result

        def line_strokes_provider(segs, kinds, style, height, weight):
            def array_input(value):
                if value is None:
                    return None, ("none", type(None)), None
                array = np.asarray(value)
                contiguous = np.ascontiguousarray(array)
                meta = ("array", type(value), array.dtype.str, array.shape)
                return array, contiguous, meta

            segs_array, segs_bytes, segs_meta = array_input(segs)
            kinds_array, kinds_bytes, kinds_meta = array_input(kinds)
            weight_array, weight_bytes, weight_meta = array_input(weight)
            digest = hashlib.blake2b(digest_size=32)
            for meta, array in ((segs_meta, segs_bytes),
                                (kinds_meta, kinds_bytes),
                                (weight_meta, weight_bytes)):
                digest.update(repr(meta).encode("utf-8"))
                if array is not None:
                    digest.update(memoryview(array).cast("B"))
            style_key = tuple(vars(style).items())
            key = (digest.digest(), segs_meta, kinds_meta, weight_meta,
                   style_key, height)
            entry = self._line_cache.get(key)
            if entry is not None:
                # The digest only narrows the lookup. Compare exact bytes too,
                # including for array-valued weights.
                cached_segs, cached_kinds, cached_weight, cached_strokes = entry

                def exact_array_match(cached, current):
                    if cached is None or current is None:
                        return cached is current
                    return (cached.dtype == current.dtype
                            and cached.shape == current.shape
                            and np.array_equal(cached.view(np.uint8).reshape(-1),
                                               current.view(np.uint8).reshape(-1)))

                if (exact_array_match(cached_segs, segs_array)
                        and exact_array_match(cached_kinds, kinds_array)
                        and exact_array_match(cached_weight, weight_array)):
                    line_cache_frame["hits"] += 1
                    self.line_stroke_cache_hits += 1
                    self._line_cache.move_to_end(key)
                    return cached_strokes
            line_cache_frame["misses"] += 1
            self.line_stroke_cache_misses += 1
            generated = strokes.strokes_for(segs, kinds, style, height, weight)
            snapshots = tuple(
                None if array is None else np.array(array, copy=True, order="C")
                for array in (segs_array, kinds_array, weight_array))
            self._line_cache[key] = (*snapshots, generated)
            if len(self._line_cache) > 2:
                self._line_cache.popitem(last=False)
            return generated

        def construction_provider(segs, height, width, hand, **kwargs):
            key = (height, width, hand)
            if key not in self._construction_cache:
                self._construction_cache = {key: compose.construction_strokes(segs, height, width, hand, **kwargs)}
            return self._construction_cache[key]

        def construction_view_provider(construction_view, height, width, hand):
            key = (height, width, hand)
            if key in self._construction_cache:
                return self._construction_cache[key]

            def first_hit_provider(points, offsets):
                return self.visibility_pass.first_occupied_samples(
                    self.depth_pass.id_texture, points, offsets)

            generated = compose.construction_strokes(
                construction_view.segs, height, width, hand,
                to_buffer=construction_view.scale, first_hit_provider=first_hit_provider)
            if generated is None:
                self.visibility_pass.last_construction_metrics.setdefault(
                    "cpu_fallback", True)
                generated = construction_provider(
                    construction_view.segs, height, width, hand,
                    index=construction_view.index, to_buffer=construction_view.scale)
            else:
                self.visibility_pass.last_construction_metrics["cpu_fallback"] = False
                self.visibility_pass.last_construction_metrics[
                    "camera_id_readback_bytes"] = 0
            self._construction_cache[key] = generated
            return generated

        def simplify_provider(segs, outlines, height):
            return self._simplified_for(view_key, segs, outlines, height)

        layers = yield from drawing.render_steps(
            viewport, presets.line_style(s), request.width, view=view,
            marker=marker_style,
            composition=presets.composition(s), paper_kind=s["paper"],
            paper_image=s.get("paper_image", ""),
            transparent=request.transparent, opacity=s.get("opacity", 0) / 100.0,
            providers=drawing.RenderProviders(
                fill=fill_provider,
                shadow_depth=shadow_depth_provider,
                shadow_sample=shadow_sample_provider,
                face_values=self.preparation.face_values,
                face_tables=face_tables_provider if defer_face_maps else None,
                fill_fade=fill_fade_provider if self._resident_fade else None,
                long_axis_angles=long_axis_angles_provider,
                paper=self.fields.paper, fade=self.fields.fade,
                line_strokes=line_strokes_provider,
                construction_strokes=construction_provider,
                construction_for_view=construction_view_provider,
                simplify=simplify_provider,
                subject_mask=lambda indices, triangles: compose.subject_mask(
                    indices, triangles, normals=self.preparation.normals)))
        if geometry_key is not None and not marker_style.hatching:
            layers.stroke_cache_key = (view_key, tuple(vars(presets.line_style(s)).items()),
                                       s['construction'], s['ground'])
        stroke_texture = self.stroke_pass.render(layers)
        layers.gpu_texture = stroke_texture
        layers.gpu_texture_scene_linear = True
        yield 'stroke_composition'
        total_ms = (time.perf_counter() - started) * 1000.0
        material_id_source = getattr(view, '_material_id_source', None)
        reference_ids = material_id_source == 'cpu_reference'
        triangle_id_path = {
            'gpu_fp64_tiles': 'gpu_fp64_tiles_r32ui',
            'cpu_reference': 'cpu_reference_cached_by_view_uploaded_to_r32ui',
        }.get(material_id_source, 'gpu_raster')
        resident_face_maps_used = bool(
            self.paint_pass.last_diagnostics.get("resident_map_readback_bytes") == 0
            and self.paint_pass.last_diagnostics.get("resident_map_binding_bytes", 0) > 0)
        outline_metrics = self.visibility_pass.last_outline_metrics
        outline_path = "cpu_legacy"
        if outline_metrics.get("segments"):
            outline_path = "gpu_compute"
        elif reused_view and view.zbuf is None:
            outline_path = "cached_by_view"
        passes = {"depth": "gpu_raster", "triangle_id_raster": "gpu_raster",
                  "triangle_id": triangle_id_path,
                  "material_surface_resolution": material_id_source or 'gpu_triangle_id',
                  "edge_sample_visibility": "gpu_compute",
                  "edge_clipping_and_merge": "cpu_legacy",
                  "outline_classification": outline_path,
                  "face_value_plane_angle_maps": (
                      "gpu_resident_face_value_colour_tone_cpu_plane_angles"
                      if resident_face_maps_used else "cpu_legacy"),
                  "shadow_depth_map": ("gpu_raster"
                                       if self.shadow_depth_metrics else "cpu_legacy"),
                  "shadow_classification_and_settling": "gpu_compute",
                  "shadows": ("gpu_raster_depth_gpu_shadow_sampling"
                              if self.shadow_depth_metrics else "cpu_legacy"),
                  "hatching": "cpu_legacy",
                  "stroke_generation": "cpu_legacy", "polygon_raster": "gpu_compute",
                  "base_composition": ("gpu_compute" if getattr(layers, "gpu_fill_texture", None)
                                        is not None else "cpu_legacy"),
                  "marker_fill": (self.paint_pass.last_diagnostics.get("passes", {})
                                  if getattr(layers, "gpu_fill_texture", None) is not None
                                  else ("cpu_legacy_watercolour_deferred"
                                        if self.watercolour_deferred else "cpu_legacy")),
                  "stroke_coverage_composition": "gpu_compute"}
        depth_metrics = dict(view.depth_metrics)
        exact_id_readback = depth_metrics.get('triangle_id_repair_readback_bytes', 0)
        material_id_repair_metrics['readback_bytes'] = exact_id_readback
        camera_id_readback = depth_metrics.get('native_id_readback_bytes', 0) + exact_id_readback
        fade_metrics = dict(self.fade_pass.last_metrics)
        if getattr(layers, "gpu_fill_texture", None) is not None:
            fade_metrics["pixel_upload_bytes"] = self.paint_pass.last_diagnostics["fade_upload_bytes"]
        return layers, passes, {"depth": depth_metrics,
                                "camera_id_readback_bytes": camera_id_readback,
                                "fade": fade_metrics,
                                "view_and_capture_ms": view_ms,
                                "geometry_preparation_ms": preparation_ms,
                                "geometry_preparation_hits": self.preparation.hits,
                                "line_stroke_cache_hits": line_cache_frame["hits"],
                                "line_stroke_cache_misses": line_cache_frame["misses"],
                                "simplification_cache_hits": self._simplified_frame_hits,
                                "simplification_cache_misses": self._simplified_frame_misses,
                                "view_cache_hit": reused_view,
                                "material_surface_resolution_ms": material_resolution_ms,
                                "material_id_repair_upload_bytes": int(
                                    material_id_repair_upload_bytes),
                                "material_id_repair": material_id_repair_metrics,
                                "total_ms": total_ms,
                                "visibility_dispatches": self.visibility_pass.dispatches,
                                "visibility_upload_bytes": self.visibility_pass.upload_bytes,
                                "visibility_readback_bytes": self.visibility_pass.readback_bytes,
                                "outline_classification": dict(outline_metrics),
                                "construction_visibility": dict(
                                    self.visibility_pass.last_construction_metrics),
                                "visible_runs": {
                                    "dispatches": self.visibility_pass.run_dispatches,
                                    "samples": self.visibility_pass.run_sample_count,
                                    "compact_records": self.visibility_pass.run_compact_records,
                                    "upload_bytes": self.visibility_pass.run_upload_bytes,
                                    "readback_bytes": self.visibility_pass.run_readback_bytes,
                                    "uncompacted_readback_bytes":
                                        self.visibility_pass.run_uncompacted_readback_bytes,
                                    "edge_dispatches": self.visibility_pass.run_edge_dispatches,
                                    "edge_upload_bytes": self.visibility_pass.run_edge_upload_bytes,
                                    "depth_upload_bytes": self.visibility_pass.run_depth_upload_bytes,
                                    "legacy_full_sample_upload_bytes":
                                        self.visibility_pass.run_full_sample_upload_bytes,
                                    "fallbacks": self.visibility_pass.run_fallbacks,
                                    "last_ms": self.visibility_pass.run_last_ms,
                                    "total_ms": self.visibility_pass.run_total_ms,
                                },
                                "shadow_depth_passes": list(self.shadow_depth_metrics),
                                "shadow_sampling": self.shadow_pass.last_metrics,
                                "face_maps": dict(self.face_map_pass.last_metrics),
                                "long_axis_reduction": dict(angle_reduction_metrics),
                                "resident_face_maps_used": resident_face_maps_used,
                                "cpu_face_maps_deferred": bool(
                                    defer_face_maps and resident_face_maps_used),
                                "watercolour_deferred": self.watercolour_deferred,
                                "stroke_rasterization": self.stroke_pass.last_metrics,
                                "cpu_fallback": False,
                                "cpu_image_fallback": False,
                                "cpu_reference_material_ids": reference_ids,
                                "gpu_depth_with_cpu_legacy_techniques": True}

    def _simplified_for(self, key, segs, outlines, height):
        """Reuse exact line simplification results across recurring view states."""
        segments = np.asarray(segs)
        outline_values = None if outlines is None else np.asarray(outlines)
        cache_key = (key, int(height))
        cached = self._simplified_cache.get(cache_key)
        if cached is not None:
            old_segments, old_outlines, result, size = cached
            if (_exact_array_match(old_segments, segments)
                    and _exact_array_match(old_outlines, outline_values)):
                self._simplified_cache.move_to_end(cache_key)
                self._simplified_cache_hits += 1
                self._simplified_frame_hits += 1
                return result
            self._simplified_cache.pop(cache_key)
            self._simplified_cache_bytes -= size

        self._simplified_cache_misses += 1
        self._simplified_frame_misses += 1
        result = strokes.simplify(segments, outline_values, height)
        old_segments = np.array(segments, copy=True, order="C")
        old_outlines = (None if outline_values is None
                        else np.array(outline_values, copy=True, order="C"))
        size = sum(array.nbytes for array in (old_segments, old_outlines, *result)
                   if array is not None)
        if size <= _SIMPLIFIED_CACHE_MAX_BYTES:
            self._simplified_cache[cache_key] = (
                old_segments, old_outlines, result, size)
            self._simplified_cache_bytes += size
            while (len(self._simplified_cache) > _SIMPLIFIED_CACHE_MAX_ENTRIES
                   or self._simplified_cache_bytes > _SIMPLIFIED_CACHE_MAX_BYTES):
                _old_key, (_old_segments, _old_outlines, _old_result, old_size) = (
                    self._simplified_cache.popitem(last=False))
                self._simplified_cache_bytes -= old_size
        return result
