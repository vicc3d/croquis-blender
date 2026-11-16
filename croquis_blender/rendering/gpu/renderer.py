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

    def __init__(self, depth_pass=None):
        self.depth_pass = depth_pass or GpuDepthPass()
        self.shadow_depth_pass = GpuDepthPass()
        self.visibility_pass = GpuVisibilityPass()
        self.paint_pass = GpuPaintPass()
        self.stroke_pass = GpuStrokePass()
        self.shadow_pass = GpuShadowPass()
        self.face_map_pass = GpuFaceMapPass()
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
        self.depth_pass.close()
        self.shadow_depth_pass.close()
        self.visibility_pass.close()
        self.paint_pass.close()
        self.stroke_pass.close()
        self.shadow_pass.close()
        self.face_map_pass.close()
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

    def render_steps(self, viewport, request: contracts.RenderRequest, settings):
        """Advance at pass boundaries; GPU calls stay on Blender's draw thread."""
        started = time.perf_counter()
        self.visibility_pass.dispatches = 0
        self.visibility_pass.upload_bytes = 0
        self.visibility_pass.readback_bytes = 0
        self.shadow_depth_metrics = []
        self.face_map_pass.last_metrics = {}
        self.watercolour_deferred = False
        self._simplified_frame_hits = 0
        self._simplified_frame_misses = 0
        line_cache_frame = {"hits": 0, "misses": 0}
        s = presets.clean(settings)
        width, height = drawing.drawing_size(viewport.camera, request.width)
        geometry_key = getattr(viewport, 'geometry_key', None)
        local_instances = (getattr(viewport, 'gpu_local_instances', None)
                           if getattr(viewport, 'gpu_local_complete', False) else None)
        def view_depth_provider(triangles, matrix, w, h, perspective):
            return self.depth_pass.render(triangles, matrix, w, h, perspective,
                                          geometry_key=geometry_key,
                                          local_instances=local_instances)
        view_key = (geometry_key, width, height, tuple(drawing.vis.clip_matrix(viewport.camera).reshape(-1)))
        reused_view = geometry_key is not None and view_key == self._view_key
        if reused_view:
            view = self._view
            view.camera, view.scene = viewport.camera, viewport.scene
            view.tris, view.colour, view.tone = viewport.croquis_colours
            view.depth_metrics = {**view.depth_metrics, 'cache_hit': True,
                                  'total_ms': 0.0, 'upload_bytes': 0, 'readback_bytes': 0}
        else:
            view = drawing.View(viewport, width, height,
                            depth_provider=view_depth_provider,
                            visibility_provider=self.visibility_pass)
            self._view, self._view_key = view, view_key
            self._construction_cache.clear()
        view_ms = (time.perf_counter() - started) * 1000.0
        yield 'depth_visibility'
        preparation_started = time.perf_counter()
        self.preparation.prepare(view.tris, geometry_key)
        exact_material_ids = self.preparation.needs_material_resolution(
            view.colour, view.tone, getattr(viewport, 'material_key', None))
        material_resolution_ms = 0.0
        if exact_material_ids and not getattr(view, '_exact_material_ids', False):
            resolved_started = time.perf_counter()
            _q_reference, view.index = drawing.vis.depth_buffer(
                view.tris, view.M, view.bw, view.bh, bool(view.camera.perspective))
            view._exact_material_ids = True
            self._construction_cache.clear()
            material_resolution_ms = (time.perf_counter() - resolved_started) * 1000
        self.shadow_pass.preparation = self.preparation
        face_tables = {}

        def face_values_provider(index, triangles, camera, light):
            result = self.preparation.face_values(index, triangles, camera, light)
            normals, plane_of = result[2], result[3]
            lit = normals @ np.asarray(light, dtype=np.float64)
            face_tables["values"] = np.where(lit > .45, 0,
                                             np.where(lit > -.05, 1, 2)).astype(np.float32)
            face_tables["planes"] = np.asarray(plane_of, dtype=np.float32)
            material_tables = getattr(viewport, "croquis_colours", None)
            if material_tables is not None and len(material_tables) >= 3:
                face_tables["colours"] = np.asarray(material_tables[1], dtype=np.float32)
                face_tables["tones"] = np.asarray(material_tables[2], dtype=np.float32)
            else:
                face_tables["colours"] = face_tables["tones"] = None
            return result
        preparation_ms = (time.perf_counter() - preparation_started) * 1000.0
        yield 'geometry_preparation'

        def fill_provider(fill_view, marker, maps, fade):
            resident_maps = None
            resident_eligible = (
                not marker.shadows and not marker.hatching
                and marker.medium == "marker" and len(fill_view.tris) > 0
                and marker_core.colour_mode(marker) != "contrast"
                and self.depth_pass.texture is not None
                and bool(face_tables.get("values") is not None)
                and not getattr(fill_view, "_exact_material_ids", False))
            if resident_eligible:
                resident_maps = self.face_map_pass.render(
                    self.depth_pass.texture, face_tables["values"], face_tables["planes"],
                    face_tables.get("colours"), face_tables.get("tones"))
            texture = self.paint_pass.render(
                maps["values"], plane=maps["plane"], angles=maps["angles"],
                jitter=maps["jitter"], colour=maps["colour"], tone=maps["tone"],
                style=marker, scale=fill_view.bh / 1000.0, fade=fade,
                medium=marker.medium, resident_maps=resident_maps)
            return texture

        def shadow_depth_provider(triangles, matrix, width, height, perspective):
            result = self.shadow_depth_pass.render(triangles, matrix, width, height, perspective,
                                                   geometry_key=geometry_key,
                                                   local_instances=local_instances)
            self.shadow_pass.shadow_texture = self.shadow_depth_pass.texture
            self.shadow_depth_metrics.append(result[2])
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

        def simplify_provider(segs, outlines, height):
            return self._simplified_for(view_key, segs, outlines, height)

        layers = yield from drawing.render_steps(
            viewport, presets.line_style(s), request.width, view=view,
            marker=presets.marker_style(s),
            composition=presets.composition(s), paper_kind=s["paper"],
            paper_image=s.get("paper_image", ""),
            transparent=request.transparent, opacity=s.get("opacity", 0) / 100.0,
            providers=drawing.RenderProviders(
                fill=fill_provider,
                shadow_depth=shadow_depth_provider,
                shadow_sample=self.shadow_pass.render,
                face_values=face_values_provider,
                paper=self.fields.paper, fade=self.fields.fade,
                line_strokes=line_strokes_provider,
                construction_strokes=construction_provider,
                simplify=simplify_provider,
                subject_mask=lambda indices, triangles: compose.subject_mask(
                    indices, triangles, normals=self.preparation.normals)))
        if geometry_key is not None and not presets.marker_style(s).hatching:
            layers.stroke_cache_key = (view_key, tuple(vars(presets.line_style(s)).items()),
                                       s['construction'], s['ground'])
        stroke_texture = self.stroke_pass.render(layers)
        layers.gpu_texture = stroke_texture
        layers.gpu_texture_scene_linear = True
        yield 'stroke_composition'
        total_ms = (time.perf_counter() - started) * 1000.0
        reference_ids = bool(getattr(view, '_exact_material_ids', False))
        resident_face_maps_used = bool(
            self.paint_pass.last_diagnostics.get("resident_map_readback_bytes") == 0
            and self.paint_pass.last_diagnostics.get("resident_map_binding_bytes", 0) > 0)
        passes = {"depth": "gpu_raster", "triangle_id_raster": "gpu_raster",
                  "triangle_id": ('cpu_reference_cached_by_view' if reference_ids else 'gpu_raster'),
                  "material_surface_resolution": ('cpu_reference_cached_by_view'
                      if reference_ids else 'gpu_triangle_id'),
                  "edge_sample_visibility": "gpu_compute",
                  "edge_clipping_runs_outlines": "cpu_legacy",
                  "face_value_plane_angle_maps": (
                      "gpu_face_value_plane_maps_cpu_angles"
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
        return layers, passes, {"depth": view.depth_metrics,
                                "view_and_capture_ms": view_ms,
                                "geometry_preparation_ms": preparation_ms,
                                "geometry_preparation_hits": self.preparation.hits,
                                "line_stroke_cache_hits": line_cache_frame["hits"],
                                "line_stroke_cache_misses": line_cache_frame["misses"],
                                "simplification_cache_hits": self._simplified_frame_hits,
                                "simplification_cache_misses": self._simplified_frame_misses,
                                "view_cache_hit": reused_view,
                                "material_surface_resolution_ms": material_resolution_ms,
                                "total_ms": total_ms,
                                "visibility_dispatches": self.visibility_pass.dispatches,
                                "visibility_upload_bytes": self.visibility_pass.upload_bytes,
                                "visibility_readback_bytes": self.visibility_pass.readback_bytes,
                                "shadow_depth_passes": list(self.shadow_depth_metrics),
                                "shadow_sampling": self.shadow_pass.last_metrics,
                                "face_maps": dict(self.face_map_pass.last_metrics),
                                "resident_face_maps_used": resident_face_maps_used,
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
