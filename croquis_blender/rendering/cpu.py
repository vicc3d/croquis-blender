"""CPU adapter around the existing drawing core."""
from __future__ import annotations

import time

import numpy as np

from ..core import presets
from ..core import drawing
from ..core import paper as paper_core
from ..core import shadow as shadow_core


class CpuRenderer:
    """The existing renderer exposed through the shared session contract."""

    backend = "cpu"

    def __init__(self):
        self._shadow_depth_key = None
        self._shadow_depth_buffer = None
        self._shadow_depth_cache_hit = False
        self._ground_caster_hull_key = None
        self._ground_caster_hull = None
        self._ground_caster_hull_cache_hit = False
        self._paper_key = None
        self._paper_sheet = None
        self._paper_cache_hit = False

    def _paper(self, kind, width, height, image=""):
        self._paper_cache_hit = False
        # Custom images can change on disk without a scene geometry update.
        # Keep those reads uncached; built-in papers are deterministic.
        if kind == "custom" and image:
            return paper_core.make(kind, width, height, image=image)
        key = (str(kind), int(width), int(height), str(image))
        if key == self._paper_key and self._paper_sheet is not None:
            self._paper_cache_hit = True
            return self._paper_sheet.copy()
        self._paper_key = key
        self._paper_sheet = paper_core.make(kind, width, height, image=image)
        return self._paper_sheet.copy()

    def _get_shadow_depth(self, geometry_key, triangles, matrix, width, height, perspective):
        self._shadow_depth_cache_hit = False
        cacheable = geometry_key is not None
        m = np.ascontiguousarray(matrix, dtype=np.float64)
        key = (geometry_key, m.shape, m.tobytes(), int(width), int(height),
               bool(perspective))
        if (cacheable and key == self._shadow_depth_key
                and self._shadow_depth_buffer is not None):
            self._shadow_depth_cache_hit = True
            return self._shadow_depth_buffer, None, {"cache_hit": True}
        depth, _index = drawing.vis.depth_buffer(
            triangles, m, width, height, perspective, include_index=False)
        if cacheable:
            self._shadow_depth_key = key
            self._shadow_depth_buffer = depth
        return depth, None, {"cache_hit": False}

    def _get_ground_caster_hull(self, geometry_key, triangles, matrix, depth,
                                light, ground, texel):
        self._ground_caster_hull_cache_hit = False
        if geometry_key is None:
            return shadow_core._ground_shadow_caster_hull(
                triangles, matrix, depth, light, ground, texel)
        key = (geometry_key, np.ascontiguousarray(matrix, dtype=np.float64).tobytes(),
               id(depth), np.asarray(light, dtype=np.float64).tobytes(),
               float(ground), float(texel))
        if key == self._ground_caster_hull_key:
            self._ground_caster_hull_cache_hit = True
            return self._ground_caster_hull
        hull = shadow_core._ground_shadow_caster_hull(
            triangles, matrix, depth, light, ground, texel)
        self._ground_caster_hull_key = key
        self._ground_caster_hull = hull
        return hull

    def close(self):
        self._shadow_depth_key = self._shadow_depth_buffer = None
        self._ground_caster_hull_key = self._ground_caster_hull = None
        self._paper_key = self._paper_sheet = None

    def render(self, viewport, request, settings):
        """Return existing ``Layers`` and explicit CPU pass provenance."""
        started = time.perf_counter()
        s = presets.clean(settings)
        self._shadow_depth_cache_hit = False
        self._ground_caster_hull_cache_hit = False
        self._paper_cache_hit = False
        geometry_key = getattr(viewport, "geometry_key", None)

        def shadow_depth_provider(triangles, matrix, width, height, perspective):
            return self._get_shadow_depth(
                geometry_key, triangles, matrix, width, height, perspective)

        def ground_caster_hull_provider(triangles, matrix, depth, light,
                                        ground, texel):
            return self._get_ground_caster_hull(
                geometry_key, triangles, matrix, depth, light, ground, texel)

        layers = drawing.render(
            viewport, presets.line_style(s), request.width,
            marker=presets.marker_style(s),
            composition=presets.composition(s), paper_kind=s["paper"],
            paper_image=s.get("paper_image", ""),
            transparent=request.transparent,
            opacity=s.get("opacity", 0) / 100.0,
            paper_provider=self._paper,
            shadow_depth_provider=shadow_depth_provider,
            ground_caster_hull_provider=ground_caster_hull_provider)
        elapsed = (time.perf_counter() - started) * 1000.0
        return layers, {"capture": "cpu", "depth_visibility": "cpu",
                        "shade_maps": "cpu", "strokes": "cpu",
                        "composition": "cpu"}, {
                            "total": elapsed,
                            "shadow_depth_cache_hit": self._shadow_depth_cache_hit,
                            "ground_caster_hull_cache_hit": self._ground_caster_hull_cache_hit,
                            "paper_cache_hit": self._paper_cache_hit,
                        }

    def render_steps(self, viewport, request, settings):
        """Expose the CPU render as one cancellable engine job.

        The current drawing core is synchronous, so cancellation can stop the
        job before calculation starts but cannot interrupt a core pass once it
        has begun. The engine can still use the same advance/complete contract
        as the hybrid renderer.
        """
        yield "cpu_reference_render"
        return self.render(viewport, request, settings)
