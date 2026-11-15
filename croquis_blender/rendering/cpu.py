"""CPU adapter around the existing drawing core."""
from __future__ import annotations

import time

from ..core import presets
from ..core import drawing


class CpuRenderer:
    """The existing renderer exposed through the shared session contract."""

    backend = "cpu"

    def render(self, viewport, request, settings):
        """Return existing ``Layers`` and explicit CPU pass provenance."""
        started = time.perf_counter()
        s = presets.clean(settings)
        layers = drawing.render(
            viewport, presets.line_style(s), request.width,
            marker=presets.marker_style(s),
            composition=presets.composition(s), paper_kind=s["paper"],
            paper_image=s.get("paper_image", ""),
            transparent=request.transparent,
            opacity=s.get("opacity", 0) / 100.0)
        elapsed = (time.perf_counter() - started) * 1000.0
        return layers, {"capture": "cpu", "depth_visibility": "cpu",
                        "shade_maps": "cpu", "strokes": "cpu",
                        "composition": "cpu"}, {"total": elapsed}
