"""Live VIEW_3D viewport rendering session powered by Phase4Pipeline and BlenderSceneBridge."""

from __future__ import annotations

from pathlib import Path
import time
from typing import Any
import numpy as np

from ..passes.glsl_common import build_reversed_z_matrix
from ..passes.phase4_pipeline import Phase4FrameOutput, Phase4Pipeline
from ..rhi import DeviceCaps, GpuTelemetry, ResourcePool, ShaderLibrary, probe_device
from .blender_scene import BlenderSceneBridge


def _camera_signature(camera: Any) -> tuple[float, ...]:
    proj = np.asarray(camera.projection_matrix().m, dtype=np.float64).reshape(-1)
    view = np.asarray(camera.view_matrix().m, dtype=np.float64).reshape(-1)
    return tuple(float(x) for x in proj) + tuple(float(x) for x in view)


class NextGenViewportSession:
    """Zero-stall interactive VIEW_3D session backed by the 10-pass Phase 4 RenderGraph."""

    def __init__(
        self,
        *,
        caps: DeviceCaps | None = None,
        pool: ResourcePool | None = None,
        shaders: ShaderLibrary | None = None,
        telemetry: GpuTelemetry | None = None,
    ) -> None:
        self.caps = caps or probe_device()
        self.pool = pool or ResourcePool()
        self.shaders = shaders or ShaderLibrary()
        self.telemetry = telemetry or GpuTelemetry()
        self.pipeline = Phase4Pipeline(
            caps=self.caps,
            pool=self.pool,
            shaders=self.shaders,
            telemetry=self.telemetry,
        )
        self.scene_bridge = BlenderSceneBridge(self.pool)
        self._last_view_key: tuple[Any, ...] | None = None
        self._last_output: Phase4FrameOutput | None = None
        self._last_metrics: dict[str, Any] = {}
        self._frame_count = 0
        self._closed = False
        self._custom_paper_cache: dict[str, tuple[tuple[Any, ...], np.ndarray]] = {}

    def mark_depsgraph_dirty(self, depsgraph: Any) -> None:
        """Record incremental depsgraph updates delivered cleanly during view_update."""
        if self._closed:
            return
        updates = getattr(depsgraph, "updates", ())
        self.scene_bridge.mark_depsgraph_updates(updates)

    def _load_custom_paper(self, settings: dict[str, Any]) -> tuple[np.ndarray | None, Any]:
        if settings.get("paper") != "custom" or not settings.get("paper_image"):
            return None, None
        raw_path = str(settings["paper_image"])
        try:
            import bpy  # type: ignore

            resolved = bpy.path.abspath(raw_path)
        except Exception:
            resolved = raw_path
        p = Path(resolved)
        if not p.is_file():
            return None, None
        try:
            st = p.stat()
            tok = (str(p), int(st.st_mtime_ns), int(st.st_size))
        except OSError:
            return None, None

        cached = self._custom_paper_cache.get(str(p))
        if cached is not None and cached[0] == tok:
            return cached[1], tok

        try:
            from ... import ops

            img_255 = ops._read_image(str(p))
        except Exception:
            img_255 = None
        if img_255 is None or not img_255.size:
            return None, None
        srgb = np.ascontiguousarray(np.clip(img_255 / 255.0, 0.0, 1.0), dtype=np.float32)
        self._custom_paper_cache.clear()
        self._custom_paper_cache[str(p)] = (tok, srgb)
        return srgb, tok

    def draw_view(
        self,
        depsgraph: Any,
        scene: Any,
        *,
        camera: Any,
        width: int,
        height: int,
        settings: dict[str, Any],
        transparent: bool,
        image_aspect: float | None = None,
        viewport_aspect: float | None = None,
        image_rect: tuple[float, float, float, float] | None = None,
        shadow_map_size: int = 1024,
    ) -> tuple[Any, dict[str, Any]]:
        """Render if camera/scene/style changed and present scene-linear texture to VIEW_3D."""
        if self._closed:
            raise RuntimeError("NextGenViewportSession has been closed")

        import gpu  # type: ignore

        w = max(1, int(width))
        h = max(1, int(height))
        started = time.perf_counter()

        saved_state = (
            gpu.state.blend_get(),
            gpu.state.depth_test_get(),
            gpu.state.depth_mask_get(),
            gpu.state.viewport_get(),
        )
        rendered_new = False
        try:
            custom_rgba, custom_tok = self._load_custom_paper(settings)
            view_key = (
                _camera_signature(camera),
                w,
                h,
                int(getattr(scene, "frame_current", 0)),
                bool(transparent),
                tuple(sorted(settings.items())),
                self.scene_bridge.scene_revision,
                custom_tok,
            )

            if self._last_output is None or self.scene_bridge.is_dirty or view_key != self._last_view_key:
                self.scene_bridge.sync(depsgraph, scene)
                frame_in = self.scene_bridge.build_frame_input(
                    width=w,
                    height=h,
                    camera=camera,
                    settings=settings,
                    transparent=bool(transparent),
                    output_linear=True,
                    shadow_map_size=int(shadow_map_size),
                    custom_paper_rgba=custom_rgba,
                    custom_paper_token=custom_tok,
                )
                self._last_output = self.pipeline.render(frame_in)
                self._last_view_key = view_key
                self._frame_count += 1
                rendered_new = True

            gpu.state.viewport_set(*saved_state[3])
            self.pipeline.present(
                self._last_output,
                image_aspect=image_aspect,
                viewport_aspect=viewport_aspect,
                image_rect=image_rect,
            )
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            out = self._last_output
            metrics = {
                "backend": "nextgen_gpu",
                "rhi_backend": self.caps.backend,
                "stage": "complete",
                "scene_linear": True,
                "zero_readback": True,
                "quality": "full",
                "resolution": [w, h],
                "frame_count": self._frame_count,
                "rendered_new_frame": rendered_new,
                "passes_executed": out.passes_executed,
                "passes_culled": list(out.passes_culled),
                "paper_cache_hit": out.paper_cache_hit,
                "frame_age_ms": elapsed_ms,
                "total_cpu_ms": out.total_cpu_ms,
                "scene_stats": self.scene_bridge.stats(),
                "stale_frame_published": False,
                "discarded_stale_frames": 0,
                "published_stale_frames": 0,
            }
            self._last_metrics = metrics
            return out.final_canvas.handle, dict(metrics)
        finally:
            gpu.state.blend_set(saved_state[0])
            gpu.state.depth_test_set(saved_state[1])
            gpu.state.depth_mask_set(saved_state[2])
            gpu.state.face_culling_set("NONE")
            gpu.state.viewport_set(*saved_state[3])

    @property
    def last_output(self) -> Phase4FrameOutput | None:
        return self._last_output

    @property
    def last_metrics(self) -> dict[str, Any]:
        return dict(self._last_metrics)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._last_output = None
        self._last_view_key = None
        self._custom_paper_cache.clear()
        self.scene_bridge.close()
        self.pipeline.close()
        self.shaders.clear()
        self.pool.clear()
