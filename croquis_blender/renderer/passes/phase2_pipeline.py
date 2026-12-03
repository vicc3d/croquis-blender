"""End-to-end Phase 2 RenderGraph orchestrating G-Buffer, Hi-Z, Shadows, and Regional Shading."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Sequence
import numpy as np

from ..render_graph import GraphExecutor, RenderGraph
from ..rhi import (
    DeviceCaps,
    GpuTelemetry,
    PooledBuffer,
    PooledTexture,
    ResourcePool,
    ShaderLibrary,
    TextureDesc,
    probe_device,
)
from .gbuffer import GBufferDrawGroup, GBufferOutputs, GBufferPass
from .glsl_common import (
    build_reversed_z_matrix,
    compute_hiz_mip_sizes,
    compute_light_direction,
    compute_light_matrix,
    compute_wall_floor_angles,
)
from .hiz import HiZPass, HiZPyramid
from .regional_shading import (
    RegionalShadingOutputs,
    RegionalShadingPass,
    RegionalStyleParams,
)
from .shadow import ShadeEvalOutputs, ShadeEvalPass, ShadowMapOutputs, ShadowMapPass


@dataclass
class Phase2FrameInput:
    """Scene and camera frame inputs consumed by Phase2Pipeline."""

    width: int
    height: int
    view_proj_gl: np.ndarray
    cam_pos: tuple[float, float, float]
    cam_target: tuple[float, float, float]
    cam_forward: tuple[float, float, float]
    cam_up: tuple[float, float, float]
    perspective: bool
    model_aabb_min: tuple[float, float, float]
    model_aabb_max: tuple[float, float, float]
    tlas_buffer: PooledBuffer | None
    material_buffer: PooledBuffer | None
    draw_groups: Sequence[GBufferDrawGroup]
    style: RegionalStyleParams
    sun_dir: tuple[float, float, float] | None = None
    ground_z: float = 0.0
    ground_reach: float = 4.0
    shadow_map_size: int = 1024


@dataclass
class Phase2FrameOutput:
    """Resident GPU outputs produced by one Phase 2 frame."""

    width: int
    height: int
    gbuffer: GBufferOutputs
    hiz: HiZPyramid
    shadow_map: ShadowMapOutputs | None
    shade: ShadeEvalOutputs
    regional: RegionalShadingOutputs
    passes_executed: int
    passes_culled: tuple[str, ...]
    total_cpu_ms: float


class Phase2Pipeline:
    """Orchestrates Phase 2 GPU passes via RenderGraph and ResourcePool without hot-path readbacks."""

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
        self.executor = GraphExecutor(
            caps=self.caps,
            pool=self.pool,
            shaders=self.shaders,
            telemetry=self.telemetry,
        )
        self.gbuffer_pass = GBufferPass(self.shaders, self.caps)
        self.hiz_pass = HiZPass(self.shaders, self.caps)
        self.shadow_map_pass = ShadowMapPass(self.shaders, self.caps)
        self.shade_eval_pass = ShadeEvalPass(self.shaders, self.caps)
        self.regional_pass = RegionalShadingPass(self.shaders, self.caps)

        self._persistent_key: tuple[int, int, int] | None = None
        self._persistent_targets: dict[str, Any] = {}
        self._dummy_shadow_r32f: PooledTexture | None = None

    def _release_persistent_targets(self) -> None:
        for val in self._persistent_targets.values():
            if isinstance(val, (tuple, list)):
                for t in val:
                    self.pool.release_texture(t)
            elif isinstance(val, PooledTexture):
                self.pool.release_texture(val)
        self._persistent_targets.clear()
        self._persistent_key = None

    def _ensure_persistent_targets(self, w: int, h: int, shadow_size: int) -> dict[str, Any]:
        key = (w, h, shadow_size)
        if self._persistent_key == key and self._persistent_targets:
            return self._persistent_targets

        self._release_persistent_targets()
        t = {
            "gbuf_depth_hw": self.pool.acquire_texture(TextureDesc(w, h, "DEPTH_COMPONENT32F", label="p2_gbuf_dhw"), persistent=True),
            "gbuf_depth_r32f": self.pool.acquire_texture(TextureDesc(w, h, "R32F", label="p2_gbuf_df"), persistent=True),
            "gbuf_face_id": self.pool.acquire_texture(TextureDesc(w, h, "R32UI", label="p2_gbuf_fid"), persistent=True),
            "gbuf_packed": self.pool.acquire_texture(TextureDesc(w, h, "RGBA32UI", label="p2_gbuf_pk"), persistent=True),
            "hiz_mips": tuple(
                self.pool.acquire_texture(TextureDesc(mw, mh, "RG32F", label=f"p2_hiz_{i}"), persistent=True)
                for i, (mw, mh) in enumerate(compute_hiz_mip_sizes(w, h))
            ),
            "shadow_hw": self.pool.acquire_texture(TextureDesc(shadow_size, shadow_size, "DEPTH_COMPONENT32F", label="p2_shw"), persistent=True),
            "shadow_r32f": self.pool.acquire_texture(TextureDesc(shadow_size, shadow_size, "R32F", label="p2_sdf"), persistent=True),
            "shade_packed": self.pool.acquire_texture(TextureDesc(w, h, "R32UI", label="p2_sh_pk"), persistent=True),
            "shade_aux": self.pool.acquire_texture(TextureDesc(w, h, "RGBA32UI", label="p2_sh_aux"), persistent=True),
            "fill_canvas": self.pool.acquire_texture(TextureDesc(w, h, "RGBA16F", label="p2_fill"), persistent=True),
        }
        if self._dummy_shadow_r32f is None:
            self._dummy_shadow_r32f = self.pool.acquire_texture(TextureDesc(1, 1, "R32F", label="p2_sh_dummy"), persistent=True)
        self._persistent_targets = t
        self._persistent_key = key
        return t

    def build_graph(self, frame: Phase2FrameInput) -> tuple[RenderGraph, dict[str, Any]]:
        """Construct declarative RenderGraph for one Phase 2 frame (testable headlessly)."""
        w, h = int(frame.width), int(frame.height)
        tw, th = max(1, (w + 15) // 16), max(1, (h + 15) // 16)
        targets = self._ensure_persistent_targets(w, h, int(frame.shadow_map_size))

        vp_rev = build_reversed_z_matrix(frame.view_proj_gl)
        inv_vp_rev = np.linalg.inv(vp_rev.astype(np.float64)).astype(np.float32)
        light_dir = compute_light_direction(
            frame.cam_forward,
            frame.cam_up,
            kind=frame.style.light,
            sun_dir=frame.sun_dir,
        )
        light_vp_rev, texel_size = compute_light_matrix(
            frame.model_aabb_min,
            frame.model_aabb_max,
            light_dir,
            map_size=frame.shadow_map_size,
        )
        wall_angle, floor_angle = compute_wall_floor_angles(
            frame.view_proj_gl,
            frame.cam_target,
            w,
            h,
        )
        bmin = np.asarray(frame.model_aabb_min, dtype=np.float64)
        bmax = np.asarray(frame.model_aabb_max, dtype=np.float64)
        center_xy = (float(0.5 * (bmin[0] + bmax[0])), float(0.5 * (bmin[1] + bmax[1])))
        model_extent = max(float(np.linalg.norm(bmax - bmin)), 1e-4)
        ground_reach = float(frame.ground_reach * model_extent)

        gbuf_out = GBufferOutputs(
            w,
            h,
            targets["gbuf_depth_hw"],
            targets["gbuf_depth_r32f"],
            targets["gbuf_face_id"],
            targets["gbuf_packed"],
        )
        shadow_out = ShadowMapOutputs(
            frame.shadow_map_size,
            targets["shadow_hw"],
            targets["shadow_r32f"],
        )
        shade_out = ShadeEvalOutputs(
            w,
            h,
            targets["shade_packed"],
            targets["shade_aux"],
        )

        graph = RenderGraph()
        h_gbuf_depth = graph.import_texture("gbuf_depth_r32f", targets["gbuf_depth_r32f"].desc, targets["gbuf_depth_r32f"], is_output=False)
        h_gbuf_packed = graph.import_texture("gbuf_packed", targets["gbuf_packed"].desc, targets["gbuf_packed"], is_output=False)
        h_hiz_top = graph.import_texture("hiz_top", targets["hiz_mips"][-1].desc, targets["hiz_mips"][-1], is_output=True)
        h_shadow_depth = graph.import_texture("shadow_r32f", targets["shadow_r32f"].desc, targets["shadow_r32f"], is_output=False)
        h_shade_pk = graph.import_texture("shade_packed", targets["shade_packed"].desc, targets["shade_packed"], is_output=False)
        h_fill = graph.import_texture("fill_canvas", targets["fill_canvas"].desc, targets["fill_canvas"], is_output=True)

        # Transients managed by ResourcePool aliasing
        h_tile_raw = graph.create_texture("tile_raw", TextureDesc(tw, th, "R32UI", label="p2_tile_raw"))
        h_tile_dil = graph.create_texture("tile_dil", TextureDesc(tw, th, "R32UI", label="p2_tile_dil"))
        h_mask_a = graph.create_texture("mask_a", TextureDesc(w, h, "RGBA16F", label="p2_mask_a"))
        h_mask_b = graph.create_texture("mask_b", TextureDesc(w, h, "RGBA16F", label="p2_mask_b"))
        h_blur_tmp = graph.create_texture("blur_tmp", TextureDesc(w, h, "RGBA16F", label="p2_blur_tmp"))
        h_blur_a = graph.create_texture("blur_a", TextureDesc(w, h, "RGBA16F", label="p2_blur_a"))
        h_blur_b = graph.create_texture("blur_b", TextureDesc(w, h, "RGBA16F", label="p2_blur_b"))
        h_blur_wide_a = graph.create_texture("blur_wide_a", TextureDesc(w, h, "RGBA16F", label="p2_blur_wide"))
        h_blur_inner_a = graph.create_texture("blur_inner_a", TextureDesc(w, h, "RGBA16F", label="p2_blur_inner"))

        cam_arg = frame.cam_pos if frame.perspective else frame.cam_forward
        shadow_used = bool(frame.style.shadows)

        def _exec_gbuf(ctx) -> None:
            ctx.draw_calls += self.gbuffer_pass.execute(
                gbuf_out,
                vp_rev=vp_rev,
                cam_pos_or_fwd=cam_arg,
                perspective=frame.perspective,
                tlas_buffer=frame.tlas_buffer,
                material_buffer=frame.material_buffer,
                draw_groups=frame.draw_groups,
            )

        def _exec_hiz(ctx) -> None:
            ctx.frame_data["hiz"] = self.hiz_pass.execute(targets["gbuf_depth_r32f"], targets["hiz_mips"])
            ctx.dispatches += len(targets["hiz_mips"])

        def _exec_shadow(ctx) -> None:
            ctx.draw_calls += self.shadow_map_pass.execute(
                shadow_out,
                light_vp_rev=light_vp_rev,
                tlas_buffer=frame.tlas_buffer,
                draw_groups=frame.draw_groups,
            )

        def _exec_shade(ctx) -> None:
            shadow_tex = targets["shadow_r32f"] if shadow_used else self._dummy_shadow_r32f
            self.shade_eval_pass.execute(
                gbuf_depth=targets["gbuf_depth_r32f"],
                gbuf_packed=targets["gbuf_packed"],
                shadow_depth=shadow_tex,
                outputs=shade_out,
                inv_vp_rev=inv_vp_rev,
                light_vp_rev=light_vp_rev,
                light_dir=(float(light_dir[0]), float(light_dir[1]), float(light_dir[2])),
                texel_size=texel_size,
                ground_center_xy=center_xy,
                ground_z=frame.ground_z,
                ground_reach=ground_reach,
                wall_angle=wall_angle,
                floor_angle=floor_angle,
                natural=frame.style.natural,
                shadows_enabled=shadow_used,
                shadow_map_size=frame.shadow_map_size,
            )
            ctx.dispatches += 1

        def _exec_regional(ctx) -> None:
            ctx.frame_data["regional"] = self.regional_pass.execute(
                shade_packed=targets["shade_packed"],
                shade_aux=targets["shade_aux"],
                tile_raw=ctx.get(h_tile_raw),
                tile_dilated=ctx.get(h_tile_dil),
                mask_a=ctx.get(h_mask_a),
                mask_b=ctx.get(h_mask_b),
                blur_tmp=ctx.get(h_blur_tmp),
                blur_a=ctx.get(h_blur_a),
                blur_b=ctx.get(h_blur_b),
                blur_wide_a=ctx.get(h_blur_wide_a),
                blur_inner_a=ctx.get(h_blur_inner_a),
                fill_canvas=targets["fill_canvas"],
                style=frame.style,
            )
            ctx.dispatches += 4

        with graph.add_pass("gbuffer", _exec_gbuf) as p:
            p.write_color(h_gbuf_depth)
            p.write_color(h_gbuf_packed)

        with graph.add_pass("hiz", _exec_hiz) as p:
            p.read_texture(h_gbuf_depth)
            p.write_image(h_hiz_top)

        with graph.add_pass("shadow_map", _exec_shadow) as p:
            p.write_color(h_shadow_depth)

        with graph.add_pass("shade_eval", _exec_shade) as p:
            p.read_texture(h_gbuf_depth)
            p.read_texture(h_gbuf_packed)
            if shadow_used:
                p.read_texture(h_shadow_depth)
            p.write_image(h_shade_pk)

        with graph.add_pass("regional_shading", _exec_regional) as p:
            p.read_texture(h_shade_pk)
            p.write_image(h_tile_raw, read_write=True)
            p.write_image(h_tile_dil, read_write=True)
            p.write_image(h_mask_a, read_write=True)
            p.write_image(h_mask_b, read_write=True)
            p.write_image(h_blur_tmp, read_write=True)
            p.write_image(h_blur_a, read_write=True)
            p.write_image(h_blur_b, read_write=True)
            p.write_image(h_blur_wide_a, read_write=True)
            p.write_image(h_blur_inner_a, read_write=True)
            p.write_image(h_fill)

        ctx_meta = {
            "gbuf_out": gbuf_out,
            "shadow_out": shadow_out if shadow_used else None,
            "shade_out": shade_out,
            "targets": targets,
        }
        return graph, ctx_meta

    def render(self, frame: Phase2FrameInput) -> Phase2FrameOutput:
        """Compile and run one complete Phase 2 frame without CPU readbacks."""
        graph, meta = self.build_graph(frame)
        compiled = graph.compile()
        frame_data: dict[str, Any] = {}
        exec_res = self.executor.execute(compiled, frame_data=frame_data)
        hiz_out = frame_data.get("hiz") or HiZPyramid(frame.width, frame.height, meta["targets"]["hiz_mips"])
        reg_out = frame_data.get("regional") or RegionalShadingOutputs(
            frame.width, frame.height, meta["targets"]["fill_canvas"], meta["targets"]["fill_canvas"]
        )
        return Phase2FrameOutput(
            width=frame.width,
            height=frame.height,
            gbuffer=meta["gbuf_out"],
            hiz=hiz_out,
            shadow_map=meta["shadow_out"],
            shade=meta["shade_out"],
            regional=reg_out,
            passes_executed=exec_res.passes_executed,
            passes_culled=exec_res.passes_culled,
            total_cpu_ms=exec_res.total_cpu_ms,
        )

    @staticmethod
    def readback_rgba(tex: PooledTexture, *, flip_y: bool = False) -> np.ndarray:
        """Read RGBA16F/RGBA32F GPU texture back via framebuffer read_color (offline/tests only)."""
        import gpu  # type: ignore

        w, h = tex.desc.width, tex.desc.height
        fb = gpu.types.GPUFrameBuffer(color_slots=[tex.handle])
        try:
            with fb.bind():
                raw = fb.read_color(0, 0, w, h, 4, 0, "FLOAT")
        finally:
            fb = None
        arr = np.asarray(raw, dtype=np.float32).reshape(h, w, 4)
        return arr[::-1].copy() if flip_y else arr.copy()

    @staticmethod
    def readback_scalar_f32(tex: PooledTexture, channels: int = 1) -> np.ndarray:
        """Read scalar R32F / RG32F GPU texture back to CPU NumPy array (offline/tests only)."""
        w, h = tex.desc.width, tex.desc.height
        arr = np.asarray(tex.handle.read(), dtype=np.float32)
        if channels == 1:
            return arr.reshape(h, w).copy()
        return arr.reshape(h, w, channels).copy()

    @staticmethod
    def readback_u32(tex: PooledTexture) -> np.ndarray:
        """Read R32UI GPU texture back to CPU NumPy uint32 array (offline/tests only)."""
        w, h = tex.desc.width, tex.desc.height
        arr = np.asarray(tex.handle.read())
        if arr.dtype != np.uint32:
            arr = arr.view(np.uint32)
        return arr.reshape(h, w).copy()

    def close(self) -> None:
        """Release all framebuffers, textures, buffers, and shaders safely."""
        for p in (
            self.gbuffer_pass,
            self.hiz_pass,
            self.shadow_map_pass,
            self.shade_eval_pass,
            self.regional_pass,
        ):
            p.close()
        self._release_persistent_targets()
        if self._dummy_shadow_r32f is not None:
            self.pool.release_texture(self._dummy_shadow_r32f)
            self._dummy_shadow_r32f = None
        self.executor.close()
