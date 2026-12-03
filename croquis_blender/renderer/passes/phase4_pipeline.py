"""Unified 10-pass Phase 4 RenderGraph: Geometry -> Hi-Z/Shadow -> Shade -> Regional/Contour/SubjectFade -> Ribbons/Paper -> Finish Composite & Present."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence
import numpy as np

from ..render_graph import GraphExecutor, RenderGraph
from ..rhi import (
    BufferDesc,
    DeviceCaps,
    GpuTelemetry,
    PooledBuffer,
    PooledTexture,
    ResourcePool,
    ShaderLibrary,
    TextureDesc,
    probe_device,
)
from .contour import (
    ContourEdgeGroup,
    ContourExtractPass,
    ContourOutputs,
    WavefrontRibbonPass,
)
from .gbuffer import GBufferDrawGroup, GBufferOutputs, GBufferPass
from .glsl_common import (
    LineStyleParams,
    build_reversed_z_matrix,
    compute_ground_segments,
    compute_hiz_mip_sizes,
    compute_light_direction,
    compute_light_matrix,
    compute_wall_floor_angles,
)
from .hiz import HiZPass, HiZPyramid
from .paper_composite import (
    SUBJECT_BUCKET_WORDS,
    PaperCompositeParams,
    PaperFinishCompositePass,
    PaperSheetPass,
    PresentPass,
    SubjectFadePass,
)
from .regional_shading import (
    RegionalShadingOutputs,
    RegionalShadingPass,
    RegionalStyleParams,
)
from .shadow import ShadeEvalOutputs, ShadeEvalPass, ShadowMapOutputs, ShadowMapPass


@dataclass
class Phase4FrameInput:
    """Complete scene, material, lighting, fill, ink, paper, fade & color-space frame inputs."""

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
    edge_groups: Sequence[ContourEdgeGroup]
    style: RegionalStyleParams
    line_style: LineStyleParams
    sun_dir: tuple[float, float, float] | None = None
    ground_z: float = 0.0
    ground_reach: float = 4.0
    shadow_map_size: int = 1024
    max_segments: int = 0
    max_strokes: int = 0
    paper: PaperCompositeParams = field(default_factory=PaperCompositeParams)
    shadow_tlas_buffer: PooledBuffer | None = None
    shadow_draw_groups: Sequence[GBufferDrawGroup] | None = None
    custom_paper_rgba: np.ndarray | None = None
    custom_paper_token: Any = None
    ground_main_angle: float = 0.0


@dataclass
class Phase4FrameOutput:
    """Resident GPU outputs produced by one complete Phase 4 frame."""

    width: int
    height: int
    gbuffer: GBufferOutputs
    hiz: HiZPyramid
    shadow_map: ShadowMapOutputs | None
    shade: ShadeEvalOutputs
    regional: RegionalShadingOutputs
    contour: ContourOutputs | None
    paper_sheet: PooledTexture
    fade_ellipse: PooledBuffer
    final_canvas: PooledTexture
    passes_executed: int
    passes_culled: tuple[str, ...]
    total_cpu_ms: float
    paper_cache_hit: bool


class Phase4Pipeline:
    """Unified 10-pass GPU Croquis pipeline with cached paper, GPU fade, pigment finish & OCIO present."""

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
        self.contour_pass = ContourExtractPass(self.shaders, self.caps)
        self.ribbon_pass = WavefrontRibbonPass(self.shaders, self.caps)
        self.paper_pass = PaperSheetPass(self.shaders, self.caps)
        self.subject_fade_pass = SubjectFadePass(self.shaders, self.caps)
        self.paper_composite_pass = PaperFinishCompositePass(self.shaders, self.caps)
        self.present_pass = PresentPass(self.shaders, self.caps)

        self._persistent_key: tuple[int, int, int] | None = None
        self._persistent_targets: dict[str, Any] = {}
        self._dummy_shadow_r32f: PooledTexture | None = None

        self._ssbo_caps: dict[str, int] = {}
        self._ssbos: dict[str, PooledBuffer] = {}

    def _release_persistent_targets(self) -> None:
        for val in self._persistent_targets.values():
            if isinstance(val, (tuple, list)):
                for t in val:
                    self.pool.release_texture(t)
            elif isinstance(val, PooledTexture):
                self.pool.release_texture(val)
        self._persistent_targets.clear()
        self._persistent_key = None
        self.paper_pass.invalidate_cache()

    def _release_persistent_ssbos(self) -> None:
        for buf in self._ssbos.values():
            self.pool.release_buffer(buf)
        self._ssbos.clear()
        self._ssbo_caps.clear()

    def _ensure_ssbo(self, name: str, needed_bytes: int, stride: int) -> PooledBuffer:
        req = max(64, int(needed_bytes))
        existing = self._ssbos.get(name)
        if existing is not None and self._ssbo_caps.get(name, 0) >= req:
            return existing
        if existing is not None:
            self.pool.release_buffer(existing)
        buf = self.pool.acquire_buffer(
            BufferDesc(req, usage="storage", element_stride=stride, exact_size=False, label=f"p4_{name}"),
            persistent=True,
        )
        self._ssbos[name] = buf
        self._ssbo_caps[name] = buf.allocated_bytes
        return buf

    def _ensure_persistent_targets(self, w: int, h: int, shadow_size: int) -> dict[str, Any]:
        key = (w, h, shadow_size)
        if self._persistent_key == key and self._persistent_targets:
            return self._persistent_targets

        self._release_persistent_targets()
        t = {
            "gbuf_depth_hw": self.pool.acquire_texture(TextureDesc(w, h, "DEPTH_COMPONENT32F", label="p4_gbuf_dhw"), persistent=True),
            "gbuf_depth_r32f": self.pool.acquire_texture(TextureDesc(w, h, "R32F", label="p4_gbuf_df"), persistent=True),
            "gbuf_face_id": self.pool.acquire_texture(TextureDesc(w, h, "R32UI", label="p4_gbuf_fid"), persistent=True),
            "gbuf_packed": self.pool.acquire_texture(TextureDesc(w, h, "RGBA32UI", label="p4_gbuf_pk"), persistent=True),
            "hiz_mips": tuple(
                self.pool.acquire_texture(TextureDesc(mw, mh, "RG32F", label=f"p4_hiz_{i}"), persistent=True)
                for i, (mw, mh) in enumerate(compute_hiz_mip_sizes(w, h))
            ),
            "shadow_hw": self.pool.acquire_texture(TextureDesc(shadow_size, shadow_size, "DEPTH_COMPONENT32F", label="p4_shw"), persistent=True),
            "shadow_r32f": self.pool.acquire_texture(TextureDesc(shadow_size, shadow_size, "R32F", label="p4_sdf"), persistent=True),
            "shade_packed": self.pool.acquire_texture(TextureDesc(w, h, "R32UI", label="p4_sh_pk"), persistent=True),
            "shade_aux": self.pool.acquire_texture(TextureDesc(w, h, "RGBA32UI", label="p4_sh_aux"), persistent=True),
            "fill_canvas": self.pool.acquire_texture(TextureDesc(w, h, "RGBA16F", label="p4_fill"), persistent=True),
            "ink_keep": self.pool.acquire_texture(TextureDesc(w, h, "R32F", label="p4_ink_keep"), persistent=True),
            "paper_sheet": self.pool.acquire_texture(TextureDesc(w, h, "RGBA16F", label="p4_paper"), persistent=True),
            "final_canvas": self.pool.acquire_texture(TextureDesc(w, h, "RGBA16F", label="p4_final"), persistent=True),
        }
        if self._dummy_shadow_r32f is None:
            self._dummy_shadow_r32f = self.pool.acquire_texture(TextureDesc(1, 1, "R32F", label="p4_sh_dummy"), persistent=True)
        self._persistent_targets = t
        self._persistent_key = key
        return t

    def _ensure_frame_ssbos(
        self,
        frame: Phase4FrameInput,
        tw: int,
        th: int,
    ) -> tuple[PooledBuffer, PooledBuffer, PooledBuffer, PooledBuffer, PooledBuffer, PooledBuffer, PooledBuffer, int, int, int]:
        total_edges = sum(
            max(0, int(g.instance_count)) * max(0, int(g.blas.edge_count))
            for g in frame.edge_groups
        )
        max_segs = int(frame.max_segments) if frame.max_segments > 0 else max(4096, total_edges * 4 + 256)
        max_strokes = int(frame.max_strokes) if frame.max_strokes > 0 else max(8192, max_segs * 2)
        draw_cap = min(max_strokes, max(1024, total_edges * 4 + 256))

        raw_segments = self._ensure_ssbo("raw_segments", max_segs * 48, 48)
        tile_density = self._ensure_ssbo("tile_density", max(16, tw * th) * 4, 4)
        seg_counters = self._ensure_ssbo("seg_counters", 16, 4)
        strokes = self._ensure_ssbo("strokes", max_strokes * 64, 64)
        stroke_counters = self._ensure_ssbo("stroke_counters", 16, 4)
        subject_buckets = self._ensure_ssbo("subject_buckets", SUBJECT_BUCKET_WORDS * 4, 4)
        fade_ellipse = self._ensure_ssbo("fade_ellipse", 16, 16)
        return (
            raw_segments,
            tile_density,
            seg_counters,
            strokes,
            stroke_counters,
            subject_buckets,
            fade_ellipse,
            max_segs,
            max_strokes,
            draw_cap,
        )

    def build_graph(self, frame: Phase4FrameInput) -> tuple[RenderGraph, dict[str, Any]]:
        """Construct unified 10-pass RenderGraph with dead-pass culling for shadows, lines & fade."""
        w, h = int(frame.width), int(frame.height)
        tw, th = max(1, (w + 15) // 16), max(1, (h + 15) // 16)
        targets = self._ensure_persistent_targets(w, h, int(frame.shadow_map_size))
        (
            raw_segments,
            tile_density,
            seg_counters,
            strokes,
            stroke_counters,
            subject_buckets,
            fade_ellipse,
            max_segs,
            max_strokes,
            draw_cap,
        ) = self._ensure_frame_ssbos(frame, tw, th)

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

        ground_segs = (
            compute_ground_segments(
                frame.model_aabb_min,
                frame.model_aabb_max,
                frame.ground_z,
                main_angle_rad=frame.ground_main_angle,
            )
            if frame.line_style.enabled and frame.line_style.ground
            else None
        )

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
        contour_out = ContourOutputs(
            width=w,
            height=h,
            raw_segments=raw_segments,
            tile_density=tile_density,
            seg_counters=seg_counters,
            strokes=strokes,
            stroke_counters=stroke_counters,
            ink_keep=targets["ink_keep"],
            draw_capacity=draw_cap,
        )

        graph = RenderGraph()
        h_gbuf_depth = graph.import_texture("gbuf_depth_r32f", targets["gbuf_depth_r32f"].desc, targets["gbuf_depth_r32f"], is_output=False)
        h_gbuf_packed = graph.import_texture("gbuf_packed", targets["gbuf_packed"].desc, targets["gbuf_packed"], is_output=False)
        h_hiz_top = graph.import_texture("hiz_top", targets["hiz_mips"][-1].desc, targets["hiz_mips"][-1], is_output=False)
        h_shadow_depth = graph.import_texture("shadow_r32f", targets["shadow_r32f"].desc, targets["shadow_r32f"], is_output=False)
        h_shade_pk = graph.import_texture("shade_packed", targets["shade_packed"].desc, targets["shade_packed"], is_output=False)
        h_fill = graph.import_texture("fill_canvas", targets["fill_canvas"].desc, targets["fill_canvas"], is_output=False)
        h_strokes = graph.import_buffer("p4_strokes", strokes.desc, strokes, is_output=False)
        h_ink_keep = graph.import_texture("ink_keep", targets["ink_keep"].desc, targets["ink_keep"], is_output=False)
        h_paper_sheet = graph.import_texture("paper_sheet", targets["paper_sheet"].desc, targets["paper_sheet"], is_output=False)
        h_fade_ellipse = graph.import_buffer("fade_ellipse", fade_ellipse.desc, fade_ellipse, is_output=False)
        h_final = graph.import_texture("final_canvas", targets["final_canvas"].desc, targets["final_canvas"], is_output=True)

        # Transient regional masks managed by ResourcePool aliasing
        h_tile_raw = graph.create_texture("tile_raw", TextureDesc(tw, th, "R32UI", label="p4_tile_raw"))
        h_tile_dil = graph.create_texture("tile_dil", TextureDesc(tw, th, "R32UI", label="p4_tile_dil"))
        h_mask_a = graph.create_texture("mask_a", TextureDesc(w, h, "RGBA16F", label="p4_mask_a"))
        h_mask_b = graph.create_texture("mask_b", TextureDesc(w, h, "RGBA16F", label="p4_mask_b"))
        h_blur_tmp = graph.create_texture("blur_tmp", TextureDesc(w, h, "RGBA16F", label="p4_blur_tmp"))
        h_blur_a = graph.create_texture("blur_a", TextureDesc(w, h, "RGBA16F", label="p4_blur_a"))
        h_blur_b = graph.create_texture("blur_b", TextureDesc(w, h, "RGBA16F", label="p4_blur_b"))
        h_blur_wide_a = graph.create_texture("blur_wide_a", TextureDesc(w, h, "RGBA16F", label="p4_blur_wide"))
        h_blur_inner_a = graph.create_texture("blur_inner_a", TextureDesc(w, h, "RGBA16F", label="p4_blur_inner"))

        cam_arg = frame.cam_pos if frame.perspective else frame.cam_forward
        shadow_used = bool(frame.style.shadows)
        fill_used = bool(frame.style.fill_enabled or frame.style.hatching)
        ink_used = bool(frame.line_style.enabled and frame.paper.ink_enabled)
        unfinished_used = bool(frame.paper.unfinished)
        sh_tlas = frame.shadow_tlas_buffer if frame.shadow_tlas_buffer is not None else frame.tlas_buffer
        sh_groups = frame.shadow_draw_groups if frame.shadow_draw_groups is not None else frame.draw_groups
        run_state: dict[str, Any] = {}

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
            hiz_out = self.hiz_pass.execute(targets["gbuf_depth_r32f"], targets["hiz_mips"])
            ctx.frame_data["hiz"] = hiz_out
            run_state["hiz"] = hiz_out
            ctx.dispatches += len(targets["hiz_mips"])

        def _exec_shadow(ctx) -> None:
            ctx.draw_calls += self.shadow_map_pass.execute(
                shadow_out,
                light_vp_rev=light_vp_rev,
                tlas_buffer=sh_tlas,
                draw_groups=sh_groups,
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
            reg_out = self.regional_pass.execute(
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
            ctx.frame_data["regional"] = reg_out
            run_state["regional"] = reg_out
            ctx.dispatches += 4

        def _exec_contour(ctx) -> None:
            hiz_pyr = ctx.frame_data.get("hiz") or HiZPyramid(w, h, targets["hiz_mips"])
            ctx.dispatches += self.contour_pass.execute(
                gbuf_depth=targets["gbuf_depth_r32f"],
                gbuf_packed=targets["gbuf_packed"],
                hiz=hiz_pyr,
                tlas_buffer=frame.tlas_buffer,
                edge_groups=frame.edge_groups,
                raw_segments=raw_segments,
                tile_density=tile_density,
                seg_counters=seg_counters,
                strokes=strokes,
                stroke_counters=stroke_counters,
                vp_rev=vp_rev,
                cam_pos_or_fwd=cam_arg,
                perspective=frame.perspective,
                line_style=frame.line_style,
                ground_segments=ground_segs,
                max_segments=max_segs,
                max_strokes=max_strokes,
            )

        def _exec_ribbons(ctx) -> None:
            ctx.draw_calls += self.ribbon_pass.execute(
                strokes=strokes,
                stroke_counters=stroke_counters,
                ink_keep=targets["ink_keep"],
                draw_capacity=draw_cap,
                hand=frame.line_style.hand,
            )

        def _exec_paper(ctx) -> None:
            hit = self.paper_pass.execute(
                out_paper=targets["paper_sheet"],
                params=frame.paper,
                custom_rgba=frame.custom_paper_rgba,
                custom_token=frame.custom_paper_token,
            )
            ctx.frame_data["paper_cache_hit"] = hit
            run_state["paper_cache_hit"] = hit
            if not hit:
                ctx.dispatches += 1

        def _exec_subject_fade(ctx) -> None:
            ctx.dispatches += self.subject_fade_pass.execute(
                gbuf_depth=targets["gbuf_depth_r32f"],
                gbuf_packed=targets["gbuf_packed"],
                subject_buckets=subject_buckets,
                fade_ellipse=fade_ellipse,
                inv_vp_rev=inv_vp_rev,
                z_min=float(bmin[2]),
                z_max=float(bmax[2]),
            )

        def _exec_finish_composite(ctx) -> None:
            self.paper_composite_pass.execute(
                paper_sheet=targets["paper_sheet"],
                fill_canvas=targets["fill_canvas"],
                ink_keep=targets["ink_keep"],
                gbuf_depth=targets["gbuf_depth_r32f"],
                shade_packed=targets["shade_packed"],
                fade_ellipse=fade_ellipse,
                out_final=targets["final_canvas"],
                params=frame.paper,
                fill_enabled=fill_used,
            )
            ctx.dispatches += 1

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

        with graph.add_pass("contour_extract", _exec_contour) as p:
            p.read_texture(h_gbuf_depth)
            p.read_texture(h_gbuf_packed)
            p.read_texture(h_hiz_top)
            p.write_buffer(h_strokes)

        with graph.add_pass("wavefront_ribbon", _exec_ribbons) as p:
            p.read_buffer(h_strokes)
            p.write_color(h_ink_keep)

        with graph.add_pass("paper_sheet", _exec_paper) as p:
            p.write_image(h_paper_sheet)

        with graph.add_pass("subject_fade", _exec_subject_fade) as p:
            p.read_texture(h_gbuf_depth)
            p.read_texture(h_gbuf_packed)
            p.write_buffer(h_fade_ellipse)

        with graph.add_pass("paper_finish_composite", _exec_finish_composite) as p:
            p.read_texture(h_paper_sheet)
            p.read_texture(h_gbuf_depth)
            p.read_texture(h_shade_pk)
            if fill_used:
                p.read_texture(h_fill)
            if ink_used:
                p.read_texture(h_ink_keep)
            if unfinished_used:
                p.read_buffer(h_fade_ellipse)
            p.write_image(h_final)

        ctx_meta = {
            "gbuf_out": gbuf_out,
            "shadow_out": shadow_out if shadow_used else None,
            "shade_out": shade_out,
            "contour_out": contour_out if ink_used else None,
            "fade_ellipse": fade_ellipse,
            "targets": targets,
            "run_state": run_state,
        }
        return graph, ctx_meta

    def render(self, frame: Phase4FrameInput) -> Phase4FrameOutput:
        """Compile and run one complete 10-pass Phase 4 frame without CPU readbacks."""
        graph, meta = self.build_graph(frame)
        compiled = graph.compile()
        exec_res = self.executor.execute(compiled)
        run_state = meta["run_state"]
        hiz_out = run_state.get("hiz") or HiZPyramid(frame.width, frame.height, meta["targets"]["hiz_mips"])
        reg_out = run_state.get("regional") or RegionalShadingOutputs(
            frame.width, frame.height, meta["targets"]["fill_canvas"], meta["targets"]["fill_canvas"]
        )
        return Phase4FrameOutput(
            width=frame.width,
            height=frame.height,
            gbuffer=meta["gbuf_out"],
            hiz=hiz_out,
            shadow_map=meta["shadow_out"],
            shade=meta["shade_out"],
            regional=reg_out,
            contour=meta["contour_out"],
            paper_sheet=meta["targets"]["paper_sheet"],
            fade_ellipse=meta["fade_ellipse"],
            final_canvas=meta["targets"]["final_canvas"],
            passes_executed=exec_res.passes_executed,
            passes_culled=exec_res.passes_culled,
            total_cpu_ms=exec_res.total_cpu_ms,
            paper_cache_hit=bool(run_state.get("paper_cache_hit", False)),
        )

    def present(
        self,
        output_or_tex: Phase4FrameOutput | PooledTexture | Any,
        *,
        image_aspect: float | None = None,
        viewport_aspect: float | None = None,
        image_rect: tuple[float, float, float, float] | None = None,
    ) -> None:
        """Draw scene-linear Phase 4 output into the currently bound GPU viewport/framebuffer."""
        tex = output_or_tex.final_canvas if isinstance(output_or_tex, Phase4FrameOutput) else output_or_tex
        self.present_pass.execute(
            tex,
            image_aspect=image_aspect,
            viewport_aspect=viewport_aspect,
            image_rect=image_rect,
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
    def readback_pixel_sync(tex: PooledTexture) -> tuple[float, float, float, float]:
        """Read 1x1 texel to drain GPU command queue in benchmarks with ~0 RAM overhead."""
        import gpu  # type: ignore

        fb = gpu.types.GPUFrameBuffer(color_slots=[tex.handle])
        try:
            with fb.bind():
                raw = fb.read_color(0, 0, 1, 1, 4, 0, "FLOAT")
        finally:
            fb = None
        arr = np.asarray(raw, dtype=np.float32).reshape(-1)
        return (float(arr[0]), float(arr[1]), float(arr[2]), float(arr[3]))

    @staticmethod
    def readback_fade_ellipse(buf: PooledBuffer) -> tuple[float, float, float, float]:
        """Read the 4 floats `(cx, cy, rx, ry)` from fade_ellipse SSBO (diagnostics/tests only)."""
        raw = buf.handle.read()
        arr = np.frombuffer(memoryview(raw), dtype=np.float32, count=4)
        return (float(arr[0]), float(arr[1]), float(arr[2]), float(arr[3]))

    @staticmethod
    def readback_counters(buf: PooledBuffer) -> np.ndarray:
        """Read uint32 counter words from a GPUStorageBuf (tests/diagnostics only)."""
        raw = buf.handle.read()
        arr = np.frombuffer(memoryview(raw), dtype=np.uint32)
        return arr.copy()

    @staticmethod
    def readback_scalar_f32(tex: PooledTexture, channels: int = 1) -> np.ndarray:
        """Read scalar R32F / RG32F GPU texture back to CPU NumPy array (offline/tests only)."""
        w, h = tex.desc.width, tex.desc.height
        arr = np.asarray(tex.handle.read(), dtype=np.float32)
        if channels == 1:
            return arr.reshape(h, w).copy()
        return arr.reshape(h, w, channels).copy()

    def close(self) -> None:
        """Release all passes, persistent textures, SSBOs, and executor resources cleanly."""
        for p in (
            self.gbuffer_pass,
            self.hiz_pass,
            self.shadow_map_pass,
            self.shade_eval_pass,
            self.regional_pass,
            self.contour_pass,
            self.ribbon_pass,
            self.paper_pass,
            self.subject_fade_pass,
            self.paper_composite_pass,
            self.present_pass,
        ):
            p.close()
        self._release_persistent_targets()
        self._release_persistent_ssbos()
        if self._dummy_shadow_r32f is not None:
            self.pool.release_texture(self._dummy_shadow_r32f)
            self._dummy_shadow_r32f = None
        self.executor.close()
