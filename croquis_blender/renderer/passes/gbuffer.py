"""Reversed-Z MRT G-Buffer pass writing depth, face IDs, normals, planes, and materials."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence
import numpy as np

from ..rhi.device import DeviceCaps
from ..rhi.resource_pool import PooledBuffer, PooledTexture
from ..rhi.shader_lib import ShaderKey, ShaderLibrary, ShaderSpec
from .glsl_common import (
    GLSL_OCT_NORMAL_AND_PLANE,
    GLSL_PRNG_AND_NOISE,
    GLSL_STRUCT_MATERIAL,
    GLSL_STRUCT_TLAS,
    FlatMeshBatch,
    create_fullscreen_quad_batch,
)


@dataclass(frozen=True)
class GBufferDrawGroup:
    """Contiguous TLAS range sharing one BLAS FlatMeshBatch."""

    mesh_batch: FlatMeshBatch
    base_instance: int
    instance_count: int


@dataclass(frozen=True)
class GBufferOutputs:
    """Resident MRT G-Buffer attachments for one rendered frame."""

    width: int
    height: int
    depth_hw: PooledTexture
    depth_r32f: PooledTexture
    face_id: PooledTexture
    packed: PooledTexture


def _build_gbuffer_clear_spec(_key: ShaderKey) -> ShaderSpec:
    return ShaderSpec(
        stage="graphics",
        vertex_ins=((0, "VEC2", "pos"),),
        depth_write="ANY",
        fragment_outs=(
            (0, "FLOAT", "out_depth"),
            (1, "UINT", "out_face_id"),
            (2, "UVEC4", "out_packed"),
        ),
        vertex_source="""
            void main() {
                gl_Position = vec4(mix(vec2(-1.0), vec2(1.0), pos), 0.0, 1.0);
            }
        """,
        fragment_source="""
            void main() {
                gl_FragDepth = 0.0;
                out_depth = 0.0;
                out_face_id = 0u;
                out_packed = uvec4(0u);
            }
        """,
    )


def _build_gbuffer_geom_spec(_key: ShaderKey) -> ShaderSpec:
    return ShaderSpec(
        stage="graphics",
        typedefs=(
            GLSL_STRUCT_TLAS,
            GLSL_STRUCT_MATERIAL,
            GLSL_PRNG_AND_NOISE,
            GLSL_OCT_NORMAL_AND_PLANE,
        ),
        storage_bufs=(
            (0, "TlasInstanceGpu", "tlas_instances[]", ("READ",)),
            (1, "MaterialGpu", "materials[]", ("READ",)),
        ),
        push_constants=(
            ("MAT4", "u_vp_rev"),
            ("VEC4", "u_cam_pos_persp"),
            ("INT", "u_base_instance"),
        ),
        vertex_ins=(
            (0, "VEC3", "pos"),
            (1, "VEC3", "normal"),
            (2, "VEC2", "face_meta"),
        ),
        interface_name="gbuf_iface",
        interface_vars=(
            ("flat", "UINT", "v_inst_slot"),
            ("flat", "UINT", "v_face_id"),
            ("flat", "UINT", "v_mat_id"),
            ("flat", "VEC3", "v_world_nrm"),
            ("smooth", "VEC3", "v_world_pos"),
        ),
        fragment_outs=(
            (0, "FLOAT", "out_depth"),
            (1, "UINT", "out_face_id"),
            (2, "UVEC4", "out_packed"),
        ),
        vertex_source="""
            void main() {
                uint inst_slot = uint(gpu_InstanceIndex) + uint(u_base_instance);
                TlasInstanceGpu inst = tlas_instances[inst_slot];
                vec4 world_pos4 = inst.model * vec4(pos, 1.0);
                gl_Position = u_vp_rev * world_pos4;
                mat3 nrm_mat = transpose(inverse(mat3(inst.model)));
                v_world_nrm = normalize(nrm_mat * normal);
                v_world_pos = world_pos4.xyz;
                v_inst_slot = inst_slot;
                v_face_id = uint(round(face_meta.x)) + 1u;
                uint local_mat = uint(round(face_meta.y));
                v_mat_id = inst.material_id + local_mat;
            }
        """,
        fragment_source="""
            void main() {
                TlasInstanceGpu inst = tlas_instances[v_inst_slot];
                MaterialGpu mat = materials[v_mat_id];
                vec3 n = normalize(v_world_nrm);
                vec3 sight = (u_cam_pos_persp.w > 0.5)
                    ? (v_world_pos - u_cam_pos_persp.xyz)
                    : u_cam_pos_persp.xyz;
                if (dot(n, sight) > 0.0) {
                    n = -n;
                }
                uint oct_n = pack_oct_normal(n);
                uint plane_h = compute_plane_hash(n, v_world_pos);
                uint tone_u8 = (mat.albedo_tone.w >= 0.0)
                    ? uint(clamp(round(mat.albedo_tone.w * 255.0), 0.0, 255.0))
                    : 0u;
                uint has_tone = (mat.albedo_tone.w >= 0.0) ? 1u : 0u;
                uint marker_p1 = mat.meta.x & 0x3Fu;
                uint w_pack = marker_p1
                    | (tone_u8 << 6u)
                    | (has_tone << 14u)
                    | ((v_mat_id & 0xFFFFu) << 16u);
                uint encoded_face = (((inst.instance_index + 1u) & 0xFFFu) << 20u)
                    | (v_face_id & 0xFFFFFu);
                if (encoded_face == 0u) {
                    encoded_face = 1u;
                }
                out_depth = gl_FragCoord.z;
                out_face_id = encoded_face;
                out_packed = uvec4(inst.object_id, oct_n, plane_h, w_pack);
            }
        """,
    )


class GBufferPass:
    """Executes Reversed-Z MRT geometry rasterization with instanced TLAS draws."""

    def __init__(self, shaders: ShaderLibrary, caps: DeviceCaps) -> None:
        self._shaders = shaders
        self._caps = caps
        self._quad_batch: Any = None
        self._quad_vbo: Any = None
        self._fb_cache_key: tuple[int, ...] | None = None
        self._fb: Any = None
        self.register_shaders(shaders)

    @staticmethod
    def register_shaders(shaders: ShaderLibrary) -> None:
        shaders.register("p2_gbuffer_clear", _build_gbuffer_clear_spec)
        shaders.register("p2_gbuffer_geom", _build_gbuffer_geom_spec)

    def _ensure_quad(self) -> None:
        if self._quad_batch is None and self._caps.has_gpu:
            self._quad_batch, self._quad_vbo = create_fullscreen_quad_batch()

    def _ensure_framebuffer(self, outputs: GBufferOutputs) -> Any:
        key = (
            id(outputs.depth_hw.handle),
            id(outputs.depth_r32f.handle),
            id(outputs.face_id.handle),
            id(outputs.packed.handle),
        )
        if self._fb is None or self._fb_cache_key != key:
            import gpu  # type: ignore

            self._fb = gpu.types.GPUFrameBuffer(
                depth_slot=outputs.depth_hw.handle,
                color_slots=[
                    outputs.depth_r32f.handle,
                    outputs.face_id.handle,
                    outputs.packed.handle,
                ],
            )
            self._fb_cache_key = key
        return self._fb

    def execute(
        self,
        outputs: GBufferOutputs,
        *,
        vp_rev: np.ndarray,
        cam_pos_or_fwd: tuple[float, float, float],
        perspective: bool,
        tlas_buffer: PooledBuffer | None,
        material_buffer: PooledBuffer | None,
        draw_groups: Sequence[GBufferDrawGroup],
    ) -> int:
        """Clear MRTs via fullscreen pass and draw all visible BLAS/TLAS batches."""
        if not self._caps.has_gpu:
            return 0

        import gpu  # type: ignore

        self._ensure_quad()
        clear_shader = self._shaders.get(ShaderKey.make("p2_gbuffer_clear", backend=self._caps.backend))
        geom_shader = self._shaders.get(ShaderKey.make("p2_gbuffer_geom", backend=self._caps.backend))
        fb = self._ensure_framebuffer(outputs)

        draws = 0
        mvp_flat = np.asarray(vp_rev, dtype=np.float32).reshape(4, 4).flatten(order="F").tolist()
        cam_vec = (
            float(cam_pos_or_fwd[0]),
            float(cam_pos_or_fwd[1]),
            float(cam_pos_or_fwd[2]),
            1.0 if perspective else 0.0,
        )

        with fb.bind():
            gpu.state.blend_set("NONE")
            gpu.state.face_culling_set("NONE")
            gpu.state.depth_mask_set(True)
            gpu.state.depth_test_set("ALWAYS")
            clear_shader.bind()
            self._quad_batch.draw(clear_shader)
            draws += 1

            if draw_groups and tlas_buffer is not None and material_buffer is not None:
                gpu.state.depth_test_set("GREATER")
                geom_shader.bind()
                geom_shader.storage_block("tlas_instances", tlas_buffer.handle)
                geom_shader.storage_block("materials", material_buffer.handle)
                geom_shader.uniform_float("u_vp_rev", mvp_flat)
                geom_shader.uniform_float("u_cam_pos_persp", cam_vec)

                for group in draw_groups:
                    if group.instance_count <= 0 or group.mesh_batch.batch is None:
                        continue
                    geom_shader.uniform_int("u_base_instance", int(group.base_instance))
                    group.mesh_batch.batch.draw_instanced(
                        geom_shader,
                        instance_count=int(group.instance_count),
                    )
                    draws += 1

        gpu.state.depth_test_set("NONE")
        gpu.state.depth_mask_set(False)
        return draws

    def close(self) -> None:
        self._fb = None
        self._fb_cache_key = None
        self._quad_batch = None
        self._quad_vbo = None
