"""GPU Shadow Map (Reversed-Z ortho) and Screen-Space Cast/Ground Shadow + Shade Eval."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence
import numpy as np

from ..rhi.device import DeviceCaps
from ..rhi.resource_pool import PooledBuffer, PooledTexture
from ..rhi.shader_lib import ShaderKey, ShaderLibrary, ShaderSpec
from .gbuffer import GBufferDrawGroup
from .glsl_common import (
    GLSL_OCT_NORMAL_AND_PLANE,
    GLSL_PRNG_AND_NOISE,
    GLSL_STRUCT_TLAS,
    create_fullscreen_quad_batch,
)


@dataclass(frozen=True)
class ShadowMapOutputs:
    """Resident Reversed-Z shadow depth attachments."""

    size: int
    depth_hw: PooledTexture
    depth_r32f: PooledTexture


@dataclass(frozen=True)
class ShadeEvalOutputs:
    """Resident per-pixel shade evaluation maps replacing CPU face_values + shadows."""

    width: int
    height: int
    shade_packed: PooledTexture   # R32UI: bit0 valid, bit1..2 value (0..3), bit3..17 mat, bit18 ground
    shade_aux: PooledTexture      # RGBA32UI: x=plane_hash, y=floatBitsToUint(stroke_angle)


_GLSL_SHADE_UNIFORMS = """
struct ShadeEvalUniforms {
    mat4 inv_vp_rev;
    mat4 light_vp_rev;
    vec4 light_dir_texel;
    vec4 ground_params;
    vec4 stroke_params;
};
"""


def _build_shadow_clear_spec(_key: ShaderKey) -> ShaderSpec:
    return ShaderSpec(
        stage="graphics",
        vertex_ins=((0, "VEC2", "pos"),),
        depth_write="ANY",
        fragment_outs=((0, "FLOAT", "out_depth"),),
        vertex_source="""
            void main() {
                gl_Position = vec4(mix(vec2(-1.0), vec2(1.0), pos), 0.0, 1.0);
            }
        """,
        fragment_source="""
            void main() {
                gl_FragDepth = 0.0;
                out_depth = 0.0;
            }
        """,
    )


def _build_shadow_geom_spec(_key: ShaderKey) -> ShaderSpec:
    return ShaderSpec(
        stage="graphics",
        typedefs=(GLSL_STRUCT_TLAS,),
        storage_bufs=((0, "TlasInstanceGpu", "tlas_instances[]", ("READ",)),),
        push_constants=(
            ("MAT4", "u_light_vp_rev"),
            ("INT", "u_base_instance"),
        ),
        vertex_ins=(
            (0, "VEC3", "pos"),
            (1, "VEC3", "normal"),
            (2, "VEC2", "face_meta"),
        ),
        fragment_outs=((0, "FLOAT", "out_depth"),),
        vertex_source="""
            void main() {
                uint inst_slot = uint(gpu_InstanceIndex) + uint(u_base_instance);
                TlasInstanceGpu inst = tlas_instances[inst_slot];
                gl_Position = u_light_vp_rev * (inst.model * vec4(pos, 1.0));
            }
        """,
        fragment_source="""
            void main() {
                out_depth = gl_FragCoord.z;
            }
        """,
    )


def _build_shade_eval_spec(_key: ShaderKey) -> ShaderSpec:
    return ShaderSpec(
        stage="compute",
        local_group_size=(8, 8, 1),
        typedefs=(GLSL_PRNG_AND_NOISE + GLSL_OCT_NORMAL_AND_PLANE + _GLSL_SHADE_UNIFORMS,),
        uniform_bufs=((0, "ShadeEvalUniforms", "u_shade"),),
        images=(
            (0, "R32F", "FLOAT_2D", "gbuf_depth", ("READ",)),
            (1, "RGBA32UI", "UINT_2D", "gbuf_packed", ("READ",)),
            (2, "R32F", "FLOAT_2D", "shadow_depth", ("READ",)),
            (3, "R32UI", "UINT_2D", "out_shade_packed", ("WRITE",)),
            (4, "RGBA32UI", "UINT_2D", "out_shade_aux", ("WRITE",)),
        ),
        push_constants=(
            ("IVEC2", "u_image_size"),
            ("INT", "u_shadows_enabled"),
            ("INT", "u_shadow_map_size"),
        ),
        compute_source="""
            void main() {
                ivec2 image_size = u_image_size;
                int shadows_enabled = u_shadows_enabled;
                int shadow_map_size = u_shadow_map_size;

                ivec2 p = ivec2(gl_GlobalInvocationID.xy);
                if (p.x >= image_size.x || p.y >= image_size.y) return;

                float d = imageLoad(gbuf_depth, p).r;
                float ndc_x = (float(p.x) + 0.5) / float(image_size.x) * 2.0 - 1.0;
                float ndc_y = (float(p.y) + 0.5) / float(image_size.y) * 2.0 - 1.0;
                vec3 light_dir = u_shade.light_dir_texel.xyz;
                float texel = u_shade.light_dir_texel.w;

                const vec2 jit_offsets[4] = vec2[4](
                    vec2(-0.30, -0.35),
                    vec2( 0.35, -0.25),
                    vec2(-0.25,  0.35),
                    vec2( 0.30,  0.25)
                );

                if (d <= 0.0) {
                    // Virtual level ground cast shadow behind sky pixels
                    if (shadows_enabled != 0 && light_dir.z > 1e-3) {
                        vec4 wp_near = u_shade.inv_vp_rev * vec4(ndc_x, ndc_y, 1.0, 1.0);
                        vec4 wp_far = u_shade.inv_vp_rev * vec4(ndc_x, ndc_y, -1.0, 1.0);
                        vec3 a = wp_near.xyz / wp_near.w;
                        vec3 b = wp_far.xyz / wp_far.w;
                        float dz = b.z - a.z;
                        if (abs(dz) > 1e-6) {
                            float t = (u_shade.ground_params.z - a.z) / dz;
                            if (t > 0.0 && t < 1.0) {
                                vec3 pg = a + t * (b - a);
                                if (length(pg.xy - u_shade.ground_params.xy) < u_shade.ground_params.w) {
                                    vec3 base_pg = pg + vec3(0.0, 0.0, 2.0 * texel) + light_dir * texel;
                                    int hits = 0;
                                    for (int i = 0; i < 4; ++i) {
                                        vec3 sp = base_pg + vec3(jit_offsets[i] * texel, 0.0);
                                        vec4 lc = u_shade.light_vp_rev * vec4(sp, 1.0);
                                        vec3 lndc = lc.xyz / lc.w;
                                        ivec2 spx = ivec2(floor((lndc.xy * 0.5 + 0.5) * float(shadow_map_size)));
                                        if (spx.x >= 0 && spx.x < shadow_map_size &&
                                            spx.y >= 0 && spx.y < shadow_map_size) {
                                            float sd = imageLoad(shadow_depth, spx).r;
                                            float ql = lndc.z * 0.5 + 0.5;
                                            if (sd > ql + 5e-4) {
                                                hits += 1;
                                            }
                                        }
                                    }
                                    if (hits >= 2) {
                                        uint gplane = 0x5A5A5A5Au;
                                        float angle = u_shade.stroke_params.y;
                                        if (u_shade.stroke_params.w > 0.0) {
                                            float rn = float(pcg_hash(gplane) & 0xFFFFu) / 65535.0;
                                            angle += (rn - 0.5) * 2.0 * u_shade.stroke_params.w;
                                        }
                                        imageStore(out_shade_packed, p, uvec4(1u | (3u << 1u) | (1u << 18u)));
                                        imageStore(out_shade_aux, p, uvec4(gplane, floatBitsToUint(angle), 0u, 0u));
                                        return;
                                    }
                                }
                            }
                        }
                    }
                    imageStore(out_shade_packed, p, uvec4(0u));
                    imageStore(out_shade_aux, p, uvec4(0u));
                    return;
                }

                uvec4 gp = imageLoad(gbuf_packed, p);
                vec3 n = unpack_oct_normal(gp.y);
                float lit = dot(n, light_dir);
                uint val = (lit > 0.45) ? 0u : ((lit > -0.05) ? 1u : 2u);

                if (shadows_enabled != 0) {
                    vec4 wp = u_shade.inv_vp_rev * vec4(ndc_x, ndc_y, d * 2.0 - 1.0, 1.0);
                    vec3 world_p = wp.xyz / wp.w;
                    vec3 ref_axis = (abs(light_dir.z) < 0.9) ? vec3(0.0, 0.0, 1.0) : vec3(1.0, 0.0, 0.0);
                    vec3 lt_u = normalize(cross(ref_axis, light_dir));
                    vec3 lt_v = cross(light_dir, lt_u);
                    vec3 base_p = world_p + n * (1.75 * texel) + light_dir * (1.25 * texel);
                    int hits = 0;
                    for (int i = 0; i < 4; ++i) {
                        vec3 sp = base_p + (lt_u * jit_offsets[i].x + lt_v * jit_offsets[i].y) * texel;
                        vec4 lc = u_shade.light_vp_rev * vec4(sp, 1.0);
                        vec3 lndc = lc.xyz / lc.w;
                        ivec2 spx = ivec2(floor((lndc.xy * 0.5 + 0.5) * float(shadow_map_size)));
                        if (spx.x >= 0 && spx.x < shadow_map_size &&
                            spx.y >= 0 && spx.y < shadow_map_size) {
                            float sd = imageLoad(shadow_depth, spx).r;
                            float ql = lndc.z * 0.5 + 0.5;
                            if (sd > ql + 5e-4) {
                                hits += 1;
                            }
                        }
                    }
                    if (hits >= 2) {
                        val = 3u;
                    }
                }

                uint mat_bits = gp.w & 0x7FFFu;
                uint out_word = 1u | ((val & 3u) << 1u) | (mat_bits << 3u);
                uint plane_h = gp.z;
                float angle = (abs(n.z) < 0.7) ? u_shade.stroke_params.x : u_shade.stroke_params.y;
                if (u_shade.stroke_params.w > 0.0) {
                    float rn = float(pcg_hash(plane_h ^ 97u) & 0xFFFFu) / 65535.0;
                    angle += (rn - 0.5) * 2.0 * u_shade.stroke_params.w;
                }
                imageStore(out_shade_packed, p, uvec4(out_word));
                imageStore(out_shade_aux, p, uvec4(plane_h, floatBitsToUint(angle), 0u, 0u));
            }
        """,
    )


class ShadowMapPass:
    """Renders orthographic Reversed-Z light depth map across all visible batches."""

    def __init__(self, shaders: ShaderLibrary, caps: DeviceCaps) -> None:
        self._shaders = shaders
        self._caps = caps
        self._quad_batch: Any = None
        self._quad_vbo: Any = None
        self._fb: Any = None
        self._fb_key: tuple[int, int] | None = None
        self.register_shaders(shaders)

    @staticmethod
    def register_shaders(shaders: ShaderLibrary) -> None:
        shaders.register("p2_shadow_clear", _build_shadow_clear_spec)
        shaders.register("p2_shadow_geom", _build_shadow_geom_spec)

    def _ensure_framebuffer(self, outputs: ShadowMapOutputs) -> Any:
        key = (id(outputs.depth_hw.handle), id(outputs.depth_r32f.handle))
        if self._fb is None or self._fb_key != key:
            import gpu  # type: ignore

            self._fb = gpu.types.GPUFrameBuffer(
                depth_slot=outputs.depth_hw.handle,
                color_slots=[outputs.depth_r32f.handle],
            )
            self._fb_key = key
        return self._fb

    def execute(
        self,
        outputs: ShadowMapOutputs,
        *,
        light_vp_rev: np.ndarray,
        tlas_buffer: PooledBuffer | None,
        draw_groups: Sequence[GBufferDrawGroup],
    ) -> int:
        if not self._caps.has_gpu:
            return 0

        import gpu  # type: ignore

        if self._quad_batch is None:
            self._quad_batch, self._quad_vbo = create_fullscreen_quad_batch()

        clear_shader = self._shaders.get(ShaderKey.make("p2_shadow_clear", backend=self._caps.backend))
        geom_shader = self._shaders.get(ShaderKey.make("p2_shadow_geom", backend=self._caps.backend))
        fb = self._ensure_framebuffer(outputs)
        lp_flat = np.asarray(light_vp_rev, dtype=np.float32).reshape(4, 4).flatten(order="F").tolist()

        draws = 0
        with fb.bind():
            gpu.state.blend_set("NONE")
            gpu.state.face_culling_set("NONE")
            gpu.state.depth_mask_set(True)
            gpu.state.depth_test_set("ALWAYS")
            clear_shader.bind()
            self._quad_batch.draw(clear_shader)
            draws += 1

            if draw_groups and tlas_buffer is not None:
                gpu.state.depth_test_set("GREATER")
                geom_shader.bind()
                geom_shader.storage_block("tlas_instances", tlas_buffer.handle)
                geom_shader.uniform_float("u_light_vp_rev", lp_flat)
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
        self._fb_key = None
        self._quad_batch = None
        self._quad_vbo = None


class ShadeEvalPass:
    """Computes screen-space 3-band lighting, 4-sample cast & ground shadows, and stroke angles."""

    def __init__(self, shaders: ShaderLibrary, caps: DeviceCaps) -> None:
        self._shaders = shaders
        self._caps = caps
        self._ubo: Any = None
        self.register_shaders(shaders)

    @staticmethod
    def register_shaders(shaders: ShaderLibrary) -> None:
        shaders.register("p2_shade_eval", _build_shade_eval_spec)

    def execute(
        self,
        *,
        gbuf_depth: PooledTexture,
        gbuf_packed: PooledTexture,
        shadow_depth: PooledTexture,
        outputs: ShadeEvalOutputs,
        inv_vp_rev: np.ndarray,
        light_vp_rev: np.ndarray,
        light_dir: tuple[float, float, float],
        texel_size: float,
        ground_center_xy: tuple[float, float],
        ground_z: float,
        ground_reach: float,
        wall_angle: float,
        floor_angle: float,
        natural: bool,
        shadows_enabled: bool,
        shadow_map_size: int,
    ) -> None:
        if not self._caps.has_gpu:
            return

        import gpu  # type: ignore

        arr = np.empty(44, dtype=np.float32)
        arr[0:16] = np.asarray(inv_vp_rev, dtype=np.float32).reshape(4, 4).flatten(order="F")
        arr[16:32] = np.asarray(light_vp_rev, dtype=np.float32).reshape(4, 4).flatten(order="F")
        arr[32:36] = (float(light_dir[0]), float(light_dir[1]), float(light_dir[2]), float(texel_size))
        arr[36:40] = (float(ground_center_xy[0]), float(ground_center_xy[1]), float(ground_z), float(ground_reach))
        arr[40:44] = (float(wall_angle), float(floor_angle), 0.0, 0.14 if natural else 0.0)
        ubo_buf = gpu.types.Buffer("FLOAT", [44], arr)
        if self._ubo is not None and hasattr(self._ubo, "update"):
            self._ubo.update(ubo_buf)
        else:
            self._ubo = gpu.types.GPUUniformBuf(ubo_buf)

        cs = self._shaders.get(ShaderKey.make("p2_shade_eval", backend=self._caps.backend))
        cs.bind()
        cs.uniform_block("u_shade", self._ubo)
        cs.image("gbuf_depth", gbuf_depth.handle)
        cs.image("gbuf_packed", gbuf_packed.handle)
        cs.image("shadow_depth", shadow_depth.handle)
        cs.image("out_shade_packed", outputs.shade_packed.handle)
        cs.image("out_shade_aux", outputs.shade_aux.handle)
        cs.uniform_int("u_image_size", (int(outputs.width), int(outputs.height)))
        cs.uniform_int("u_shadows_enabled", 1 if shadows_enabled else 0)
        cs.uniform_int("u_shadow_map_size", int(shadow_map_size))
        gpu.compute.dispatch(cs, (outputs.width + 7) // 8, (outputs.height + 7) // 8, 1)

    def close(self) -> None:
        self._ubo = None
