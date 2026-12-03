"""Compute Hi-Z min/max depth pyramid builder supporting even and NPOT dimensions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from ..rhi.device import DeviceCaps
from ..rhi.resource_pool import PooledTexture
from ..rhi.shader_lib import ShaderKey, ShaderLibrary, ShaderSpec


@dataclass(frozen=True)
class HiZPyramid:
    """Resident mip chain of RG32F (min, max) depth textures."""

    base_width: int
    base_height: int
    mips: tuple[PooledTexture, ...]

    @property
    def level_count(self) -> int:
        return len(self.mips)

    @property
    def top_mip(self) -> PooledTexture:
        return self.mips[-1]


def _build_hiz_from_depth_spec(_key: ShaderKey) -> ShaderSpec:
    return ShaderSpec(
        stage="compute",
        local_group_size=(8, 8, 1),
        samplers=((0, "FLOAT_2D", "src_depth"),),
        images=((0, "RG32F", "FLOAT_2D", "dst_mip", ("WRITE",)),),
        push_constants=(
            ("IVEC2", "src_size"),
            ("IVEC2", "dst_size"),
        ),
        compute_source="""
            void main() {
                ivec2 p = ivec2(gl_GlobalInvocationID.xy);
                if (p.x >= dst_size.x || p.y >= dst_size.y) return;
                ivec2 s0 = p * 2;
                ivec2 smax = src_size - 1;
                float d00 = texelFetch(src_depth, clamp(s0 + ivec2(0, 0), ivec2(0), smax), 0).r;
                float d10 = texelFetch(src_depth, clamp(s0 + ivec2(1, 0), ivec2(0), smax), 0).r;
                float d01 = texelFetch(src_depth, clamp(s0 + ivec2(0, 1), ivec2(0), smax), 0).r;
                float d11 = texelFetch(src_depth, clamp(s0 + ivec2(1, 1), ivec2(0), smax), 0).r;
                float dmin = min(min(d00, d10), min(d01, d11));
                float dmax = max(max(d00, d10), max(d01, d11));
                imageStore(dst_mip, p, vec4(dmin, dmax, 0.0, 0.0));
            }
        """,
    )


def _build_hiz_downsample_spec(_key: ShaderKey) -> ShaderSpec:
    return ShaderSpec(
        stage="compute",
        local_group_size=(8, 8, 1),
        samplers=((0, "FLOAT_2D", "src_mip"),),
        images=((0, "RG32F", "FLOAT_2D", "dst_mip", ("WRITE",)),),
        push_constants=(
            ("IVEC2", "src_size"),
            ("IVEC2", "dst_size"),
        ),
        compute_source="""
            void main() {
                ivec2 p = ivec2(gl_GlobalInvocationID.xy);
                if (p.x >= dst_size.x || p.y >= dst_size.y) return;
                ivec2 s0 = p * 2;
                ivec2 smax = src_size - 1;
                vec2 v00 = texelFetch(src_mip, clamp(s0 + ivec2(0, 0), ivec2(0), smax), 0).xy;
                vec2 v10 = texelFetch(src_mip, clamp(s0 + ivec2(1, 0), ivec2(0), smax), 0).xy;
                vec2 v01 = texelFetch(src_mip, clamp(s0 + ivec2(0, 1), ivec2(0), smax), 0).xy;
                vec2 v11 = texelFetch(src_mip, clamp(s0 + ivec2(1, 1), ivec2(0), smax), 0).xy;
                float dmin = min(min(v00.x, v10.x), min(v01.x, v11.x));
                float dmax = max(max(v00.y, v10.y), max(v01.y, v11.y));
                imageStore(dst_mip, p, vec4(dmin, dmax, 0.0, 0.0));
            }
        """,
    )


class HiZPass:
    """Generates conservative min/max depth hierarchy via compute dispatches."""

    def __init__(self, shaders: ShaderLibrary, caps: DeviceCaps) -> None:
        self._shaders = shaders
        self._caps = caps
        self.register_shaders(shaders)

    @staticmethod
    def register_shaders(shaders: ShaderLibrary) -> None:
        shaders.register("p2_hiz_from_depth", _build_hiz_from_depth_spec)
        shaders.register("p2_hiz_downsample", _build_hiz_downsample_spec)

    def execute(self, src_depth: PooledTexture, mip_textures: Sequence[PooledTexture]) -> HiZPyramid:
        """Build full mip pyramid from R32F depth texture into pooled RG32F levels."""
        if not mip_textures:
            raise ValueError("HiZPass requires at least one mip target texture")

        if self._caps.has_gpu:
            import gpu  # type: ignore

            s_from_depth = self._shaders.get(ShaderKey.make("p2_hiz_from_depth", backend=self._caps.backend))
            s_down = self._shaders.get(ShaderKey.make("p2_hiz_downsample", backend=self._caps.backend))

            # Level 0: R32F -> RG32F
            m0 = mip_textures[0]
            s_from_depth.bind()
            s_from_depth.uniform_sampler("src_depth", src_depth.handle)
            s_from_depth.image("dst_mip", m0.handle)
            s_from_depth.uniform_int("src_size", (src_depth.desc.width, src_depth.desc.height))
            s_from_depth.uniform_int("dst_size", (m0.desc.width, m0.desc.height))
            gpu.compute.dispatch(s_from_depth, (m0.desc.width + 7) // 8, (m0.desc.height + 7) // 8, 1)

            for i in range(1, len(mip_textures)):
                prev = mip_textures[i - 1]
                cur = mip_textures[i]
                s_down.bind()
                s_down.uniform_sampler("src_mip", prev.handle)
                s_down.image("dst_mip", cur.handle)
                s_down.uniform_int("src_size", (prev.desc.width, prev.desc.height))
                s_down.uniform_int("dst_size", (cur.desc.width, cur.desc.height))
                gpu.compute.dispatch(s_down, (cur.desc.width + 7) // 8, (cur.desc.height + 7) // 8, 1)

        return HiZPyramid(
            base_width=src_depth.desc.width,
            base_height=src_depth.desc.height,
            mips=tuple(mip_textures),
        )

    def close(self) -> None:
        return None
