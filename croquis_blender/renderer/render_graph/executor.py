"""Executes compiled RenderGraph schedules with RHI resource aliasing and telemetry."""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from typing import Any

from ..rhi.device import DeviceCaps, probe_device
from ..rhi.resource_pool import BufferDesc, PooledBuffer, PooledTexture, ResourcePool, TextureDesc
from ..rhi.shader_lib import ShaderLibrary
from ..rhi.telemetry import GpuTelemetry
from .graph import CompiledGraph, ResourceHandle, ResourceUsage


@dataclass(frozen=True)
class ExecutionResult:
    """Summary returned after running a compiled RenderGraph frame."""

    passes_executed: int
    passes_culled: tuple[str, ...]
    peak_pool_bytes: int
    total_cpu_ms: float


class PassContext:
    """Execution context handed to each RenderGraph pass callback."""

    def __init__(
        self,
        *,
        pass_name: str,
        caps: DeviceCaps,
        shaders: ShaderLibrary,
        pool: ResourcePool,
        resolved: dict[int, Any],
        barriers: tuple[tuple[int, ResourceUsage], ...],
        frame_data: dict[str, Any],
    ) -> None:
        self.pass_name = pass_name
        self.caps = caps
        self.shaders = shaders
        self.pool = pool
        self._resolved = resolved
        self.barriers = barriers
        self.frame_data = frame_data
        self.dispatches = 0
        self.draw_calls = 0

    def get(self, handle: ResourceHandle) -> Any:
        """Return physical PooledTexture/PooledBuffer or imported external resource."""
        return self._resolved[handle.resource_id]

    def get_handle(self, handle: ResourceHandle) -> Any:
        """Return underlying Blender GPUTexture / GPUStorageBuf / headless handle."""
        res = self._resolved[handle.resource_id]
        return getattr(res, "handle", res)


class GraphExecutor:
    """Executes compiled RenderGraphs while pooling transient resources across passes."""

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

    def execute(
        self,
        compiled: CompiledGraph,
        *,
        frame_data: dict[str, Any] | None = None,
    ) -> ExecutionResult:
        """Run all surviving passes in compiled order, aliasing transient lifetimes."""
        self.telemetry.begin_frame()
        for culled_name in compiled.culled_passes:
            self.telemetry.record_pass(culled_name, 0.0, culled=True)

        resolved: dict[int, Any] = {}
        transient_tex: dict[int, PooledTexture] = {}
        transient_buf: dict[int, PooledBuffer] = {}
        shared_frame_data = dict(frame_data or {})
        peak_bytes = self.pool.total_bytes()

        for rid, handle in compiled.resources.items():
            if handle.external:
                resolved[rid] = handle.external_handle

        try:
            for cpass in compiled.passes:
                for rid in cpass.acquires:
                    res = compiled.resources[rid]
                    if isinstance(res.desc, TextureDesc):
                        ptex = self.pool.acquire_texture(res.desc, persistent=False)
                        transient_tex[rid] = ptex
                        resolved[rid] = ptex
                    elif isinstance(res.desc, BufferDesc):
                        pbuf = self.pool.acquire_buffer(res.desc, persistent=False)
                        transient_buf[rid] = pbuf
                        resolved[rid] = pbuf

                peak_bytes = max(peak_bytes, self.pool.total_bytes())
                ctx = PassContext(
                    pass_name=cpass.node.name,
                    caps=self.caps,
                    shaders=self.shaders,
                    pool=self.pool,
                    resolved=resolved,
                    barriers=cpass.barriers,
                    frame_data=shared_frame_data,
                )

                t0 = perf_counter()
                if cpass.node.execute_fn is not None:
                    cpass.node.execute_fn(ctx)
                elapsed_ms = (perf_counter() - t0) * 1000.0
                self.telemetry.record_pass(
                    cpass.node.name,
                    elapsed_ms,
                    culled=False,
                    dispatches=ctx.dispatches,
                    draw_calls=ctx.draw_calls,
                )

                for rid in cpass.releases:
                    if rid in transient_tex:
                        self.pool.release_texture(transient_tex.pop(rid))
                        resolved.pop(rid, None)
                    elif rid in transient_buf:
                        self.pool.release_buffer(transient_buf.pop(rid))
                        resolved.pop(rid, None)
        finally:
            # Guarantee no dangling active transient allocations on pass failure.
            for ptex in transient_tex.values():
                self.pool.release_texture(ptex)
            for pbuf in transient_buf.values():
                self.pool.release_buffer(pbuf)

        frame_stats = self.telemetry.end_frame(peak_pool_bytes=peak_bytes)
        return ExecutionResult(
            passes_executed=len(compiled.passes),
            passes_culled=compiled.culled_passes,
            peak_pool_bytes=peak_bytes,
            total_cpu_ms=frame_stats.total_cpu_ms,
        )

    def close(self) -> None:
        """Release pooled GPU resources and compiled shaders cleanly."""
        self.pool.clear()
        self.shaders.clear()
