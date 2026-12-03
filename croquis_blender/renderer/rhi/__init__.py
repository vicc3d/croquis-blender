"""Blender 5.3 GPU RHI abstractions, resource pooling, telemetry, and shader cache."""

from .device import DeviceCaps, ensure_gpu_context, probe_device
from .resource_pool import (
    BufferDesc,
    PooledBuffer,
    PooledTexture,
    ResourcePool,
    TextureDesc,
    bytes_per_pixel,
)
from .shader_lib import ShaderKey, ShaderLibrary, ShaderSpec
from .telemetry import FrameStats, GpuTelemetry, PassTiming

__all__ = [
    "BufferDesc",
    "DeviceCaps",
    "FrameStats",
    "GpuTelemetry",
    "PassTiming",
    "PooledBuffer",
    "PooledTexture",
    "ResourcePool",
    "ShaderKey",
    "ShaderLibrary",
    "ShaderSpec",
    "TextureDesc",
    "bytes_per_pixel",
    "ensure_gpu_context",
    "probe_device",
]
