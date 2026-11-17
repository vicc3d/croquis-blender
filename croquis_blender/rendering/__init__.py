"""Renderer contracts shared by the CPU reference and GPU adapters.

The package deliberately has no Blender imports. Blender RNA capture belongs
in :mod:`croquis_blender.scene_view`; GPU resources live in ``rendering.gpu``.
"""
from .contracts import RenderFrame, RenderRequest, SceneSnapshot, SnapshotMeshInstance
from .cpu import CpuRenderer

PROCESSING_CPU = "cpu"
PROCESSING_GPU = "gpu"
PROCESSING_CPU_GPU = "cpu_gpu"


class ProcessingModeUnavailable(RuntimeError):
    """A selected processing mode cannot produce a complete Croquis frame."""


def gpu_compute_available() -> bool:
    """Check compute/SSBO support without constructing Croquis GPU resources."""
    try:
        import gpu
        capabilities = gpu.capabilities
        if not capabilities.compute_shader_support_get():
            return False
        ssbo_support = getattr(capabilities,
                               "shader_storage_buffer_objects_support_get", None)
        return ssbo_support is None or bool(ssbo_support())
    except Exception:
        return False


def create_renderer(mode: str):
    """Create the renderer selected by the scene without hidden fallbacks.

    GPU-only is deliberately unavailable until every drawing pass can run on
    the device. CPU + GPU keeps using the existing hybrid renderer. Importing
    this module and selecting CPU never imports the GPU pipeline.
    """
    if mode == PROCESSING_CPU:
        return CpuRenderer()
    if mode == PROCESSING_GPU:
        raise ProcessingModeUnavailable(
            "GPU-only Croquis rendering is not available yet. Select CPU + GPU "
            "(hybrid) or CPU.")
    if mode == PROCESSING_CPU_GPU:
        if not gpu_compute_available():
            raise ProcessingModeUnavailable(
                "CPU + GPU requires GPU compute and storage-buffer support. "
                "Select CPU.")
        from .gpu.renderer import GpuRenderer
        return GpuRenderer()
    raise ValueError(f"Unknown Croquis processing mode: {mode!r}")


__all__ = ["CpuRenderer", "ProcessingModeUnavailable", "PROCESSING_CPU",
           "PROCESSING_CPU_GPU", "PROCESSING_GPU", "RenderFrame",
           "RenderRequest", "SceneSnapshot", "SnapshotMeshInstance",
           "gpu_compute_available",
           "create_renderer"]
