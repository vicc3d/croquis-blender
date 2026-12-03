"""GPU device capability discovery for Blender 5.3 Vulkan/OpenGL and headless tests."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class DeviceCaps:
    """Immutable snapshot of active GPU RHI capabilities and conventions."""

    backend: str = "headless"
    vendor: str = "unknown"
    renderer: str = "headless"
    has_gpu: bool = False
    supports_compute: bool = False
    supports_instanced_draw: bool = False
    instance_index_builtin: str = "gpu_InstanceIndex"
    supports_multiply_r32f: bool = False
    supports_multiply_rgba16f: bool = False
    supports_reversed_z_mrt: bool = False
    clip_z_zero_to_one: bool = False
    supports_shared_memory: bool = False
    shared_declaration_method: str | None = None
    integer_mrt_clear_method: str = "fullscreen_shader"
    max_workgroup_size: tuple[int, int, int] = (256, 256, 64)

    @property
    def is_vulkan(self) -> bool:
        return self.backend == "vulkan"

    @property
    def is_opengl(self) -> bool:
        return self.backend == "opengl"


def ensure_gpu_context() -> bool:
    """Initialize Blender's GPU context when running inside Blender background mode."""
    try:
        import bpy  # type: ignore
        import gpu  # type: ignore
    except ImportError:
        return False

    if getattr(bpy.app, "background", False):
        gpu.init()
    return True


def probe_device(caps_override: DeviceCaps | None = None) -> DeviceCaps:
    """Return active GPU capabilities, or a safe headless fallback outside Blender."""
    if caps_override is not None:
        return caps_override

    try:
        import gpu  # type: ignore
    except ImportError:
        return DeviceCaps()

    ensure_gpu_context()
    backend = str(gpu.platform.backend_type_get()).lower()
    if backend == "none":
        return DeviceCaps(backend="none")

    vendor = str(gpu.platform.vendor_get())
    renderer = str(gpu.platform.renderer_get())
    # Blender 5.3 translates GLSL via ShaderCreateInfo across Vulkan and OpenGL:
    # - `gpu_InstanceIndex` compiles and draws identically on Vulkan & OpenGL
    #   (whereas `gl_InstanceIndex` is rejected on OpenGL).
    # - `shared` workgroup arrays must be placed in `typedef_source(...)`.
    # - Clip Z maps `[-1, 1]` -> depth `[0, 1]` on both Vulkan & OpenGL in `gpu` RHI.
    # - `GPUFrameBuffer.clear` leaves `RGBA32UI` uncleared -> fullscreen shader clear.
    # - On OpenGL, binding >= 2 compute `uniform_sampler` textures clobbers sampler
    #   slot 0 with the last-bound texture; use `image(..., ("READ",))` + `imageLoad`
    #   for multi-texture compute passes (<= 8 images per shader).
    return DeviceCaps(
        backend=backend,
        vendor=vendor,
        renderer=renderer,
        has_gpu=True,
        supports_compute=True,
        supports_instanced_draw=True,
        instance_index_builtin="gpu_InstanceIndex",
        supports_multiply_r32f=True,
        supports_multiply_rgba16f=True,
        supports_reversed_z_mrt=True,
        clip_z_zero_to_one=False,
        supports_shared_memory=True,
        shared_declaration_method="typedef_source_shared",
        integer_mrt_clear_method="fullscreen_shader",
        max_workgroup_size=(1024, 1024, 64),
    )
