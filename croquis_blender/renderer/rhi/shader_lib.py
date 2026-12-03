"""Compiled shader library keyed by permutation defines and GPU backend."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass(frozen=True)
class ShaderKey:
    """Hashable cache key identifying a compiled shader permutation."""

    name: str
    backend: str = "any"
    defines: tuple[tuple[str, str], ...] = ()
    variant: str = "default"

    @classmethod
    def make(
        cls,
        name: str,
        *,
        backend: str = "any",
        defines: dict[str, Any] | None = None,
        variant: str = "default",
    ) -> "ShaderKey":
        sorted_defs = tuple(sorted((str(k), str(v)) for k, v in (defines or {}).items()))
        return cls(name=name, backend=backend.lower(), defines=sorted_defs, variant=variant)


@dataclass
class ShaderSpec:
    """Declarative shader specification compilable to GPUShaderCreateInfo or mock object."""

    stage: str  # "compute" or "graphics"
    local_group_size: tuple[int, int, int] = (8, 8, 1)
    typedefs: tuple[str, ...] = ()
    storage_bufs: tuple[tuple[int, str, str, tuple[str, ...]], ...] = ()
    uniform_bufs: tuple[tuple[int, str, str], ...] = ()
    samplers: tuple[tuple[int, str, str], ...] = ()
    images: tuple[tuple[int, str, str, str, tuple[str, ...]], ...] = ()
    push_constants: tuple[tuple[str, str], ...] = ()
    vertex_ins: tuple[tuple[int, str, str], ...] = ()
    interface_name: str = ""
    interface_vars: tuple[tuple[str, str, str], ...] = ()  # (interp: smooth|flat|no_perspective, glsl_type, name)
    fragment_outs: tuple[tuple[int, str, str], ...] = ()
    depth_write: str | None = None
    compute_source: str = ""
    vertex_source: str = ""
    fragment_source: str = ""
    defines: dict[str, str] = field(default_factory=dict)


def _apply_defines(source: str, defines: dict[str, str], extra_defines: tuple[tuple[str, str], ...]) -> str:
    merged = dict(defines)
    for k, v in extra_defines:
        merged[k] = v
    if not merged or not source:
        return source
    prefix = "\n".join(f"#define {k} {v}".strip() for k, v in sorted(merged.items()))
    return f"{prefix}\n{source}"


def compile_spec_to_blender_shader(spec: ShaderSpec, key: ShaderKey) -> Any:
    """Build GPUShaderCreateInfo and compile via `gpu.shader.create_from_info`."""
    import gpu  # type: ignore

    info = gpu.types.GPUShaderCreateInfo()
    if spec.typedefs:
        info.typedef_source("\n".join(spec.typedefs))
    for slot, glsl_type, name, qualifiers in spec.storage_bufs:
        info.storage_buf(slot, glsl_type, name, qualifiers=set(qualifiers))
    for slot, glsl_type, name in spec.uniform_bufs:
        info.uniform_buf(slot, glsl_type, name)
    for slot, sampler_type, name in spec.samplers:
        info.sampler(slot, sampler_type, name)
    for slot, fmt, img_type, name, qualifiers in spec.images:
        info.image(slot, fmt, img_type, name, qualifiers=set(qualifiers))
    for p_type, p_name in spec.push_constants:
        info.push_constant(p_type, p_name)

    if spec.stage == "compute":
        gx, gy, gz = spec.local_group_size
        info.local_group_size(gx, gy, gz)
        info.compute_source(_apply_defines(spec.compute_source, spec.defines, key.defines))
    elif spec.stage == "graphics":
        for slot, attr_type, name in spec.vertex_ins:
            info.vertex_in(slot, attr_type, name)
        if spec.interface_vars:
            iface = gpu.types.GPUStageInterfaceInfo(spec.interface_name or f"{key.name}_iface")
            for interp, glsl_type, name in spec.interface_vars:
                getattr(iface, interp)(glsl_type, name)
            info.vertex_out(iface)
        for slot, out_type, name in spec.fragment_outs:
            info.fragment_out(slot, out_type, name)
        if spec.depth_write:
            info.depth_write(spec.depth_write)
        info.vertex_source(_apply_defines(spec.vertex_source, spec.defines, key.defines))
        info.fragment_source(_apply_defines(spec.fragment_source, spec.defines, key.defines))
    else:
        raise ValueError(f"Unsupported shader stage: {spec.stage!r}")

    return gpu.shader.create_from_info(info)


class ShaderLibrary:
    """Thread-local / engine-lifetime shader cache keyed by permutation ShaderKey."""

    def __init__(self, compiler: Callable[[ShaderSpec, ShaderKey], Any] | None = None) -> None:
        self._builders: dict[str, Callable[[ShaderKey], ShaderSpec]] = {}
        self._cache: dict[ShaderKey, Any] = {}
        self._compiler = compiler

    def register(self, name: str, builder: Callable[[ShaderKey], ShaderSpec] | None = None):
        """Register a ShaderSpec builder callable, usable as decorator or direct call."""
        def _attach(fn: Callable[[ShaderKey], ShaderSpec]):
            self._builders[name] = fn
            return fn

        if builder is not None:
            return _attach(builder)
        return _attach

    def get(self, key: ShaderKey) -> Any:
        """Fetch compiled shader from cache, compiling on first miss."""
        cached = self._cache.get(key)
        if cached is not None:
            return cached
        builder = self._builders.get(key.name)
        if builder is None:
            raise KeyError(f"No shader builder registered for {key.name!r}")
        spec = builder(key)
        compiler = self._compiler
        if compiler is None:
            try:
                import gpu  # type: ignore  # noqa: F401
                compiler = compile_spec_to_blender_shader
            except ImportError:
                compiler = lambda s, k: {"key": k, "spec": s}
        compiled = compiler(spec, key)
        self._cache[key] = compiled
        return compiled

    def cached_count(self) -> int:
        return len(self._cache)

    def clear(self) -> None:
        """Drop all cached compiled shaders for safe shutdown."""
        self._cache.clear()
