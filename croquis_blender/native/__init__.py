"""Optional C++20 native accelerator package with pure Python/NumPy parity fallback."""

from .loader import (
    CROQUIS_ABI_VERSION,
    EDGE_FLAG_BOUNDARY,
    EDGE_FLAG_FLAT,
    EDGE_FLAG_HARD,
    EDGE_RECORD_DTYPE,
    NATIVE_AVAILABLE,
    TLAS_GPU_DTYPE,
    TLAS_INPUT_DTYPE,
    cull_and_pack_tlas,
    extract_mesh_topology,
    hash_u64,
    load_native,
    native_abi_version,
    native_library_path,
)

__all__ = [
    "CROQUIS_ABI_VERSION",
    "EDGE_FLAG_BOUNDARY",
    "EDGE_FLAG_FLAT",
    "EDGE_FLAG_HARD",
    "EDGE_RECORD_DTYPE",
    "NATIVE_AVAILABLE",
    "TLAS_GPU_DTYPE",
    "TLAS_INPUT_DTYPE",
    "cull_and_pack_tlas",
    "extract_mesh_topology",
    "hash_u64",
    "load_native",
    "native_abi_version",
    "native_library_path",
]
