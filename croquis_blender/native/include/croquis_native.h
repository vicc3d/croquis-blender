#ifndef CROQUIS_NATIVE_H
#define CROQUIS_NATIVE_H

#include <stdint.h>

#if defined(_WIN32) || defined(__CYGWIN__)
#  ifdef CROQUIS_NATIVE_EXPORTS
#    define CROQUIS_API __declspec(dllexport)
#  else
#    define CROQUIS_API __declspec(dllimport)
#  endif
#else
#  define CROQUIS_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define CROQUIS_ABI_VERSION 1u

#define CROQUIS_EDGE_BOUNDARY 1u
#define CROQUIS_EDGE_HARD     2u
#define CROQUIS_EDGE_FLAT     4u

typedef struct CroquisEdgeRecord {
    uint32_t v0;
    uint32_t v1;
    uint32_t face0;
    uint32_t face1;
    float n0_x;
    float n0_y;
    float n0_z;
    uint32_t flags;
    float n1_x;
    float n1_y;
    float n1_z;
    uint32_t edge_seed;
} CroquisEdgeRecord;

typedef struct CroquisTlasInput {
    float model[16];          /* Row-major 4x4 transform */
    float local_min[3];
    float local_max[3];
    uint32_t object_id;
    uint32_t material_id;
    uint32_t blas_index;
    uint32_t instance_flags;
    float fade_start;
    float fade_end;
} CroquisTlasInput;

typedef struct CroquisTlasGpu {
    float model_col[16];      /* Column-major 4x4 transform ready for GLSL std430 mat4 */
    float world_min[3];
    uint32_t object_id;
    float world_max[3];
    uint32_t material_id;
    uint32_t blas_index;
    uint32_t instance_index;
    float distance_to_cam;
    float lod_fade;
} CroquisTlasGpu;

CROQUIS_API uint32_t croquis_abi_version(void);

CROQUIS_API uint64_t croquis_hash_u64(uint64_t key, uint64_t seed);

CROQUIS_API int32_t croquis_extract_mesh_topology(
    const float* vertices_xyz,
    uint32_t vertex_count,
    const uint32_t* triangles_idx,
    uint32_t triangle_count,
    float cos_hard_threshold,
    float cos_flat_threshold,
    CroquisEdgeRecord* out_edges,
    uint32_t out_edge_capacity,
    uint32_t* out_edge_count,
    float* out_aabb_min_xyz,
    float* out_aabb_max_xyz
);

CROQUIS_API int32_t croquis_cull_and_pack_tlas(
    const CroquisTlasInput* instances,
    uint32_t instance_count,
    const float* frustum_planes_24,
    const float* camera_pos_3,
    CroquisTlasGpu* out_visible,
    uint32_t out_capacity,
    uint32_t* out_visible_count
);

#ifdef __cplusplus
}
#endif

#endif /* CROQUIS_NATIVE_H */
