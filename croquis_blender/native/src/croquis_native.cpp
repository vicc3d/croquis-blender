#include "croquis_native.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <vector>

static_assert(sizeof(CroquisEdgeRecord) == 48, "CroquisEdgeRecord must be 48 bytes");
static_assert(sizeof(CroquisTlasInput) == 112, "CroquisTlasInput must be 112 bytes");
static_assert(sizeof(CroquisTlasGpu) == 112, "CroquisTlasGpu must be 112 bytes");

namespace {

struct HalfEdge {
    uint64_t key;
    uint32_t tri_idx;
};

struct Normal3d {
    double x;
    double y;
    double z;
    bool valid;
};

} // namespace

extern "C" {

CROQUIS_API uint32_t croquis_abi_version(void) {
    return CROQUIS_ABI_VERSION;
}

CROQUIS_API uint64_t croquis_hash_u64(uint64_t key, uint64_t seed) {
    uint64_t x = key ^ (seed + 0x9E3779B97F4A7C15ULL);
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    x = x ^ (x >> 31);
    return x;
}

CROQUIS_API int32_t croquis_extract_mesh_topology(
    const float* vertices_xyz,
    const uint32_t vertex_count,
    const uint32_t* triangles_idx,
    const uint32_t triangle_count,
    const float cos_hard_threshold,
    const float cos_flat_threshold,
    CroquisEdgeRecord* out_edges,
    const uint32_t out_edge_capacity,
    uint32_t* out_edge_count,
    float* out_aabb_min_xyz,
    float* out_aabb_max_xyz
) {
    if (!out_edge_count || !out_aabb_min_xyz || !out_aabb_max_xyz) {
        return -1;
    }
    if ((vertex_count > 0u && !vertices_xyz) || (triangle_count > 0u && !triangles_idx)) {
        return -1;
    }

    if (vertex_count == 0u) {
        out_aabb_min_xyz[0] = out_aabb_min_xyz[1] = out_aabb_min_xyz[2] = 0.0f;
        out_aabb_max_xyz[0] = out_aabb_max_xyz[1] = out_aabb_max_xyz[2] = 0.0f;
    } else {
        float min_x = std::numeric_limits<float>::infinity();
        float min_y = std::numeric_limits<float>::infinity();
        float min_z = std::numeric_limits<float>::infinity();
        float max_x = -std::numeric_limits<float>::infinity();
        float max_y = -std::numeric_limits<float>::infinity();
        float max_z = -std::numeric_limits<float>::infinity();
        for (uint32_t i = 0; i < vertex_count; ++i) {
            const float x = vertices_xyz[i * 3u + 0u];
            const float y = vertices_xyz[i * 3u + 1u];
            const float z = vertices_xyz[i * 3u + 2u];
            if (x < min_x) min_x = x;
            if (y < min_y) min_y = y;
            if (z < min_z) min_z = z;
            if (x > max_x) max_x = x;
            if (y > max_y) max_y = y;
            if (z > max_z) max_z = z;
        }
        out_aabb_min_xyz[0] = min_x;
        out_aabb_min_xyz[1] = min_y;
        out_aabb_min_xyz[2] = min_z;
        out_aabb_max_xyz[0] = max_x;
        out_aabb_max_xyz[1] = max_y;
        out_aabb_max_xyz[2] = max_z;
    }

    if (triangle_count == 0u || vertex_count == 0u) {
        *out_edge_count = 0u;
        return 0;
    }

    std::vector<Normal3d> tri_normals(triangle_count);
    std::vector<HalfEdge> half_edges;
    half_edges.reserve(static_cast<size_t>(triangle_count) * 3u);

    for (uint32_t fi = 0; fi < triangle_count; ++fi) {
        const uint32_t a = triangles_idx[fi * 3u + 0u];
        const uint32_t b = triangles_idx[fi * 3u + 1u];
        const uint32_t c = triangles_idx[fi * 3u + 2u];
        if (a >= vertex_count || b >= vertex_count || c >= vertex_count) {
            return -1;
        }

        const double ax = static_cast<double>(vertices_xyz[a * 3u + 0u]);
        const double ay = static_cast<double>(vertices_xyz[a * 3u + 1u]);
        const double az = static_cast<double>(vertices_xyz[a * 3u + 2u]);
        const double e1x = static_cast<double>(vertices_xyz[b * 3u + 0u]) - ax;
        const double e1y = static_cast<double>(vertices_xyz[b * 3u + 1u]) - ay;
        const double e1z = static_cast<double>(vertices_xyz[b * 3u + 2u]) - az;
        const double e2x = static_cast<double>(vertices_xyz[c * 3u + 0u]) - ax;
        const double e2y = static_cast<double>(vertices_xyz[c * 3u + 1u]) - ay;
        const double e2z = static_cast<double>(vertices_xyz[c * 3u + 2u]) - az;

        const double cx = e1y * e2z - e1z * e2y;
        const double cy = e1z * e2x - e1x * e2z;
        const double cz = e1x * e2y - e1y * e2x;
        const double len = std::sqrt(cx * cx + cy * cy + cz * cz);
        if (len > 1e-12) {
            const double inv = 1.0 / len;
            tri_normals[fi] = Normal3d{cx * inv, cy * inv, cz * inv, true};
        } else {
            tri_normals[fi] = Normal3d{0.0, 0.0, 0.0, false};
        }

        const uint32_t pairs[3][2] = {{a, b}, {b, c}, {c, a}};
        for (int k = 0; k < 3; ++k) {
            const uint32_t u = (pairs[k][0] < pairs[k][1]) ? pairs[k][0] : pairs[k][1];
            const uint32_t v = (pairs[k][0] < pairs[k][1]) ? pairs[k][1] : pairs[k][0];
            if (u != v) {
                const uint64_t key = (static_cast<uint64_t>(u) << 32) | static_cast<uint64_t>(v);
                half_edges.push_back(HalfEdge{key, fi});
            }
        }
    }

    if (half_edges.empty()) {
        *out_edge_count = 0u;
        return 0;
    }

    std::sort(
        half_edges.begin(),
        half_edges.end(),
        [](const HalfEdge& lhs, const HalfEdge& rhs) {
            if (lhs.key != rhs.key) {
                return lhs.key < rhs.key;
            }
            return lhs.tri_idx < rhs.tri_idx;
        }
    );

    uint32_t unique_count = 0u;
    const size_t total_he = half_edges.size();
    for (size_t i = 0; i < total_he;) {
        size_t j = i + 1u;
        while (j < total_he && half_edges[j].key == half_edges[i].key) {
            ++j;
        }
        ++unique_count;
        i = j;
    }

    *out_edge_count = unique_count;
    if (out_edge_capacity < unique_count || !out_edges) {
        return -2;
    }

    const double hard_thr = static_cast<double>(cos_hard_threshold);
    const double flat_thr = static_cast<double>(cos_flat_threshold);

    uint32_t out_idx = 0u;
    for (size_t i = 0; i < total_he;) {
        const uint64_t key = half_edges[i].key;
        size_t j = i + 1u;
        while (j < total_he && half_edges[j].key == key) {
            ++j;
        }
        const size_t count = j - i;
        const uint32_t v0 = static_cast<uint32_t>(key >> 32);
        const uint32_t v1 = static_cast<uint32_t>(key & 0xFFFFFFFFu);
        const uint32_t f0 = half_edges[i].tri_idx;
        const Normal3d& n0 = tri_normals[f0];

        CroquisEdgeRecord rec{};
        rec.v0 = v0;
        rec.v1 = v1;
        rec.face0 = f0;
        rec.n0_x = static_cast<float>(n0.x);
        rec.n0_y = static_cast<float>(n0.y);
        rec.n0_z = static_cast<float>(n0.z);

        if (count == 1u) {
            rec.face1 = 0xFFFFFFFFu;
            rec.n1_x = 0.0f;
            rec.n1_y = 0.0f;
            rec.n1_z = 0.0f;
            rec.flags = CROQUIS_EDGE_BOUNDARY;
        } else {
            const uint32_t f1 = half_edges[i + 1u].tri_idx;
            const Normal3d& n1 = tri_normals[f1];
            rec.face1 = f1;
            rec.n1_x = static_cast<float>(n1.x);
            rec.n1_y = static_cast<float>(n1.y);
            rec.n1_z = static_cast<float>(n1.z);

            uint32_t flags = 0u;
            if (count > 2u) {
                flags |= CROQUIS_EDGE_BOUNDARY | CROQUIS_EDGE_HARD;
            } else if (!n0.valid || !n1.valid) {
                flags |= CROQUIS_EDGE_HARD;
            } else {
                const double dot_val = n0.x * n1.x + n0.y * n1.y + n0.z * n1.z;
                if (dot_val <= hard_thr) {
                    flags |= CROQUIS_EDGE_HARD;
                } else if (dot_val >= flat_thr) {
                    flags |= CROQUIS_EDGE_FLAT;
                }
            }
            rec.flags = flags;
        }

        const uint64_t seed = static_cast<uint64_t>(f0) ^ (static_cast<uint64_t>(v0) * 0x9E3779B97F4A7C15ULL);
        rec.edge_seed = static_cast<uint32_t>(croquis_hash_u64(key, seed));
        out_edges[out_idx++] = rec;
        i = j;
    }

    return 0;
}

CROQUIS_API int32_t croquis_cull_and_pack_tlas(
    const CroquisTlasInput* instances,
    const uint32_t instance_count,
    const float* frustum_planes_24,
    const float* camera_pos_3,
    CroquisTlasGpu* out_visible,
    const uint32_t out_capacity,
    uint32_t* out_visible_count
) {
    if (!out_visible_count || !frustum_planes_24 || !camera_pos_3) {
        return -1;
    }
    if (instance_count == 0u) {
        *out_visible_count = 0u;
        return 0;
    }
    if (!instances) {
        return -1;
    }

    const float cam_x = camera_pos_3[0];
    const float cam_y = camera_pos_3[1];
    const float cam_z = camera_pos_3[2];

    uint32_t visible = 0u;
    for (uint32_t i = 0u; i < instance_count; ++i) {
        const CroquisTlasInput& in = instances[i];

        const float cx = 0.5f * (in.local_min[0] + in.local_max[0]);
        const float cy = 0.5f * (in.local_min[1] + in.local_max[1]);
        const float cz = 0.5f * (in.local_min[2] + in.local_max[2]);
        const float ex = 0.5f * (in.local_max[0] - in.local_min[0]);
        const float ey = 0.5f * (in.local_max[1] - in.local_min[1]);
        const float ez = 0.5f * (in.local_max[2] - in.local_min[2]);

        const float* m = in.model;
        const float wcx = m[0] * cx + m[1] * cy + m[2] * cz + m[3];
        const float wcy = m[4] * cx + m[5] * cy + m[6] * cz + m[7];
        const float wcz = m[8] * cx + m[9] * cy + m[10] * cz + m[11];

        const float wex = std::fabs(m[0]) * ex + std::fabs(m[1]) * ey + std::fabs(m[2]) * ez;
        const float wey = std::fabs(m[4]) * ex + std::fabs(m[5]) * ey + std::fabs(m[6]) * ez;
        const float wez = std::fabs(m[8]) * ex + std::fabs(m[9]) * ey + std::fabs(m[10]) * ez;

        bool culled = false;
        for (int p = 0; p < 6; ++p) {
            const float nx = frustum_planes_24[p * 4 + 0];
            const float ny = frustum_planes_24[p * 4 + 1];
            const float nz = frustum_planes_24[p * 4 + 2];
            const float pd = frustum_planes_24[p * 4 + 3];
            const float signed_dist = nx * wcx + ny * wcy + nz * wcz + pd;
            const float radius = std::fabs(nx) * wex + std::fabs(ny) * wey + std::fabs(nz) * wez;
            if (signed_dist + radius < 0.0f) {
                culled = true;
                break;
            }
        }
        if (culled) {
            continue;
        }

        if (out_visible && visible < out_capacity) {
            CroquisTlasGpu dst{};
            for (int r = 0; r < 4; ++r) {
                for (int c = 0; c < 4; ++c) {
                    dst.model_col[c * 4 + r] = m[r * 4 + c];
                }
            }
            dst.world_min[0] = wcx - wex;
            dst.world_min[1] = wcy - wey;
            dst.world_min[2] = wcz - wez;
            dst.object_id = in.object_id;
            dst.world_max[0] = wcx + wex;
            dst.world_max[1] = wcy + wey;
            dst.world_max[2] = wcz + wez;
            dst.material_id = in.material_id;
            dst.blas_index = in.blas_index;
            dst.instance_index = i;

            const float dx = wcx - cam_x;
            const float dy = wcy - cam_y;
            const float dz = wcz - cam_z;
            const float dist = std::sqrt(dx * dx + dy * dy + dz * dz);
            dst.distance_to_cam = dist;

            float fade = 1.0f;
            if (in.fade_end > in.fade_start) {
                float t = (dist - in.fade_start) / (in.fade_end - in.fade_start);
                t = std::max(0.0f, std::min(1.0f, t));
                fade = 1.0f - t;
            }
            dst.lod_fade = fade;
            out_visible[visible] = dst;
        }
        ++visible;
    }

    *out_visible_count = visible;
    if (visible > out_capacity || !out_visible) {
        return -2;
    }
    return 0;
}

} // extern "C"
