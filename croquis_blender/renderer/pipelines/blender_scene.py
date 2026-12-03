"""Incremental Blender depsgraph -> Next-Gen BLAS/TLAS/Material/FrameInput bridge."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Sequence
import numpy as np

from ..passes.contour import ContourEdgeGroup
from ..passes.gbuffer import GBufferDrawGroup
from ..passes.glsl_common import (
    EDGE_FLAG_BOUNDARY,
    EDGE_FLAG_HARD,
    EDGE_FLAG_MATERIAL_SEAM,
    FlatMeshBatch,
    LineStyleParams,
    build_flat_mesh_batch,
    mark_material_seam_edges,
    pack_material_table,
)
from ..passes.paper_composite import PaperCompositeParams
from ..passes.phase4_pipeline import Phase4FrameInput
from ..passes.regional_shading import RegionalStyleParams
from ..rhi.resource_pool import BufferDesc, PooledBuffer, ResourcePool
from ..scene.blas_pool import BlasEntry, BlasPool
from ..scene.tlas import TlasInstance, TlasPackResult, TlasScene, extract_frustum_planes

_SUPPORTED_OBJ_TYPES = {"MESH", "CURVE", "SURFACE", "META", "FONT"}
_KNOWN_NON_GEOMETRY_KINDS = {
    "Camera",
    "Light",
    "Material",
    "Image",
    "Scene",
    "Collection",
    "World",
    "Texture",
    "ShaderNodeTree",
    "CompositorNodeTree",
}


@dataclass
class _CachedMeshPayload:
    mesh_key: str
    version: int
    blas: BlasEntry
    batch: FlatMeshBatch
    max_mat_index: int
    cutouts: tuple[int, ...]


def _ptr_of(value: Any) -> int:
    if value is None:
        return 0
    try:
        return int(value.as_pointer())
    except (AttributeError, ReferenceError):
        return id(value)


def _mesh_arr(coll: Any, attr: str, n: int, width: int, dtype: Any) -> np.ndarray:
    out = np.empty(n * width, dtype=dtype)
    if n:
        coll.foreach_get(attr, out)
    return out.reshape(n, width) if width > 1 else out


def _aabb_corners(bmin: np.ndarray, bmax: np.ndarray) -> np.ndarray:
    return np.array(
        [[x, y, z] for x in (bmin[0], bmax[0]) for y in (bmin[1], bmax[1]) for z in (bmin[2], bmax[2])],
        dtype=np.float64,
    )


def _compute_world_aabb_and_main_angle(
    instances: Sequence[TlasInstance],
    mesh_cache: dict[Any, _CachedMeshPayload],
    by_key: dict[str, _CachedMeshPayload],
) -> tuple[tuple[float, float, float], tuple[float, float, float], float]:
    if not instances:
        return (-1.0, -1.0, -1.0), (1.0, 1.0, 1.0), 0.0

    mins: list[np.ndarray] = []
    maxs: list[np.ndarray] = []
    sin_acc = 0.0
    cos_acc = 0.0
    edge_mask_wanted = EDGE_FLAG_BOUNDARY | EDGE_FLAG_HARD | EDGE_FLAG_MATERIAL_SEAM

    for inst in instances:
        payload = by_key.get(inst.mesh_key)
        if payload is None:
            continue
        blas = payload.blas
        bmin = np.asarray(blas.aabb_min, dtype=np.float64)
        bmax = np.asarray(blas.aabb_max, dtype=np.float64)
        c = 0.5 * (bmin + bmax)
        e = 0.5 * (bmax - bmin)
        m = np.asarray(inst.model_matrix, dtype=np.float64).reshape(4, 4)
        lin = m[:3, :3]
        wc = lin @ c + m[:3, 3]
        we = np.abs(lin) @ e
        mins.append(wc - we)
        maxs.append(wc + we)

        if blas.edge_count > 0 and blas.vertex_count > 0:
            edges = blas.edges
            sel = (edges["flags"] & np.uint32(edge_mask_wanted)) != 0
            if np.any(sel):
                v0 = edges["v0"][sel]
                v1 = edges["v1"][sel]
                local_d = (blas.vertices[v1] - blas.vertices[v0]).astype(np.float64)
                world_d = local_d @ lin.T
                lens = np.linalg.norm(world_d, axis=1)
                level = (lens > 1e-6) & (np.abs(world_d[:, 2]) < 0.05 * np.maximum(lens, 1e-9))
                if np.any(level):
                    wd = world_d[level]
                    w = np.hypot(wd[:, 0], wd[:, 1])
                    ang4 = np.arctan2(wd[:, 1], wd[:, 0]) * 4.0
                    sin_acc += float((w * np.sin(ang4)).sum())
                    cos_acc += float((w * np.cos(ang4)).sum())

    if not mins:
        return (-1.0, -1.0, -1.0), (1.0, 1.0, 1.0), 0.0
    w_min = np.min(np.stack(mins, axis=0), axis=0)
    w_max = np.max(np.stack(maxs, axis=0), axis=0)
    main_angle = 0.25 * math.atan2(sin_acc, cos_acc) if (abs(sin_acc) + abs(cos_acc)) > 1e-9 else 0.0
    return (
        (float(w_min[0]), float(w_min[1]), float(w_min[2])),
        (float(w_max[0]), float(w_max[1]), float(w_max[2])),
        float(main_angle),
    )


class BlenderSceneBridge:
    """Keeps BLAS/TLAS/material GPU buffers synced incrementally across Blender depsgraph updates."""

    def __init__(self, resource_pool: ResourcePool | None = None) -> None:
        self._pool = resource_pool or ResourcePool()
        self.blas_pool = BlasPool(self._pool)
        self.tlas_scene = TlasScene(self.blas_pool, self._pool)
        self._shadow_tlas_scene = TlasScene(self.blas_pool, self._pool)
        self._image_colours: Any = None

        self._mesh_cache: dict[tuple[Any, ...], _CachedMeshPayload] = {}
        self._mesh_by_key: dict[str, _CachedMeshPayload] = {}
        self._version_counter = 1

        self._geometry_dirty = True
        self._instances_dirty = True
        self._materials_dirty = True
        self._sun_dirty = True
        self._dirty_mesh_ptrs: set[int] = set()
        self._dirty_obj_ptrs: set[int] = set()
        self._synced_once = False
        self._scene_revision = 1

        self._sorted_instances: list[TlasInstance] = []
        self._unique_mesh_keys: list[str] = []
        self._shadow_pack: TlasPackResult | None = None
        self._full_draw_groups: tuple[GBufferDrawGroup, ...] = ()
        self._full_edge_groups: tuple[ContourEdgeGroup, ...] = ()
        self._material_buffer: PooledBuffer | None = None
        self._material_cap = 0

        self._model_aabb_min: tuple[float, float, float] = (-1.0, -1.0, -1.0)
        self._model_aabb_max: tuple[float, float, float] = (1.0, 1.0, 1.0)
        self._ground_z = 0.0
        self._ground_main_angle = 0.0
        self._sun_dir: tuple[float, float, float] | None = None

        self.sync_full_count = 0
        self.sync_fast_path_count = 0
        self.sync_sun_only_count = 0

    @property
    def is_dirty(self) -> bool:
        return (
            not self._synced_once
            or self._geometry_dirty
            or self._instances_dirty
            or self._materials_dirty
            or self._sun_dirty
        )

    @property
    def scene_revision(self) -> int:
        return self._scene_revision

    def mark_all_dirty(self) -> None:
        self._geometry_dirty = True
        self._instances_dirty = True
        self._materials_dirty = True
        self._sun_dirty = True
        self._dirty_mesh_ptrs.clear()
        self._dirty_obj_ptrs.clear()
        self._scene_revision += 1

    def mark_depsgraph_updates(self, updates: Sequence[Any]) -> None:
        """Classify Blender DepsgraphUpdates; camera/scene edits leave geometry/BLAS untouched."""
        updates_tuple = tuple(updates or ())
        if not updates_tuple:
            return

        flush_all = False
        material_refresh = False
        shading_meshes: set[int] = set()
        geometry_meshes: set[int] = set()

        for upd in updates_tuple:
            item = getattr(upd, "id", None)
            if item is None:
                flush_all = True
                continue
            kind = getattr(getattr(item, "bl_rna", None), "identifier", "")
            if kind in {"Material", "ShaderNodeTree", "Texture"}:
                material_refresh = True
            elif kind == "Mesh":
                mid = _ptr_of(getattr(item, "original", item))
                if getattr(upd, "is_updated_geometry", False):
                    geometry_meshes.add(mid)
                elif getattr(upd, "is_updated_shading", False):
                    shading_meshes.add(mid)

        skip_mat_shading = bool(material_refresh and shading_meshes and not geometry_meshes)
        changed = False

        for upd in updates_tuple:
            item = getattr(upd, "id", None)
            if item is None:
                flush_all = True
                continue
            kind = getattr(getattr(item, "bl_rna", None), "identifier", "")
            if kind == "Image":
                if self._image_colours is not None:
                    self._image_colours.clear()
                self._materials_dirty = True
                changed = True
                continue
            if kind == "Light":
                self._sun_dirty = True
                changed = True
                continue
            if kind in {"Material", "ShaderNodeTree", "Texture"}:
                self._materials_dirty = True
                changed = True
                continue
            if kind in {"Camera", "Scene", "Collection", "World", "CompositorNodeTree"}:
                continue
            if kind not in {"Object", "Mesh"} | _KNOWN_NON_GEOMETRY_KINDS:
                flush_all = True
                continue

            if kind == "Object":
                is_geom = bool(getattr(upd, "is_updated_geometry", True))
                is_shade = bool(getattr(upd, "is_updated_shading", True))
                is_xform = bool(getattr(upd, "is_updated_transform", False))
                if is_xform and not is_geom and not is_shade:
                    self._instances_dirty = True
                    changed = True
                    continue
                orig = getattr(item, "original", item)
                orig_type = getattr(orig, "type", "")
                if orig_type == "LIGHT":
                    self._sun_dirty = True
                    changed = True
                    continue
                if orig_type == "CAMERA":
                    continue
                if skip_mat_shading and not is_xform and is_shade:
                    data = getattr(orig, "data", None)
                    data_id = _ptr_of(getattr(data, "original", data)) if data is not None else 0
                    if data_id in shading_meshes:
                        self._materials_dirty = True
                        changed = True
                        continue
                self._dirty_obj_ptrs.add(_ptr_of(orig))
                self._geometry_dirty = True
                self._instances_dirty = True
                self._materials_dirty = True
                changed = True
            elif kind == "Mesh":
                orig = getattr(item, "original", item)
                mid = _ptr_of(orig)
                if skip_mat_shading and mid in shading_meshes:
                    self._materials_dirty = True
                    changed = True
                    continue
                self._dirty_mesh_ptrs.add(mid)
                self._geometry_dirty = True
                self._instances_dirty = True
                self._materials_dirty = True
                changed = True

        if flush_all:
            self.mark_all_dirty()
        elif changed:
            self._scene_revision += 1

    def _upload_materials(self, materials: Sequence[tuple[tuple[float, float, float] | None, float | None]]) -> PooledBuffer:
        arr = pack_material_table(materials)
        byte_len = max(64, int(arr.nbytes))
        raw_u32 = arr.view(np.uint32)
        if self._material_buffer is not None and self._material_cap >= byte_len:
            self._material_buffer.handle.update(raw_u32)
            return self._material_buffer
        if self._material_buffer is not None:
            self._pool.release_buffer(self._material_buffer)
        self._material_buffer = self._pool.acquire_buffer(
            BufferDesc(byte_len, usage="storage", element_stride=32, exact_size=False, label="p4_materials"),
            initial_data=raw_u32,
            persistent=True,
        )
        self._material_cap = self._material_buffer.allocated_bytes
        return self._material_buffer

    def _build_groups_from_packed(
        self,
        packed_gpu: np.ndarray,
        unique_keys: Sequence[str],
    ) -> tuple[tuple[GBufferDrawGroup, ...], tuple[ContourEdgeGroup, ...]]:
        n = len(packed_gpu)
        if n == 0 or not unique_keys:
            return (), ()
        bidxs = packed_gpu["blas_index"]
        changes = np.flatnonzero(bidxs[1:] != bidxs[:-1]) + 1
        starts = np.concatenate(([0], changes))
        ends = np.concatenate((changes, [n]))
        dgroups: list[GBufferDrawGroup] = []
        egroups: list[ContourEdgeGroup] = []
        for s0, s1 in zip(starts.tolist(), ends.tolist()):
            bidx = int(bidxs[s0])
            mkey = unique_keys[bidx]
            payload = self._mesh_by_key.get(mkey)
            if payload is None:
                continue
            cnt = int(s1 - s0)
            if payload.batch.batch is not None:
                dgroups.append(GBufferDrawGroup(payload.batch, s0, cnt))
            if payload.blas.edge_count > 0 and payload.blas.edge_buffer is not None:
                egroups.append(ContourEdgeGroup(payload.blas, s0, cnt, payload.blas.edge_buffer))
        return tuple(dgroups), tuple(egroups)

    @staticmethod
    def _extract_sun_dir(scene: Any) -> tuple[float, float, float] | None:
        from ...scene_view import _Sun

        return _Sun(scene).croquis_sun()

    def _build_mesh_payload(
        self,
        cache_key: tuple[Any, ...],
        mesh_key: str,
        mesh: Any,
        cutouts: tuple[int, ...],
    ) -> _CachedMeshPayload | None:
        nv = len(mesh.vertices)
        co = _mesh_arr(mesh.vertices, "co", nv, 3, np.float32)
        mesh.calc_loop_triangles()
        nt = len(mesh.loop_triangles)
        if nv == 0 or nt == 0:
            return None
        tv = _mesh_arr(mesh.loop_triangles, "vertices", nt, 3, np.int32)
        tmat = _mesh_arr(mesh.loop_triangles, "material_index", nt, 1, np.int32)
        tpoly = _mesh_arr(mesh.loop_triangles, "polygon_index", nt, 1, np.int32)
        pmat = _mesh_arr(mesh.polygons, "material_index", len(mesh.polygons), 1, np.int32)

        if cutouts:
            hidden = np.isin(pmat, cutouts)
            if hidden.any() and len(tv):
                keep = ~hidden[tpoly]
                tv = tv[keep]
                tmat = tmat[keep]
        if len(tv) == 0:
            return None

        self._version_counter += 1
        version = self._version_counter
        blas = self.blas_pool.get_or_build(
            mesh_key,
            version,
            co,
            tv,
            upload_to_gpu=False,
        )

        # Apply material seam edges and explicit Blender sharp_edge marks
        edges = mark_material_seam_edges(blas.edges, tmat)
        ne = len(mesh.edges)
        sharp_attr = mesh.attributes.get("sharp_edge")
        if sharp_attr is not None and sharp_attr.domain == "EDGE" and ne > 0 and len(edges) > 0:
            sharp = np.zeros(ne, dtype=bool)
            sharp_attr.data.foreach_get("value", sharp)
            if sharp.any():
                ev = _mesh_arr(mesh.edges, "vertices", ne, 2, np.int32)
                pairs = ev[sharp]
                su = np.minimum(pairs[:, 0], pairs[:, 1]).astype(np.uint64)
                sv = np.maximum(pairs[:, 0], pairs[:, 1]).astype(np.uint64)
                sharp_keys = np.unique((su << np.uint64(32)) | sv)
                eu = np.minimum(edges["v0"], edges["v1"]).astype(np.uint64)
                ev_arr = np.maximum(edges["v0"], edges["v1"]).astype(np.uint64)
                edge_keys = (eu << np.uint64(32)) | ev_arr
                edges["flags"][np.isin(edge_keys, sharp_keys)] |= np.uint32(EDGE_FLAG_HARD)

        self.blas_pool.replace_edges(blas, edges)
        self.blas_pool.ensure_uploaded(blas)
        batch = build_flat_mesh_batch(blas, tri_material_ids=tmat)
        max_mat_idx = int(tmat.max()) if len(tmat) else 0
        payload = _CachedMeshPayload(
            mesh_key=mesh_key,
            version=version,
            blas=blas,
            batch=batch,
            max_mat_index=max_mat_idx,
            cutouts=cutouts,
        )
        old = self._mesh_cache.get(cache_key)
        if old is not None and old.batch is not payload.batch:
            old.batch.close()
        self._mesh_cache[cache_key] = payload
        self._mesh_by_key[mesh_key] = payload
        return payload

    def sync(self, depsgraph: Any, scene: Any) -> bool:
        """Synchronize Blender depsgraph -> BLAS/TLAS/Materials incrementally.

        Returns True when GPU scene tables were modified, False on zero-work fast path.
        """
        if not self.is_dirty:
            self.sync_fast_path_count += 1
            return False

        if (
            self._synced_once
            and self._sun_dirty
            and not self._geometry_dirty
            and not self._instances_dirty
            and not self._materials_dirty
        ):
            self._sun_dir = self._extract_sun_dir(scene)
            self._sun_dirty = False
            self.sync_sun_only_count += 1
            return False

        from ...scene_materials import DEFAULT_FACE_COLOR, ImageColourCache, material_colour
        from ...scene_view import cutout_slots, see_through

        if self._image_colours is None:
            self._image_colours = ImageColourCache()
        self._image_colours.begin_capture()

        if self._dirty_mesh_ptrs or self._dirty_obj_ptrs:
            pass  # Individual caches invalidated selectively below

        instances: list[TlasInstance] = []
        materials: list[tuple[tuple[float, float, float] | None, float | None]] = []
        used_keys: set[str] = set()

        for inst in depsgraph.object_instances:
            obj = inst.object
            if obj.type not in _SUPPORTED_OBJ_TYPES:
                continue
            if see_through(obj):
                continue

            is_mesh = obj.type == "MESH"
            orig_obj = getattr(obj, "original", obj)
            obj_ptr = _ptr_of(orig_obj)
            mesh_data = getattr(obj, "data", None)
            data_ptr = _ptr_of(getattr(mesh_data, "original", mesh_data)) if mesh_data is not None else 0

            try:
                mesh = obj.data if is_mesh else obj.to_mesh()
            except RuntimeError:
                continue
            if mesh is None:
                continue

            try:
                cutouts = tuple(sorted(int(s) for s in cutout_slots(obj, mesh)))
                if is_mesh and not bool(getattr(obj, "is_instancer", False)):
                    cache_key = ("mesh", data_ptr, _ptr_of(mesh), cutouts)
                    mesh_key = f"m_{data_ptr}_{_ptr_of(mesh)}_{cutouts}"
                    need_rebuild = (
                        cache_key not in self._mesh_cache
                        or data_ptr in self._dirty_mesh_ptrs
                        or obj_ptr in self._dirty_obj_ptrs
                    )
                else:
                    cache_key = ("eval", obj_ptr, _ptr_of(mesh), cutouts)
                    mesh_key = f"e_{obj_ptr}_{_ptr_of(mesh)}_{cutouts}"
                    need_rebuild = (
                        cache_key not in self._mesh_cache
                        or obj_ptr in self._dirty_obj_ptrs
                        or not is_mesh
                    )

                if need_rebuild:
                    payload = self._build_mesh_payload(cache_key, mesh_key, mesh, cutouts)
                else:
                    payload = self._mesh_cache.get(cache_key)

                if payload is None:
                    continue

                slots = [ms.material for ms in obj.material_slots] or list(mesh.materials)
                mat_base = len(materials)
                if slots:
                    for mt in slots:
                        col = material_colour(mt, self._image_colours)
                        materials.append((col if col is not None else DEFAULT_FACE_COLOR, None))
                else:
                    materials.append((DEFAULT_FACE_COLOR, None))

                need_slots = payload.max_mat_index + 1
                while len(materials) - mat_base < need_slots:
                    materials.append(materials[-1])

                matrix = np.array(inst.matrix_world, dtype=np.float32).reshape(4, 4)
                instances.append(
                    TlasInstance(
                        mesh_key=payload.mesh_key,
                        model_matrix=matrix,
                        object_id=obj_ptr & 0xFFFFFFFF,
                        material_id=mat_base,
                    )
                )
                used_keys.add(payload.mesh_key)
            finally:
                if not is_mesh:
                    obj.to_mesh_clear()

        # Sort by mesh_key so same-BLAS instances stay contiguous after culling
        instances.sort(key=lambda it: it.mesh_key)
        self._sorted_instances = instances
        self._unique_mesh_keys = list(dict.fromkeys(it.mesh_key for it in instances))

        self.tlas_scene.set_instances(instances)
        self._shadow_tlas_scene.set_instances(instances)
        self._shadow_pack = self._shadow_tlas_scene.cull_and_pack(
            frustum_planes=None,
            upload_to_gpu=True,
        )
        self._full_draw_groups, self._full_edge_groups = (
            self._build_groups_from_packed(self._shadow_pack.packed_gpu, self._unique_mesh_keys)
            if self._shadow_pack.visible_count > 0
            else ((), ())
        )
        self._material_buffer = self._upload_materials(materials)

        (
            self._model_aabb_min,
            self._model_aabb_max,
            self._ground_main_angle,
        ) = _compute_world_aabb_and_main_angle(instances, self._mesh_cache, self._mesh_by_key)
        self._ground_z = float(self._model_aabb_min[2])
        self._sun_dir = self._extract_sun_dir(scene)

        self._geometry_dirty = False
        self._instances_dirty = False
        self._materials_dirty = False
        self._sun_dirty = False
        self._dirty_mesh_ptrs.clear()
        self._dirty_obj_ptrs.clear()
        self._synced_once = True
        self.sync_full_count += 1
        return True

    def build_frame_input(
        self,
        *,
        width: int,
        height: int,
        camera: Any,
        settings: dict[str, Any],
        transparent: bool = False,
        output_linear: bool = True,
        shadow_map_size: int = 1024,
        custom_paper_rgba: np.ndarray | None = None,
        custom_paper_token: Any = None,
    ) -> Phase4FrameInput:
        """Build Phase4FrameInput with per-camera frustum culling (zero BLAS rebuild)."""
        proj = np.asarray(camera.projection_matrix().m, dtype=np.float64).reshape(4, 4)
        view = np.asarray(camera.view_matrix().m, dtype=np.float64).reshape(4, 4)
        vp_gl = np.ascontiguousarray(proj @ view, dtype=np.float32)

        eye_v = camera.eye()
        fwd_v = camera.forward()
        up_v = camera.up_vector()
        cam_pos = (float(eye_v.x()), float(eye_v.y()), float(eye_v.z()))
        cam_fwd = (float(fwd_v.x()), float(fwd_v.y()), float(fwd_v.z()))
        cam_up = (float(up_v.x()), float(up_v.y()), float(up_v.z()))

        bmin = np.asarray(self._model_aabb_min, dtype=np.float64)
        bmax = np.asarray(self._model_aabb_max, dtype=np.float64)
        fwd_arr = np.asarray(cam_fwd, dtype=np.float64)
        eye_arr = np.asarray(cam_pos, dtype=np.float64)
        if self._sorted_instances:
            corners = _aabb_corners(bmin, bmax)
            d_proj = (corners - eye_arr) @ fwd_arr
            d_mid = max(float(0.5 * (d_proj.min() + d_proj.max())), 1e-3)
        else:
            d_mid = 10.0
        tgt = eye_arr + fwd_arr * d_mid
        cam_target = (float(tgt[0]), float(tgt[1]), float(tgt[2]))

        style = RegionalStyleParams.from_preset_dict(settings)
        line_style = LineStyleParams.from_preset_dict(settings)
        paper = PaperCompositeParams.from_preset_dict(
            settings,
            transparent=transparent,
            output_linear=output_linear,
        )

        if not self._sorted_instances or self._shadow_pack is None:
            return Phase4FrameInput(
                width=width,
                height=height,
                view_proj_gl=vp_gl,
                cam_pos=cam_pos,
                cam_target=cam_target,
                cam_forward=cam_fwd,
                cam_up=cam_up,
                perspective=bool(camera.perspective),
                model_aabb_min=self._model_aabb_min,
                model_aabb_max=self._model_aabb_max,
                tlas_buffer=None,
                material_buffer=self._material_buffer,
                draw_groups=(),
                edge_groups=(),
                style=style,
                line_style=line_style,
                sun_dir=self._sun_dir,
                ground_z=self._ground_z,
                shadow_map_size=shadow_map_size,
                paper=paper,
                custom_paper_rgba=custom_paper_rgba,
                custom_paper_token=custom_paper_token,
                ground_main_angle=self._ground_main_angle,
            )

        planes = extract_frustum_planes(vp_gl)
        vis_pack = self.tlas_scene.cull_and_pack(
            frustum_planes=planes,
            camera_pos=cam_pos,
            upload_to_gpu=True,
        )
        if vis_pack.visible_count == self._shadow_pack.visible_count:
            vis_buf = self._shadow_pack.gpu_buffer
            draw_groups = self._full_draw_groups
            edge_groups = self._full_edge_groups
        elif vis_pack.visible_count > 0:
            vis_buf = vis_pack.gpu_buffer
            draw_groups, edge_groups = self._build_groups_from_packed(
                vis_pack.packed_gpu,
                self._unique_mesh_keys,
            )
        else:
            vis_buf = None
            draw_groups = ()
            edge_groups = ()

        return Phase4FrameInput(
            width=width,
            height=height,
            view_proj_gl=vp_gl,
            cam_pos=cam_pos,
            cam_target=cam_target,
            cam_forward=cam_fwd,
            cam_up=cam_up,
            perspective=bool(camera.perspective),
            model_aabb_min=self._model_aabb_min,
            model_aabb_max=self._model_aabb_max,
            tlas_buffer=vis_buf,
            material_buffer=self._material_buffer,
            draw_groups=draw_groups,
            edge_groups=edge_groups,
            style=style,
            line_style=line_style,
            sun_dir=self._sun_dir,
            ground_z=self._ground_z,
            shadow_map_size=shadow_map_size,
            paper=paper,
            shadow_tlas_buffer=self._shadow_pack.gpu_buffer,
            shadow_draw_groups=self._full_draw_groups,
            custom_paper_rgba=custom_paper_rgba,
            custom_paper_token=custom_paper_token,
            ground_main_angle=self._ground_main_angle,
        )

    def stats(self) -> dict[str, Any]:
        bstats = self.blas_pool.stats()
        return {
            "instances": len(self._sorted_instances),
            "cached_meshes": len(self._mesh_cache),
            "blas_entries": bstats["entries"],
            "blas_hits": bstats["hits"],
            "blas_misses": bstats["misses"],
            "sync_full_count": self.sync_full_count,
            "sync_fast_path_count": self.sync_fast_path_count,
            "sync_sun_only_count": self.sync_sun_only_count,
            "scene_revision": self._scene_revision,
        }

    def close(self) -> None:
        for payload in self._mesh_cache.values():
            payload.batch.close()
        self._mesh_cache.clear()
        self._mesh_by_key.clear()
        if self._material_buffer is not None:
            self._pool.release_buffer(self._material_buffer)
            self._material_buffer = None
            self._material_cap = 0
        self.tlas_scene.clear()
        self._shadow_tlas_scene.clear()
        self.blas_pool.clear()
        if self._image_colours is not None:
            self._image_colours.clear()
            self._image_colours = None
        self._sorted_instances.clear()
        self._unique_mesh_keys.clear()
        self._shadow_pack = None
        self._full_draw_groups = ()
        self._full_edge_groups = ()
        self._synced_once = False
