"""Croquis render engine with explicit CPU and hybrid processing modes."""
from __future__ import annotations

import os
import time
import weakref
from types import SimpleNamespace

import bpy
import numpy as np

from . import ops, props, scene_view as sv
from .core import paper as pp
from .rendering import create_renderer
from .rendering.contracts import RenderRequest
from .rendering.gpu.present import ViewportPresenter

_instances = weakref.WeakSet()
_resources = weakref.WeakSet()
_compatible_panels = []
_VIEW_CALLBACK_BUDGET_MS = 4.0


class _Resources:
    """Keep cleanup independent of a RenderEngine's transient RNA wrapper."""

    def __init__(self, renderer, geometry):
        self.renderer, self.geometry = renderer, geometry
        self.presenter = ViewportPresenter()
        self.nextgen = None
        self.job = None
        self.redraw_timer = None
        self.closed = False
        _resources.add(self)

    def request_redraw(self, engine):
        """Request the next pass after Blender has finished this draw.

        Region.tag_redraw() inside view_draw can be consumed by the current
        draw. A deferred engine notification also advances an idle viewport.
        Weak references keep the timer from retaining a closed render engine.
        """
        if self.closed or self.redraw_timer is not None:
            return
        owner_ref, engine_ref = weakref.ref(self), weakref.ref(engine)

        def redraw():
            owner, current = owner_ref(), engine_ref()
            if owner is None:
                return None
            owner.redraw_timer = None
            if owner.closed or current is None:
                return None
            try:
                current.tag_redraw()
            except ReferenceError:
                pass
            return None

        self.redraw_timer = redraw
        bpy.app.timers.register(redraw, first_interval=.01)

    def close(self):
        if self.closed:
            return
        self.closed = True
        if self.redraw_timer is not None:
            if bpy.app.timers.is_registered(self.redraw_timer):
                bpy.app.timers.unregister(self.redraw_timer)
            self.redraw_timer = None
        if self.job is not None:
            self.job.close()
            self.job = None
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None
        if self.nextgen is not None:
            self.nextgen.close()
            self.nextgen = None
        self.presenter.close()
        self.geometry.clear()

    def __del__(self):
        self.close()


@bpy.app.handlers.persistent
def _close_sessions(*_args):
    for resources in list(_resources):
        resources.close()


def _use_nextgen_viewport(scene) -> bool:
    override = os.environ.get("CROQUIS_NEXTGEN_ENGINE", "").strip().lower()
    if override in {"1", "true", "yes", "on", "nextgen"}:
        return True
    if override in {"0", "false", "no", "off", "legacy"}:
        return False
    croquis = getattr(scene, "croquis", None)
    return getattr(croquis, "renderer_backend", "legacy") == "nextgen"


def _srgb_to_linear(rgb):
    rgb = np.asarray(rgb, dtype=np.float32)
    return np.where(rgb <= 0.04045, rgb / 12.92,
                    ((rgb + 0.055) / 1.055) ** 2.4)


def _combined_rgba(layers):
    texture = getattr(layers, "gpu_texture", None)
    if texture is not None:
        from .rendering.gpu.strokes import GpuStrokePass
        # RenderPass.rect stores rows bottom-up, matching the native texture
        # readback order. Keep the image buffer contiguous for foreach_set.
        pixels = GpuStrokePass.read(texture, flip_y=False)
    elif layers.transparent:
        pixels = layers.rgba().astype(np.float32) / 255.0
    else:
        rgb = layers.pixels().astype(np.float32) / 255.0
        alpha = np.ones((*rgb.shape[:2], 1), dtype=np.float32)
        pixels = np.concatenate((rgb, alpha), axis=2)
    if texture is None:
        pixels[:, :, :3] = _srgb_to_linear(pixels[:, :, :3])
        pixels = pixels[::-1]
    return np.ascontiguousarray(pixels, dtype=np.float32)


class CROQUIS_GPU(bpy.types.RenderEngine):
    """Croquis F12 and Rendered viewport integration."""

    bl_idname = "CROQUIS_GPU"
    bl_label = "Croquis"
    bl_use_preview = False
    # Native Material Preview must not start the Croquis drawing pipeline.
    bl_use_eevee_viewport = True
    bl_use_gpu_context = True
    bl_write_viewport_depth = False

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._renderer = None
        self._processing_mode = None
        self._geometry_cache = sv.GeometryCache()
        self._resources = _Resources(self._renderer, self._geometry_cache)
        self._view_dirty = True
        self._view_key = None
        self._view_texture = None
        self._view_aspect = None
        self._view_metrics = {}
        self._last_view_render = 0.0
        self._view_min_interval = 1.0 / 60.0
        self._job = None
        self._job_key = None
        self._job_generation = None
        self._job_started_at = 0.0
        self._job_aspect = None
        self._discarded_stale_frames = 0
        self._published_stale_frames = 0
        self._closed = False
        self._frame_count = 0
        self._generation = 0
        self._max_callback_ms = 0.0
        self._mode_error = None
        _instances.add(self)

    def close(self):
        """Cancel unpublished work and release this context's resources."""
        try:
            resources = self._resources
        except ReferenceError:
            return
        if resources.closed:
            return
        self._closed = True
        resources.close()
        self._job = None
        self._view_texture = None

    def __del__(self):
        try:
            CROQUIS_GPU.close(self)
        except Exception:
            pass
        try:
            super().__del__()
        except AttributeError:
            pass

    @staticmethod
    def _scene(depsgraph):
        return getattr(depsgraph, "scene_eval", None) or bpy.context.scene

    @staticmethod
    def _camera_key(camera):
        if camera is None:
            return None
        return tuple(np.asarray(camera.projection_matrix().m).reshape(-1)) + tuple(
            np.asarray(camera.view_matrix().m).reshape(-1))

    def _settings(self, scene):
        return props.settings_dict(scene.croquis)

    def _ensure_renderer(self, mode):
        """Switch processing backends without retaining stale frames or jobs."""
        if self._processing_mode == mode and self._renderer is not None:
            return self._renderer
        if self._job is not None:
            self._job.close()
            self._job = None
        self._resources.job = None
        self._job_key = self._job_generation = None
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
            self._resources.renderer = None
        self._processing_mode = mode
        self._view_texture = None
        self._view_key = None
        self._view_dirty = True
        self._generation += 1
        self._renderer = create_renderer(mode)
        self._resources.renderer = self._renderer
        self._mode_error = None
        return self._renderer

    def _record_view_callback_time(self, started):
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        self._max_callback_ms = max(self._max_callback_ms, elapsed_ms)
        self._view_metrics["callback_ms"] = elapsed_ms
        self._view_metrics["callback_budget_ms"] = _VIEW_CALLBACK_BUDGET_MS
        self._view_metrics["callback_budget_met"] = elapsed_ms <= _VIEW_CALLBACK_BUDGET_MS

    @staticmethod
    def _camera_frame_rect(region_3d, camera, scene):
        """Camera-frame bounds in viewport NDC, including camera-view zoom/pan."""
        projection = region_3d.perspective_matrix
        corners = []
        for corner in camera.data.view_frame(scene=scene):
            clip = projection @ (camera.matrix_world @ corner).to_4d()
            if clip.w <= 1e-8:
                return None
            corners.append((clip.x / clip.w, clip.y / clip.w))
        if len(corners) != 4:
            return None
        left = min(point[0] for point in corners)
        bottom = min(point[1] for point in corners)
        right = max(point[0] for point in corners)
        top = max(point[1] for point in corners)
        if right - left <= 1e-8 or top - bottom <= 1e-8:
            return None
        return (left, bottom, right, top)

    def _make_layers(self, scene, depsgraph, camera, width, purpose):
        if camera is None:
            raise ValueError("Croquis requires a camera")
        camera_eval = camera.evaluated_get(depsgraph)
        camera_data = sv.camera_from_object(camera_eval, depsgraph, scene)
        viewport = sv.BlenderView(SimpleNamespace(scene=scene), depsgraph, camera_data,
                                  cache=self._geometry_cache)
        settings = self._settings(scene)
        if settings.get("paper_image"):
            settings["paper_image"] = bpy.path.abspath(settings["paper_image"])
        pp.IMAGE_READER = ops._read_image
        request = RenderRequest(width=width,
                                transparent=scene.render.film_transparent,
                                purpose=purpose, settings=settings)
        layers, passes, metrics = self._renderer.render(viewport, request, settings)
        self._view_metrics = {"passes": passes, **metrics}
        return layers

    def render(self, depsgraph):
        scene = self._scene(depsgraph)
        camera = self.camera_override or scene.camera
        width, height = max(1, int(self.resolution_x)), max(1, int(self.resolution_y))
        result = None
        try:
            renderer = self._ensure_renderer(scene.croquis.processing_mode)
            layers = self._make_layers(scene, depsgraph, camera, width, "final")
            rgba = _combined_rgba(layers)
            if rgba.shape[:2] != (height, width):
                raise RuntimeError(
                    f"Croquis output {rgba.shape[1]}x{rgba.shape[0]} does not match render {width}x{height}")
            # Blender's Combined pass contract is premultiplied alpha. Keep
            # the interactive texture straight-alpha for normal GPU blending.
            rgba[:, :, :3] *= rgba[:, :, 3:4]
            result = self.begin_result(0, 0, width, height)
            result.layers[0].passes["Combined"].rect.foreach_set(rgba.reshape(-1))
            backend_label = ("CPU" if renderer.backend == "cpu"
                             else "CPU + GPU (hybrid)")
            self.update_stats("Croquis", backend_label)
        except Exception as exc:
            self.report({"ERROR"}, f"Croquis render failed: {exc}")
            raise
        finally:
            if result is not None:
                self.end_result(result)

    def view_update(self, context, depsgraph):
        self._view_dirty = True
        self._generation += 1
        nextgen = getattr(self._resources, "nextgen", None)
        if nextgen is not None:
            nextgen.mark_depsgraph_dirty(depsgraph)

    def _draw_nextgen_view(self, context, depsgraph, region, rv3d, scene, view_draw_started):
        if self._job is not None:
            self._job.close()
            self._job = None
            self._resources.job = None
            self._job_key = None
            self._job_generation = None

        camera_frame_mode = (rv3d.view_perspective == "CAMERA" and scene.camera is not None)
        image_rect = None
        if camera_frame_mode:
            camera_obj = scene.camera.evaluated_get(depsgraph)
            camera = sv.camera_from_object(camera_obj, depsgraph, scene)
            image_rect = self._camera_frame_rect(rv3d, camera_obj, scene)
            if image_rect is None:
                self._record_view_callback_time(view_draw_started)
                return
            cam_aspect = max(float(camera.aspect), 1e-6)
            render_w = max(1, int(region.width))
            render_h = max(1, int(round(render_w / cam_aspect)))
            max_h = max(int(region.height) * 2, 1080)
            if render_h > max_h:
                render_h = max(1, int(region.height))
                render_w = max(1, int(round(render_h * cam_aspect)))
        else:
            camera = sv.camera_from_view(region, rv3d)
            render_w = max(1, int(region.width))
            render_h = max(1, int(region.height))

        settings = self._settings(scene)
        try:
            if self._resources.nextgen is None:
                from .renderer.pipelines import NextGenViewportSession

                self._resources.nextgen = NextGenViewportSession()
            tex_handle, metrics = self._resources.nextgen.draw_view(
                depsgraph,
                scene,
                camera=camera,
                width=render_w,
                height=render_h,
                settings=settings,
                transparent=bool(scene.render.film_transparent),
                image_aspect=camera.aspect,
                viewport_aspect=region.width / max(1, region.height),
                image_rect=image_rect,
            )
        except Exception as exc:
            message = f"Croquis next-gen viewport failed: {exc}"
            if message != self._mode_error:
                self.report({"ERROR"}, message)
                self._mode_error = message
            self._view_metrics = {"stage": "error", "backend": "nextgen_gpu", "error": str(exc)}
            self._view_texture = None
            self._record_view_callback_time(view_draw_started)
            return

        self._mode_error = None
        self._view_texture = tex_handle
        self._view_aspect = camera.aspect
        self._view_key = (
            self._camera_key(camera),
            render_w,
            render_h,
            scene.frame_current,
            scene.render.film_transparent,
            scene.croquis.source,
            tuple(sorted(settings.items())),
            "nextgen",
            camera_frame_mode,
        )
        self._view_dirty = False
        if metrics.get("rendered_new_frame"):
            self._frame_count += 1
        self._view_metrics = metrics
        self._record_view_callback_time(view_draw_started)

    def view_draw(self, context, depsgraph):
        region, area = context.region, context.area
        if not region or not area or not context.space_data:
            return
        if self._closed or self._resources.closed:
            return
        view_draw_started = time.perf_counter()
        scene = context.scene
        rv3d = context.space_data.region_3d
        if _use_nextgen_viewport(scene):
            self._draw_nextgen_view(context, depsgraph, region, rv3d, scene, view_draw_started)
            return
        if self._resources.nextgen is not None:
            self._resources.nextgen.close()
            self._resources.nextgen = None
            self._view_texture = None
            self._view_key = None
            self._view_dirty = True
        try:
            renderer = self._ensure_renderer(scene.croquis.processing_mode)
        except Exception as exc:
            message = f"Croquis {scene.croquis.processing_mode} renderer unavailable: {exc}"
            if message != self._mode_error:
                self.report({"ERROR"}, message)
                self._mode_error = message
            self._view_texture = None
            return
        settings = self._settings(scene)
        source = scene.croquis.source
        rv3d = context.space_data.region_3d
        image_rect = None
        camera_frame_mode = (rv3d.view_perspective == "CAMERA"
                             and scene.camera is not None)
        if camera_frame_mode:
            camera_obj = scene.camera.evaluated_get(depsgraph)
            camera = sv.camera_from_object(camera_obj, depsgraph, scene)
            image_rect = self._camera_frame_rect(rv3d, camera_obj, scene)
        else:
            # Outside camera view, keep Croquis rendering the actual 3D view,
            # even when the selected source for final renders is Camera.
            camera = sv.camera_from_view(region, rv3d)
        key = (self._camera_key(camera), region.width, region.height,
               scene.frame_current, scene.render.film_transparent,
               source, tuple(sorted(settings.items())),
               scene.croquis.processing_mode, camera_frame_mode)
        previous_frame_mode = (
            self._view_key[-1]
            if self._view_key and isinstance(self._view_key[-1], bool) else None)
        job_frame_mode = (
            self._job_key[-1]
            if self._job_key and isinstance(self._job_key[-1], bool) else None)
        mode_changed = (
            (previous_frame_mode is not None
             and previous_frame_mode != camera_frame_mode)
            or (job_frame_mode is not None and job_frame_mode != camera_frame_mode))
        if mode_changed:
            # Never stretch a camera-frame image over the free viewport while
            # the first view-dependent frame is being rendered.
            self._view_texture = None
            self._view_key = None
            self._view_dirty = True
            if self._job is not None:
                self._job.close()
                self._job = None
                self._resources.job = None
                self._job_key = None
                self._job_generation = None
        if camera_frame_mode and image_rect is None:
            return
        # Keep one in-flight full-quality frame while camera/depsgraph events
        # arrive. Cancelling it on every modal event can starve publication;
        # completion below discards a result whose captured state is stale,
        # then schedules the newest state immediately.
        needs_render = self._view_dirty or key != self._view_key
        now = time.monotonic()
        if (self._job is not None
                and (key != self._job_key or self._generation != self._job_generation)):
            self._view_dirty = True
        if (needs_render and self._job is None and self._view_texture is not None
                and now - self._last_view_render < self._view_min_interval):
            # Coalesce bursts of dependency-graph and camera updates. Keep
            # showing the last finished frame, then let Blender redraw.
            self._resources.request_redraw(self)
        elif needs_render or self._job is not None:
            try:
                if self._job is None:
                    viewport = sv.BlenderView(SimpleNamespace(scene=scene), depsgraph, camera,
                                          cache=self._geometry_cache)
                    settings = self._settings(scene)
                    if settings.get("paper_image"):
                        settings["paper_image"] = bpy.path.abspath(settings["paper_image"])
                    pp.IMAGE_READER = ops._read_image
                    request = RenderRequest(width=region.width,
                                        transparent=scene.render.film_transparent,
                                        purpose="viewport", generation=self._generation,
                                        settings=settings)
                    self._job = renderer.render_steps(viewport, request, settings)
                    self._resources.job = self._job
                    self._job_key = key
                    self._job_generation = self._generation
                    self._job_started_at = time.monotonic()
                    self._job_aspect = camera.aspect
                    self._view_dirty = False
                    self._view_metrics = {"stage": "starting"}
                advance_started = time.perf_counter()
                try:
                    while self._job is not None:
                        try:
                            stage = next(self._job)
                            self._view_metrics['stage'] = stage
                        except StopIteration as completed:
                            layers, passes, metrics = completed.value
                            job_key = self._job_key
                            job_generation = self._job_generation
                            age_ms = (time.monotonic() - self._job_started_at) * 1000.0
                            stale = (key != job_key or self._generation != job_generation)
                            job_mode_changed = (
                                bool(job_key[-1]) != camera_frame_mode
                                if job_key and isinstance(job_key[-1], bool) else False)
                            if job_mode_changed:
                                # Camera-frame and free-view images cannot be
                                # substituted for each other. All other complete
                                # frames publish, even when input updates have
                                # superseded them, so continuous motion progresses.
                                self._discarded_stale_frames += 1
                                self._view_dirty = True
                                self._view_metrics = {
                                    "stage": "frame_domain_changed_discarded",
                                    "frame_age_ms": age_ms,
                                    "discarded_stale_frames": self._discarded_stale_frames,
                                    "passes": passes,
                                }
                            else:
                                texture = getattr(layers, "gpu_texture", None)
                                if texture is None:
                                    texture = self._resources.presenter.texture_from_rgba(
                                        _combined_rgba(layers))
                                self._view_texture = texture
                                self._view_aspect = self._job_aspect
                                self._published_stale_frames += int(stale)
                                self._view_metrics = {
                                    "passes": passes, **metrics,
                                    "frame_age_ms": age_ms,
                                    "frame_age_basis": "job_start_to_publication",
                                    "discarded_stale_frames": self._discarded_stale_frames,
                                    "published_stale_frames": self._published_stale_frames,
                                    "stale_frame_published": stale,
                                    "stale_frame_policy": "publish_complete_then_schedule_latest",
                                }
                                self._view_key = job_key
                                self._view_dirty = stale
                                self._last_view_render = time.monotonic()
                                self._frame_count += 1
                            self._job = None
                            self._resources.job = None
                            self._job_key = None
                            self._job_generation = None
                            if stale:
                                # Publish this complete snapshot, then render the
                                # newest requested state on the next callback.
                                self._resources.request_redraw(self)
                            break
                        if ((time.perf_counter() - advance_started) * 1000.0
                                >= _VIEW_CALLBACK_BUDGET_MS):
                            break
                except Exception as exc:
                    if self._job is not None:
                        self._job.close()
                        self._job = None
                        self._resources.job = None
                    self.report({"ERROR"}, f"Croquis viewport failed: {exc}")
                    return
                if self._job is not None:
                    self._resources.request_redraw(self)
            except Exception as exc:
                if self._job is not None:
                    self._job.close()
                    self._job = None
                    self._resources.job = None
                self.report({"ERROR"}, f"Croquis viewport failed: {exc}")
                return
        if self._view_texture is None:
            self._record_view_callback_time(view_draw_started)
            return
        self._resources.presenter.draw(
            self._view_texture, scene, image_aspect=self._view_aspect,
            viewport_aspect=region.width / max(1, region.height),
            image_rect=image_rect)
        self._record_view_callback_time(view_draw_started)


classes = (CROQUIS_GPU,)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)
    bpy.app.handlers.load_pre.append(_close_sessions)
    for panel in bpy.types.Panel.__subclasses__():
        compatible = getattr(panel, 'COMPAT_ENGINES', set())
        if 'BLENDER_RENDER' in compatible and panel.__name__ not in {
                'VIEWLAYER_PT_filter', 'VIEWLAYER_PT_layer_passes'}:
            if 'CROQUIS_GPU' not in compatible:
                compatible.add('CROQUIS_GPU')
                _compatible_panels.append(panel)


def unregister():
    _close_sessions()
    if _close_sessions in bpy.app.handlers.load_pre:
        bpy.app.handlers.load_pre.remove(_close_sessions)
    for panel in _compatible_panels:
        panel.COMPAT_ENGINES.discard('CROQUIS_GPU')
    _compatible_panels.clear()
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
