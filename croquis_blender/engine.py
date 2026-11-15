"""Opt-in Blender render engine using GPU depth/ID and shared CPU styling."""
from __future__ import annotations

import time
import weakref
from types import SimpleNamespace

import bpy
import numpy as np

from . import ops, props, scene_view as sv
from .core import paper as pp
from .rendering.contracts import RenderRequest
from .rendering.gpu.renderer import GpuRenderer
from .rendering.gpu.present import ViewportPresenter

_instances = weakref.WeakSet()
_resources = weakref.WeakSet()
_compatible_panels = []


class _Resources:
    """Keep cleanup independent of a RenderEngine's transient RNA wrapper."""

    def __init__(self, renderer, geometry):
        self.renderer, self.geometry = renderer, geometry
        self.presenter = ViewportPresenter()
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
        self.renderer.close()
        self.presenter.close()
        self.geometry.clear()

    def __del__(self):
        self.close()


@bpy.app.handlers.persistent
def _close_sessions(*_args):
    for resources in list(_resources):
        resources.close()


def _srgb_to_linear(rgb):
    rgb = np.asarray(rgb, dtype=np.float32)
    return np.where(rgb <= 0.04045, rgb / 12.92,
                    ((rgb + 0.055) / 1.055) ** 2.4)


def _combined_rgba(layers):
    texture = getattr(layers, "gpu_texture", None)
    if texture is not None:
        from .rendering.gpu.strokes import GpuStrokePass
        pixels = GpuStrokePass.read(texture)
    elif layers.transparent:
        pixels = layers.rgba().astype(np.float32) / 255.0
    else:
        rgb = layers.pixels().astype(np.float32) / 255.0
        alpha = np.ones((*rgb.shape[:2], 1), dtype=np.float32)
        pixels = np.concatenate((rgb, alpha), axis=2)
    if texture is None:
        pixels[:, :, :3] = _srgb_to_linear(pixels[:, :, :3])
    return np.ascontiguousarray(pixels)


class CROQUIS_GPU(bpy.types.RenderEngine):
    """GPU raster/compute with the shared Croquis drawing techniques."""

    bl_idname = "CROQUIS_GPU"
    bl_label = "Croquis GPU (experimental)"
    bl_use_preview = False
    # Native Material Preview must not start the Croquis drawing pipeline.
    bl_use_eevee_viewport = True
    bl_use_gpu_context = True
    bl_write_viewport_depth = False

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._renderer = GpuRenderer()
        self._geometry_cache = sv.GeometryCache()
        self._resources = _Resources(self._renderer, self._geometry_cache)
        self._view_dirty = True
        self._view_key = None
        self._view_texture = None
        self._view_aspect = None
        self._view_metrics = {}
        self._last_view_render = 0.0
        self._view_min_interval = 0.10
        self._job = None
        self._job_key = None
        self._closed = False
        self._frame_count = 0
        self._generation = 0
        self._max_step_ms = 0.0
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

    def _make_layers(self, scene, depsgraph, camera, width, purpose):
        if camera is None:
            raise ValueError("Croquis GPU requires a camera")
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
            layers = self._make_layers(scene, depsgraph, camera, width, "final")
            rgba = _combined_rgba(layers)
            if rgba.shape[:2] != (height, width):
                raise RuntimeError(
                    f"Croquis output {rgba.shape[1]}x{rgba.shape[0]} does not match render {width}x{height}")
            # Blender's Combined pass contract is premultiplied alpha. Keep
            # the interactive texture straight-alpha for normal GPU blending.
            rgba[:, :, :3] *= rgba[:, :, 3:4]
            result = self.begin_result(0, 0, width, height)
            result.layers[0].passes["Combined"].rect = rgba[::-1].reshape(-1, 4)
            self.update_stats("Croquis GPU", "GPU depth/ID + shared CPU techniques")
        except Exception as exc:
            self.report({"ERROR"}, f"Croquis GPU render failed: {exc}")
            raise
        finally:
            if result is not None:
                self.end_result(result)

    def view_update(self, context, depsgraph):
        self._view_dirty = True
        self._generation += 1

    def view_draw(self, context, depsgraph):
        region, area = context.region, context.area
        if not region or not area or not context.space_data:
            return
        scene = context.scene
        settings = self._settings(scene)
        source = scene.croquis.source
        if source == "camera" and scene.camera is not None:
            camera = sv.camera_from_object(
                scene.camera.evaluated_get(depsgraph), depsgraph, scene)
        else:
            camera = sv.camera_from_view(region, context.space_data.region_3d)
        key = (self._camera_key(camera), region.width, region.height,
               scene.frame_current, scene.render.film_transparent,
               source, tuple(sorted(settings.items())))
        if self._closed or self._resources.closed:
            return
        if self._job is not None and (self._view_dirty or key != self._job_key):
            self._job.close()
            self._job = None
        needs_render = self._view_dirty or key != self._view_key
        now = time.monotonic()
        operators = getattr(context.window, 'modal_operators', ())
        manipulating = any(op.bl_idname.startswith(('VIEW3D_OT_rotate', 'VIEW3D_OT_move',
                                                     'VIEW3D_OT_zoom', 'TRANSFORM_OT_'))
                           for op in operators)
        if manipulating and self._view_texture is not None:
            # Keep the latest completed drawing while a modal edit runs.
            # Do not queue intermediate camera/transform generations.
            self._resources.request_redraw(self)
        elif (needs_render and self._job is None and self._view_texture is not None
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
                    self._job = self._renderer.render_steps(viewport, request, settings)
                    self._resources.job = self._job
                    self._job_key = key
                    self._view_dirty = False
                step_started = time.perf_counter()
                try:
                    stage = next(self._job)
                    self._view_metrics['stage'] = stage
                except StopIteration as completed:
                    layers, passes, metrics = completed.value
                    self._view_texture = layers.gpu_texture
                    self._view_aspect = camera.aspect
                    self._view_metrics = {"passes": passes, **metrics}
                    self._view_key = self._job_key
                    self._job = None
                    self._resources.job = None
                    self._frame_count += 1
                    self._last_view_render = time.monotonic()
                self._max_step_ms = max(self._max_step_ms,
                                        (time.perf_counter() - step_started) * 1000)
                if self._job is not None:
                    self._resources.request_redraw(self)
            except Exception as exc:
                if self._job is not None:
                    self._job.close()
                    self._job = None
                self.report({"ERROR"}, f"Croquis GPU viewport failed: {exc}")
                return
        if self._view_texture is None:
            return
        self._resources.presenter.draw(
            self._view_texture, scene, image_aspect=self._view_aspect,
            viewport_aspect=region.width / max(1, region.height))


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
