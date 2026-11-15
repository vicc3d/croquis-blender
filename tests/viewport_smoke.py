"""Windowed Blender integration; never runs in the user's open scene."""
import gc
import json
import os
import sys
import time
import traceback
from pathlib import Path

import bpy

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import croquis_blender as croquis
from croquis_blender import engine
from croquis_blender import props
from croquis_blender import scene_view
from croquis_blender.rendering.gpu.strokes import GpuStrokePass

out = Path(os.environ['CROQUIS_TEST_OUT'])
out.mkdir(parents=True, exist_ok=True)
print('CROQUIS_VIEWPORT_START', flush=True)
report = {'status': 'failed', 'suite': 'viewport', 'cases': [],
          'scope': 'windowed_staged_publication_edits_multiple_regions_cleanup',
          'display_transform_tested': 'AgX - Medium High Contrast',
          'agx_parity': 'host-managed; GPU color pipeline separately tested'}
started = time.monotonic()
step_started = started
step = 0
previous_frames = 0
secondary = None
shading_calls = []
publication_events = 0
shading_phase = None
shading_phase_started = None
shading_frames_before = None
style_pixels_before = None
original_view_draw = engine.CROQUIS_GPU.view_draw


def record_view_draw(self, context, depsgraph):
    global publication_events
    space = getattr(context, 'space_data', None)
    shading = getattr(getattr(space, 'shading', None), 'type', 'unknown')
    before = self._frame_count
    shading_calls.append({'type': shading, 'time': time.monotonic(),
                          'frame_count': self._frame_count,
                          'generation': self._generation})
    result = original_view_draw(self, context, depsgraph)
    publication_events += max(0, self._frame_count - before)
    return result


engine.CROQUIS_GPU.view_draw = record_view_draw
croquis.register()
print('CROQUIS_VIEWPORT_REGISTERED', flush=True)
scene = bpy.context.scene
scene.view_settings.view_transform = 'AgX'
scene.view_settings.look = 'AgX - Medium High Contrast'
scene.croquis.paper = 'white'
scene.croquis.preset = 'watercolour'
scene.croquis.source = 'camera'
area = next(a for a in bpy.context.screen.areas if a.type == 'VIEW_3D')
area.spaces.active.region_3d.view_perspective = 'CAMERA'
area.spaces.active.region_3d.view_camera_zoom = 35
area.spaces.active.region_3d.view_camera_offset = (.15, -.09)
area.spaces.active.overlay.show_overlays = False
scene.render.engine = 'CROQUIS_GPU'
area.spaces.active.shading.type = 'RENDERED'


def finish():
    resources = list(engine._resources)
    redraw_callbacks = [resource.redraw_timer for resource in resources
                        if resource.redraw_timer is not None]
    for a in bpy.context.screen.areas:
        if a.type == 'VIEW_3D':
            a.spaces.active.shading.type = 'SOLID'
    scene.render.engine = 'BLENDER_EEVEE'
    croquis.unregister()
    engine.CROQUIS_GPU.view_draw = original_view_draw
    cleanup_ok = (all(resource.closed and resource.redraw_timer is None
                      for resource in resources)
                  and not any(bpy.app.timers.is_registered(callback)
                              for callback in redraw_callbacks))
    report['redraw_resources_closed'] = cleanup_ok
    if not cleanup_ok:
        report['status'] = 'failed'
        report['error'] = 'redraw timer or render resources remained after unregister'
    gc.collect()
    report['elapsed_seconds'] = time.monotonic() - started
    (out/'viewport-smoke.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print('CROQUIS_VIEWPORT_RESULT=' + json.dumps(report), flush=True)
    bpy.ops.wm.quit_blender()


def advance():
    global step, previous_frames, secondary, step_started, shading_phase
    global shading_phase_started, shading_frames_before
    global style_pixels_before
    try:
        if time.monotonic() - started > 120:
            raise TimeoutError(f'Viewport did not complete step {step}')
        if time.monotonic() - step_started > 12:
            raise TimeoutError(f'Viewport did not publish step {step} while idle')
        sessions = [e for e in engine._instances if not e._closed]
        completed = [e for e in sessions if e._view_texture is not None and e._job is None]
        total = sum(e._frame_count for e in sessions)
        (out/'heartbeat.json').write_text(json.dumps({'step': step, 'sessions': len(sessions),
            'frames': total, 'stages': [e._view_metrics.get('stage') for e in sessions],
            'generations': [e._generation for e in sessions],
            'shading_phase': shading_phase, 'view_draw_calls': len(shading_calls),
            'publication_events': publication_events}),
            encoding='utf-8')

        # Exercise native shading transitions without tagging the region from
        # this timer. Solid and Material Preview must not invoke Croquis draw;
        # returning to Rendered must publish a fresh frame after a scene edit.
        if step == 7:
            if time.monotonic() - shading_phase_started < .5:
                return .1
            shading_calls_in_phase = [call for call in shading_calls
                                      if call['time'] >= shading_phase_started]
            if shading_calls_in_phase:
                raise AssertionError(f"Croquis view_draw called in {shading_phase}: "
                                     f"{shading_calls_in_phase}")
            if publication_events != shading_frames_before:
                raise AssertionError(f"Croquis published while in {shading_phase}")
            report['cases'].append({'step': 6, 'shading': 'SOLID',
                                    'idle_latency_ms': (time.monotonic() - shading_phase_started) * 1000,
                                    'view_draw_calls': 0})
            area.spaces.active.shading.type = 'MATERIAL'
            shading_phase = 'MATERIAL'
            shading_phase_started = time.monotonic()
            shading_frames_before = publication_events
            step = 8
            step_started = time.monotonic()
            return .1
        if step == 8:
            if time.monotonic() - shading_phase_started < .5:
                return .1
            shading_calls_in_phase = [call for call in shading_calls
                                      if call['time'] >= shading_phase_started]
            if shading_calls_in_phase:
                raise AssertionError(f"Croquis view_draw called in {shading_phase}: "
                                     f"{shading_calls_in_phase}")
            if publication_events != shading_frames_before:
                raise AssertionError(f"Croquis published while in {shading_phase}")
            report['cases'].append({'step': 7, 'shading': 'MATERIAL',
                                    'idle_latency_ms': (time.monotonic() - shading_phase_started) * 1000,
                                    'view_draw_calls': 0})
            area.spaces.active.shading.type = 'RENDERED'
            shading_phase = 'RENDERED'
            shading_phase_started = time.monotonic()
            shading_frames_before = publication_events
            # Force a new generation so the test observes publication after
            # returning to Croquis instead of reusing the prior viewport image.
            bpy.data.objects['Cube'].location.z += .03
            step = 9
            step_started = time.monotonic()
            return .1
        if step == 9:
            rendered_sessions = [e for e in sessions
                                 if e._view_texture is not None and e._job is None]
            if publication_events <= shading_frames_before or not rendered_sessions:
                return .1
            report['cases'].append({'step': 8, 'shading': 'RENDERED',
                                    'publication_latency_ms': (time.monotonic() - shading_phase_started) * 1000,
                                    'published_frames': publication_events - shading_frames_before,
                                    'draw_calls': sum(1 for call in shading_calls
                                                      if call['time'] >= shading_phase_started
                                                      and call['type'] == 'RENDERED')})
            report['shading_view_draw_calls'] = shading_calls
            report['status'] = 'passed'
            finish()
            return None

        if not completed or total <= previous_frames:
            return .1
        previous_frames = total
        if step == 3:
            settings = props.settings_dict(scene.croquis)
            current = next(e for e in completed if e._view_texture is not None)
            if settings.get('technique') != 'ink':
                raise AssertionError(f"Ink preset did not update technique: {settings.get('technique')}")
            style_pixels_after = GpuStrokePass.read(current._view_texture)
            if style_pixels_before is None or style_pixels_before.shape != style_pixels_after.shape:
                raise AssertionError('style differential is missing or has a different image size')
            delta = abs(style_pixels_after.astype('float64')
                        - style_pixels_before.astype('float64'))
            changed_fraction = float((delta.max(axis=2) > 2e-5).mean())
            max_delta = float(delta.max(initial=0.0))
            if changed_fraction < 0.005 or max_delta <= 2e-5:
                raise AssertionError(
                    f'Ink preset published no visible style change: '
                    f'{changed_fraction=:.6f}, {max_delta=:.8g}')
            report['cases'].append({'step': 2, 'style': 'watercolour_to_ink',
                                    'changed_pixel_fraction': changed_fraction,
                                    'max_abs_delta': max_delta,
                                    'technique': settings['technique']})
            style_pixels_before = None
            style_pixels_after = None
        report['cases'].append({'step': step, 'published_frames': total,
                                 'regions': len(completed),
                                 'largest_step_ms': max(e._max_step_ms for e in completed)})
        if step == 0:
            current = next(e for e in completed if e._view_texture is not None)
            camera = scene_view.camera_from_object(
                scene.camera.evaluated_get(bpy.context.evaluated_depsgraph_get()),
                bpy.context.evaluated_depsgraph_get(), scene)
            if abs(current._view_aspect - camera.aspect) > 1e-9:
                raise AssertionError(
                    f'Camera source aspect mismatch: {current._view_aspect} vs {camera.aspect}; '
                    f'{scene.croquis.source=}, {scene.camera.name=}, '
                    f'{area.width=}, {area.height=}')
            if current._view_key[0] != current._camera_key(camera):
                raise AssertionError('Camera source used the viewport pan/zoom projection')
            report['camera_source'] = {
                'status': 'passed', 'aspect': camera.aspect,
                'view_camera_zoom_ignored': area.spaces.active.region_3d.view_camera_zoom,
                'view_camera_offset_ignored': list(
                    area.spaces.active.region_3d.view_camera_offset),
            }
            bpy.data.objects['Cube'].location.x += .35
        elif step == 1:
            material = bpy.data.materials.new('Viewport colour edit')
            material.use_nodes = True
            material.node_tree.nodes.get('Principled BSDF').inputs['Base Color'].default_value = (
                .8, .08, .03, 1)
            material.diffuse_color = (.8, .08, .03, 1)
            bpy.data.objects['Cube'].data.materials.clear()
            bpy.data.objects['Cube'].data.materials.append(material)
        elif step == 2:
            current = next(e for e in completed if e._view_texture is not None)
            style_pixels_before = GpuStrokePass.read(current._view_texture)
            scene.croquis.preset = 'ink'
        elif step == 3:
            scene.render.film_transparent = True
        elif step == 4:
            # A second real region owns separate engine resources.
            secondary = next(a for a in bpy.context.screen.areas if a.type == 'PROPERTIES')
            secondary.type = 'VIEW_3D'
            secondary.spaces.active.shading.type = 'RENDERED'
            secondary.spaces.active.overlay.show_overlays = False
        elif step == 5:
            if len(completed) < 2:
                previous_frames -= 1
                return .1
            secondary.type = 'PROPERTIES'
            previous_frames = 0
            bpy.data.objects['Cube'].location.y += .2
        elif step == 6:
            area.spaces.active.shading.type = 'SOLID'
            shading_phase = 'SOLID'
            shading_phase_started = time.monotonic()
            shading_frames_before = publication_events
            step = 7
            step_started = time.monotonic()
            return .1
        else:
            report['status'] = 'passed'
            finish()
            return None
        step += 1
        step_started = time.monotonic()
        return .1
    except Exception as exc:
        report['error'] = repr(exc)
        report['traceback'] = traceback.format_exc()
        finish()
        return None


bpy.app.timers.register(advance, first_interval=.2)
print('CROQUIS_VIEWPORT_TIMER', flush=True)
