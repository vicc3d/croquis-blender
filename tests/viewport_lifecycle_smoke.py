"""Stress viewport resize/close cleanup in a disposable Blender window."""
import ctypes
from ctypes import wintypes
import gc
import json
import os
import sys
import time
import traceback
import weakref
from pathlib import Path

import bpy

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import croquis_blender as croquis
from croquis_blender import engine

out = Path(os.environ['CROQUIS_TEST_OUT'])
out.mkdir(parents=True, exist_ok=True)
report = {'status': 'failed', 'suite': 'viewport_lifecycle', 'cycles_requested': 30,
          'cycles': [], 'scope': 'real_secondary_viewport_resize_close_cleanup'}
started = time.monotonic()
initial_memory = None
memory_samples = []
main = next(a for a in bpy.context.screen.areas if a.type == 'VIEW_3D')
main_id = main.as_pointer()
screen = bpy.context.screen
window = bpy.context.window
initial_area_count = len(screen.areas)
initial_size = [main.width, main.height]
resource_for_area = {}
secondary_id = None
cycle = 0
phase = 'initial_frame'
phase_started = started
original_view_draw = engine.CROQUIS_GPU.view_draw


class _MemoryCounters(ctypes.Structure):
    _fields_ = [('cb', wintypes.DWORD), ('PageFaultCount', wintypes.DWORD),
                ('PeakWorkingSetSize', ctypes.c_size_t), ('WorkingSetSize', ctypes.c_size_t),
                ('QuotaPeakPagedPoolUsage', ctypes.c_size_t),
                ('QuotaPagedPoolUsage', ctypes.c_size_t),
                ('QuotaPeakNonPagedPoolUsage', ctypes.c_size_t),
                ('QuotaNonPagedPoolUsage', ctypes.c_size_t),
                ('PagefileUsage', ctypes.c_size_t), ('PeakPagefileUsage', ctypes.c_size_t),
                ('PrivateUsage', ctypes.c_size_t)]


def process_memory():
    if os.name != 'nt':
        return None
    counters = _MemoryCounters()
    counters.cb = ctypes.sizeof(counters)
    kernel32 = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    psapi = ctypes.WinDLL('psapi', use_last_error=True)
    psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE,
                                           ctypes.POINTER(_MemoryCounters), wintypes.DWORD]
    psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
    ok = psapi.GetProcessMemoryInfo(kernel32.GetCurrentProcess(), ctypes.byref(counters),
                                    counters.cb)
    if not ok:
        raise ctypes.WinError(ctypes.get_last_error())
    return {'working_set_bytes': int(counters.WorkingSetSize),
            'private_bytes': int(counters.PrivateUsage)}


def live_sessions():
    active = []
    for session in list(engine._instances):
        try:
            if not session._closed:
                active.append(session)
        except ReferenceError:
            continue
    return active


def find_area(pointer):
    return next((a for a in screen.areas
                 if a.as_pointer() == pointer), None)


def region_for(area):
    return next(r for r in area.regions if r.type == 'WINDOW')


def resource_for(pointer):
    ref = resource_for_area.get(pointer)
    return ref() if ref is not None else None


def session_for(resource):
    return next((s for s in live_sessions() if s._resources is resource), None)


def record_view_draw(self, context, depsgraph):
    if context.area is not None:
        resource_for_area[context.area.as_pointer()] = weakref.ref(self._resources)
    return original_view_draw(self, context, depsgraph)


engine.CROQUIS_GPU.view_draw = record_view_draw
croquis.register()
scene = bpy.context.scene
scene.render.engine = 'CROQUIS_GPU'
scene.croquis.source = 'camera'
scene.croquis.preset = 'ink'
main.spaces.active.overlay.show_overlays = False
main.spaces.active.shading.type = 'RENDERED'
main.tag_redraw()


def finish():
    try:
        for area in list(screen.areas):
            if area.type == 'VIEW_3D':
                area.spaces.active.shading.type = 'SOLID'
        scene.render.engine = 'BLENDER_EEVEE'
        croquis.unregister()
        engine.CROQUIS_GPU.view_draw = original_view_draw
        gc.collect()
        known_resources = [ref() for ref in resource_for_area.values()]
        known_resources = [resource for resource in known_resources if resource is not None]
        report['cleanup'] = {
            'all_known_resources_closed': all(resource.closed for resource in known_resources),
            'redraw_timers_remaining': [bool(resource.redraw_timer) for resource in known_resources
                                        if resource.redraw_timer is not None],
            'live_sessions_after_unregister': len(live_sessions()),
            'live_resources_after_unregister': sum(not resource.closed
                                                    for resource in list(engine._resources)),
        }
        if (not report['cleanup']['all_known_resources_closed']
                or report['cleanup']['redraw_timers_remaining']
                or report['cleanup']['live_sessions_after_unregister']
                or report['cleanup']['live_resources_after_unregister']):
            report['status'] = 'failed'
            report['error'] = 'Croquis resources remained after viewport lifecycle cleanup'
        gc.collect()
        report['memory'] = {'baseline_after_warmup': initial_memory,
                            'after': process_memory(), 'samples': memory_samples}
        if initial_memory and report['memory']['after']:
            report['memory']['private_growth_bytes'] = (
                report['memory']['after']['private_bytes'] - initial_memory['private_bytes'])
            samples = {item['cycle']: item['private_bytes']
                       for item in memory_samples if 'private_bytes' in item}
            if 10 in samples and report['cycles_requested'] in samples:
                steady_growth = samples[report['cycles_requested']] - samples[10]
                report['memory']['steady_state_private_growth_bytes'] = steady_growth
                report['memory']['steady_state_start_cycle'] = 10
                report['memory']['steady_state_tolerance_bytes'] = 128 * 1024 * 1024
                if steady_growth > report['memory']['steady_state_tolerance_bytes']:
                    report['status'] = 'failed'
                    report['error'] = (
                        f'Private memory grew by {steady_growth} bytes after lifecycle warm-up')
        report['elapsed_seconds'] = time.monotonic() - started
    except Exception as exc:
        report.update(error=repr(exc), traceback=traceback.format_exc())
    (out/'viewport-lifecycle-smoke.json').write_text(json.dumps(report, indent=2),
                                                     encoding='utf-8')
    print('CROQUIS_VIEWPORT_LIFECYCLE=' + json.dumps(report), flush=True)
    bpy.ops.wm.quit_blender()


def tick():
    global phase, phase_started, secondary_id, cycle, main_id, initial_memory
    try:
        now = time.monotonic()
        if now - started > 240:
            raise TimeoutError(f'viewport lifecycle stopped during {phase}, cycle {cycle}')
        if now - phase_started > 20:
            raise TimeoutError(f'viewport lifecycle timeout during {phase}, cycle {cycle}')

        if phase == 'initial_frame':
            main_area = find_area(main_id)
            resource = resource_for(main_id)
            session = session_for(resource) if resource else None
            if (main_area is None or session is None or session._job is not None
                    or session._view_texture is None):
                return .05
            initial_memory = process_memory()
            memory_samples.append({'cycle': 0, **initial_memory} if initial_memory else
                                  {'cycle': 0, 'unavailable': True})
            phase = 'split'
            phase_started = now

        if phase == 'split':
            main_area = find_area(main_id)
            with bpy.context.temp_override(window=window, area=main_area,
                                           region=region_for(main_area)):
                result = bpy.ops.screen.area_split(direction='VERTICAL', factor=.5)
            if result != {'FINISHED'}:
                raise AssertionError(f'Could not split the viewport: {result}')
            created = [a for a in screen.areas if a.type == 'VIEW_3D'
                       and a.as_pointer() != main_id]
            if not created:
                raise AssertionError('Viewport split did not create a secondary 3D area')
            secondary = created[-1]
            secondary_id = secondary.as_pointer()
            secondary.spaces.active.overlay.show_overlays = False
            secondary.spaces.active.shading.type = 'RENDERED'
            secondary.tag_redraw()
            phase = 'wait_secondary_frame'
            phase_started = now
            return .05

        if phase == 'wait_secondary_frame':
            main_area = find_area(main_id)
            secondary = find_area(secondary_id)
            resource = resource_for(secondary_id)
            session = session_for(resource) if resource else None
            if secondary is None:
                raise AssertionError('Secondary viewport disappeared before it rendered')
            secondary_size = [secondary.width, secondary.height]
            if (session is None or session._job is not None or session._view_texture is None):
                return .05
            if main_area is None or main_area.width >= initial_size[0]:
                sizes = [{'type': a.type, 'width': a.width, 'height': a.height,
                          'pointer': a.as_pointer()} for a in screen.areas]
                raise AssertionError(f'Main viewport did not resize after split: {sizes}')
            resized_main_width = main_area.width
            resource_id = id(resource)
            frame_count = session._frame_count
            with bpy.context.temp_override(window=window, area=secondary,
                                           region=region_for(secondary)):
                result = bpy.ops.screen.area_close()
            if result != {'FINISHED'}:
                raise AssertionError(f'Could not close the secondary viewport: {result}')
            report['cycles'].append({'cycle': cycle + 1,
                                     'main_width_during_split': resized_main_width,
                                     'secondary_size': secondary_size,
                                     'secondary_frames': frame_count,
                                     'secondary_resource_id': resource_id})
            phase = 'wait_close'
            phase_started = now
            return .05

        if phase == 'wait_close':
            resource = resource_for(secondary_id)
            main_area = find_area(main_id)
            if resource is not None and not resource.closed:
                return .05
            if len(screen.areas) != initial_area_count:
                return .05
            if main_area is None or [main_area.width, main_area.height] != initial_size:
                raise AssertionError('Closing the viewport did not restore the original layout size')
            if resource is not None and (resource.redraw_timer is not None or resource.renderer is not None):
                raise AssertionError('Closed viewport retained its timer or renderer')
            cycle += 1
            if cycle % 5 == 0:
                gc.collect()
                current_memory = process_memory()
                memory_samples.append({'cycle': cycle, **current_memory}
                                      if current_memory else
                                      {'cycle': cycle, 'unavailable': True})
            if cycle >= report['cycles_requested']:
                gc.collect()
                report['status'] = 'passed'
                finish()
                return None
            secondary_id = None
            phase = 'split'
            phase_started = now
            return .05
        return .05
    except Exception as exc:
        report.update(error=repr(exc), traceback=traceback.format_exc())
        finish()
        return None


bpy.app.timers.register(tick, first_interval=.1)
