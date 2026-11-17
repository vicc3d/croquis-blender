"""Real Scene Properties actions, original controls and saved scene settings.

Runs in a disposable window/profile. It never opens or saves the user's scene.
"""
import gc
import json
import os
import sys
import time
import traceback
from pathlib import Path
from types import SimpleNamespace

import bpy
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import croquis_blender as croquis
from croquis_blender import ops, props, styles, ui
from croquis_blender.core import presets as ps

out = Path(os.environ['CROQUIS_TEST_OUT']).resolve()
out.mkdir(parents=True, exist_ok=True)
if not out.is_relative_to(ROOT/'build/checks'):
    raise RuntimeError('Render Settings checks require an isolated workspace output')
report = {'status': 'failed', 'suite': 'render_settings', 'actions': []}
styles.folder_override = str(out/'styles')
# Expand the original collapsible groups for the review image only.
for panel in ui.classes:
    if 'bl_options' in panel.__dict__:
        panel.bl_options = set(panel.bl_options) - {'DEFAULT_CLOSED'}
croquis.register()
phase = 0
expected_settings = None
style_key = None
started = time.monotonic()


def snapshot():
    settings = bpy.context.scene.croquis
    rna = bpy.types.Scene.bl_rna.properties['croquis'].fixed_type
    return {p.identifier: getattr(settings, p.identifier) for p in rna.properties
            if p.identifier != 'rna_type'}


def configure_editors():
    screen = bpy.context.window.screen
    view = next((a for a in screen.areas if a.type == 'VIEW_3D'), None)
    properties = next((a for a in screen.areas if a.type == 'PROPERTIES'), None)
    # Keep a real 3D viewport for "This view", and give Scene Properties the
    # large editor so all control groups can be visually inspected.
    if view is not None and properties is not None and view.width > properties.width:
        view.type, properties.type = 'PROPERTIES', 'VIEW_3D'
        properties, view = view, properties
    assert properties is not None and view is not None
    properties.spaces.active.context = 'SCENE'
    view.spaces.active.shading.type = 'SOLID'
    if bpy.context.scene.camera:
        view.spaces.active.region_3d.view_perspective = 'CAMERA'
    image_area = next((a for a in screen.areas if a not in (properties, view)
                       and a.type not in {'TOPBAR', 'STATUSBAR'}), None)
    assert image_area is not None
    image_area.type = 'IMAGE_EDITOR'
    return properties, view


def finish():
    bpy.context.scene.render.engine = 'BLENDER_EEVEE'
    croquis.unregister()
    gc.collect()
    report['elapsed_seconds'] = time.monotonic()-started
    (out/'render-settings-smoke.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print('CROQUIS_RENDER_SETTINGS=' + json.dumps(report), flush=True)
    bpy.ops.wm.quit_blender()


def advance():
    global phase, expected_settings, style_key
    try:
        if time.monotonic()-started > 60:
            raise TimeoutError('Scene Properties integration did not complete')
        scene = bpy.context.scene
        properties, view = configure_editors()
        if phase == 0:
            scene.render.engine = 'CROQUIS_GPU'
            scene.render.resolution_x, scene.render.resolution_y = 640, 400
            settings = scene.croquis
            assert settings.processing_mode == props.default_processing_mode()
            settings.processing_mode = 'cpu'
            settings.hand, settings.strength = 50, 77
            settings.size, settings.custom_width = '0', 400
            settings.paper = 'grey'
            expected_settings = snapshot()
            ui.unregister()
            ui.register()
            assert snapshot() == expected_settings, 'Panel relocation reset scene settings'
            croquis_context = SimpleNamespace(scene=SimpleNamespace(
                render=SimpleNamespace(engine='CROQUIS_GPU')))
            other_context = SimpleNamespace(scene=SimpleNamespace(
            render=SimpleNamespace(engine='BLENDER_EEVEE')))
            assert all(panel.poll(croquis_context) for panel in ui.classes)
            assert all(not panel.poll(other_context) for panel in ui.classes)
            report['actions'].append('Scene Properties panels are Croquis-only and preserve values')
            phase = 1
            return .2
        if phase == 1:
            region = next(r for r in properties.regions if r.type == 'WINDOW')
            with bpy.context.temp_override(window=bpy.context.window, area=properties, region=region):
                settings = scene.croquis
                for source in ('camera', 'view'):
                    settings.source = source
                    assert bpy.ops.croquis.draw('EXEC_DEFAULT') == {'FINISHED'}
                    assert ops.last_backend() == 'cpu'
                    layers = ops.last_layers()
                    assert layers is not None and layers.size[0] == 400 and layers.strokes
                    for fmt in ('PNG', 'SVG', 'PDF'):
                        path = out / f'from-render-properties-{source}.{fmt.lower()}'
                        assert bpy.ops.croquis.save('EXEC_DEFAULT', filepath=str(path), format=fmt) == {'FINISHED'}
                        assert path.is_file() and path.stat().st_size > 100
                        if fmt == 'SVG':
                            assert '<path ' in path.read_text(encoding='utf-8')
                        if fmt == 'PDF':
                            assert path.read_bytes().rstrip().endswith(b'%%EOF')
                    report['actions'].append(f'{source}: CPU draw and PNG/SVG/PDF from Scene Properties')
                if props.gpu_compute_available():
                    settings.processing_mode = 'cpu_gpu'
                    hybrid_layers, _elapsed = ops.draw(bpy.context, settings=settings, width=400)
                    assert hybrid_layers is not None and ops.last_backend() == 'gpu_hybrid'
                    report['actions'].append('Draw the view follows CPU + GPU hybrid processing mode')
                else:
                    report['actions'].append('CPU + GPU unavailable; CPU mode remains usable')
                settings.processing_mode = 'cpu'
                scene.render.film_transparent = True
                settings.opacity = 50
                assert bpy.ops.croquis.draw('EXEC_DEFAULT') == {'FINISHED'}
                rgba = ops.last_layers().rgba()
                assert rgba.shape[-1] == 4 and (rgba[:, :, 3] == 0).any() and (rgba[:, :, 3] > 0).any()
                report['actions'].append('transparent film and model opacity')
                assert bpy.ops.croquis.style_save('EXEC_DEFAULT', name='Scene Properties parity') == {'FINISHED'}
                style_key = settings.preset
                assert styles.is_own(style_key)
                settings.hand = 20
                settings.preset = style_key
                assert settings.hand == 50 and settings.strength == 77
                assert settings.processing_mode == 'cpu', 'Choosing a style changed the processing mode'
                report['actions'].append('save and recall custom style from Scene Properties')
            expected_settings = snapshot()
            # A disposable .blend verifies the same Scene.croquis storage is
            # still used; none of the actual add-on properties were migrated.
            fixture = out/'settings-persistence.blend'
            bpy.ops.wm.save_as_mainfile(filepath=str(fixture), copy=True)
            scene.croquis.hand = 1
            bpy.ops.wm.open_mainfile(filepath=str(fixture), load_ui=False)
            assert snapshot() == expected_settings, 'Saved Croquis settings were lost'
            assert bpy.context.scene.render.film_transparent
            settings = bpy.context.scene.croquis
            assert settings.processing_mode == 'cpu', 'Processing mode did not survive .blend reload'
            assert settings.preset == style_key, 'Own style selection did not survive .blend reload'
            assert styles.is_own(style_key) and styles.own_name(style_key) == 'Scene Properties parity'
            styles.load()  # Reload the extension's own-style registry from its persisted file.
            assert styles.is_own(style_key) and styles.own_name(style_key) == 'Scene Properties parity'
            assert ps.own_style(props.settings_dict(settings)) == styles.own_settings(style_key)
            report['actions'].append('processing mode, own style and all scene settings survive .blend reload')
            assert bpy.ops.croquis.style_delete('EXEC_DEFAULT') == {'FINISHED'}
            assert not styles.is_own(style_key)
            expected_settings = snapshot()
            report['actions'].append('custom style deletion after reload')
            phase = 2
            return .3
        assert snapshot() == expected_settings
        # Request a draw only for the UI screenshot; viewport scheduling has
        # its own observer-only regression tests.
        region = next(r for r in properties.regions if r.type == 'WINDOW')
        with bpy.context.temp_override(window=bpy.context.window, area=properties, region=region):
            if phase == 2:
                bpy.ops.wm.redraw_timer(type='DRAW_WIN_SWAP', iterations=2)
                phase = 3
                return .6
            if phase == 3:
                bpy.ops.screen.screenshot(filepath=str(out/'render-properties.png'))
                bpy.ops.view2d.scroll_down(page=True)
                phase = 4
                return .4
            bpy.ops.wm.redraw_timer(type='DRAW_WIN_SWAP', iterations=2)
            bpy.ops.screen.screenshot(filepath=str(out/'render-properties-advanced.png'))
        report['screenshots'] = [str(out/'render-properties.png'), str(out/'render-properties-advanced.png')]
        report['settings'] = expected_settings
        report['status'] = 'passed'
        finish()
        return None
    except Exception as exc:
        report.update(error=repr(exc), traceback=traceback.format_exc())
        finish()
        return None


bpy.app.timers.register(advance, first_interval=.2, persistent=True)
