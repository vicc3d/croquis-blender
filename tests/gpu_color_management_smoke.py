"""Prove the viewport presenter leaves OCIO display conversion to Blender."""
import gc
import json
import os
import sys
import time
import traceback
from pathlib import Path

import bpy
import gpu
import numpy as np
import PyOpenColorIO as ocio

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from croquis_blender.rendering.gpu.present import ViewportPresenter

out = Path(os.environ['CROQUIS_TEST_OUT'])
out.mkdir(parents=True, exist_ok=True)
report = {'status': 'failed', 'suite': 'gpu_color_management',
          'blender_version': bpy.app.version_string}
presenter = None
texture = target = framebuffer = None
scene = bpy.context.scene
view = scene.view_settings
original = (view.view_transform, view.look, view.exposure, view.gamma,
            view.use_curve_mapping)
try:
    gpu.init()
    rgba = np.ones((12, 16, 4), np.float32)
    rgba[:, :, :3] = np.array((.02, .18, .65))
    rgba[:, :, 3] = np.linspace(0, 1, 16)
    texture = gpu.types.GPUTexture((16, 12), format='RGBA32F',
                                  data=gpu.types.Buffer('FLOAT', rgba.shape, rgba))
    target = gpu.types.GPUTexture((16, 12), format='RGBA32F')
    framebuffer = gpu.types.GPUFrameBuffer(color_slots=[target])
    presenter = ViewportPresenter()
    background = np.array((.1, .3, .7), np.float64)
    config = ocio.GetCurrentConfig()
    role = config.getRoleColorSpace(ocio.ROLE_SCENE_LINEAR)
    cases = []

    for transform, look, exposure, gamma in (
            ('Standard', 'None', 0.0, 1.0), ('AgX', 'None', 0.0, 1.0),
            ('AgX', 'AgX - Medium High Contrast', 0.0, 1.0),
            ('AgX', 'AgX - Medium High Contrast', 0.75, 1.15),
            ('AgX', 'AgX - Medium High Contrast', 0.0, 1.0)):
        use_curve = len(cases) == 4
        view.view_transform = transform
        view.look = look
        view.exposure = exposure
        view.gamma = gamma
        view.use_curve_mapping = use_curve
        curve_mapping = view.curve_mapping
        if use_curve:
            curve_mapping.curves[0].points.new(.5, .7)
            curve_mapping.update()
        display_view = ocio.DisplayViewTransform()
        display_view.setSrc(role)
        display_view.setDisplay(scene.display_settings.display_device)
        display_view.setView(transform)
        chain = ocio.GroupTransform()
        if look != 'None':
            look_transform = ocio.LookTransform()
            look_transform.setSrc(role)
            look_transform.setDst(role)
            look_transform.setLooks(look)
            chain.appendTransform(look_transform)
        chain.appendTransform(display_view)
        cpu = config.getProcessor(chain).getDefaultCPUProcessor()

        def apply_view(values):
            values = np.ascontiguousarray(values, dtype=np.float32).copy()
            values[:, :, :3] *= 2.0 ** exposure
            if use_curve:
                for channel in range(3):
                    flat = values[:, :, channel].reshape(-1)
                    values[:, :, channel] = np.fromiter(
                        (curve_mapping.evaluate(curve_mapping.curves[0], float(v))
                         for v in flat), dtype=np.float32,
                        count=flat.size).reshape(values.shape[:2])
                    flat = values[:, :, channel].reshape(-1)
                    values[:, :, channel] = np.fromiter(
                        (curve_mapping.evaluate(curve_mapping.curves[channel + 1], float(v))
                         for v in flat), dtype=np.float32,
                        count=flat.size).reshape(values.shape[:2])
            cpu.applyRGBA(values.reshape(-1, 4))
            values[:, :, :3] = np.maximum(values[:, :, :3], 0.0) ** (1.0 / gamma)
            return values
        with framebuffer.bind():
            gpu.state.viewport_set(0, 0, 16, 12)
            framebuffer.clear(color=(*background, 1))
            state = (gpu.state.blend_get(), gpu.state.depth_test_get(), gpu.state.depth_mask_get())
            draw_started = time.perf_counter()
            presenter.draw(texture)
            draw_ms = (time.perf_counter() - draw_started) * 1000
            restored = (gpu.state.blend_get(), gpu.state.depth_test_get(), gpu.state.depth_mask_get())
            actual = np.asarray(framebuffer.read_color(0, 0, 16, 12, 4, 0, 'FLOAT')).reshape(12, 16, 4)
        # RenderEngine.view_draw contributes scene-linear pixels to Blender's
        # GPUViewport. Simulate the host's final OCIO stage after composition.
        expected_linear = (rgba[:, :, :3] * rgba[:, :, 3:4]
                           + background * (1 - rgba[:, :, 3:4]))
        expected_display = np.empty_like(rgba)
        expected_display[:, :, :3] = expected_linear
        expected_display[:, :, 3] = 1.0
        actual_display = apply_view(actual)
        expected_display = apply_view(expected_display)
        linear_error = float(np.abs(actual[:, :, :3] - expected_linear).max())
        error = float(np.abs(actual_display[:, :, :3]
                             - expected_display[:, :, :3]).max())
        cases.append({'view_transform': transform, 'look': look,
                      'exposure': exposure, 'gamma': gamma,
                      'use_curve_mapping': use_curve,
                      'scene_linear_composition_error': linear_error,
                      'final_display_error': error,
                      'draw_state_restored': state == restored,
                      'presenter_draw_ms': draw_ms,
                      'expected_display_color_at_alpha_1': expected_display[0, -1, :3].tolist(),
                      'actual_display_color_at_alpha_1': actual_display[0, -1, :3].tolist()})
        if use_curve:
            cases[-1]['curve_points'] = [[list(point.location) for point in curve.points]
                                         for curve in curve_mapping.curves]
            cases[-1]['curve_samples_at_source'] = [
                curve_mapping.evaluate(curve, float(value))
                for curve, value in zip(curve_mapping.curves, [.02, .18, .65, .5])]
        report['cases'] = cases
        if state != restored:
            raise AssertionError(f'GPU state was not restored for {transform}/{look}')
        if linear_error > 2e-6:
            raise AssertionError(
                f'{transform}/{look} scene-linear composition error {linear_error:.6f}')
        if error > .003:
            raise AssertionError(
                f'{transform}/{look} final viewport display error {error:.6f}')

    report.update(status='passed', cases=cases,
                  backend=gpu.platform.backend_type_get().lower(),
                  output_alpha='composited by Blender in scene-linear space')
except Exception as exc:
    report['error'] = repr(exc)
    report['traceback'] = traceback.format_exc()
finally:
    view.view_transform, view.look, view.exposure, view.gamma, view.use_curve_mapping = original
    if presenter is not None:
        presenter.close()
    presenter = texture = target = framebuffer = None
    gc.collect()
    (out / 'gpu-color-management-smoke.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print('CROQUIS_GPU_COLOR_MANAGEMENT=' + json.dumps(report))
sys.exit(0 if report['status'] == 'passed' else 1)
