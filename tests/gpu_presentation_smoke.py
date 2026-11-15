"""Check scene-linear alpha composition and restored draw state."""
import gc
import json
import os
import sys
import traceback
from pathlib import Path

import bpy
import gpu
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from croquis_blender.rendering.gpu.present import ViewportPresenter

out = Path(os.environ['CROQUIS_TEST_OUT'])
out.mkdir(parents=True, exist_ok=True)
report = {'status': 'failed', 'suite': 'gpu_presentation'}
presenter = None
texture = target = framebuffer = fit_target = fit_framebuffer = None
view = bpy.context.scene.view_settings
original_view = (view.view_transform, view.look, view.exposure, view.gamma,
                 view.use_curve_mapping, view.use_white_balance)
try:
    view.view_transform = 'Standard'
    view.look = 'None'
    view.exposure = 0.0
    view.gamma = 1.0
    view.use_curve_mapping = False
    view.use_white_balance = False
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
    with framebuffer.bind():
        gpu.state.viewport_set(0, 0, 16, 12)
        framebuffer.clear(color=(*background, 1))
        state = (gpu.state.blend_get(), gpu.state.depth_test_get(), gpu.state.depth_mask_get())
        presenter.draw(texture)
        restored = (gpu.state.blend_get(), gpu.state.depth_test_get(), gpu.state.depth_mask_get())
        actual = np.asarray(framebuffer.read_color(0, 0, 16, 12, 4, 0, 'FLOAT')).reshape(12, 16, 4)
    c = rgba[:, :, :3].astype(np.float64)
    expected = c * rgba[:, :, 3:4] + background * (1 - rgba[:, :, 3:4])
    error = float(np.abs(actual[:, :, :3] - expected).max())
    if error > 2e-6 or not np.allclose(actual[:, :, 3], 1, atol=1e-6) or state != restored:
        raise AssertionError(f'Presentation error {error}, restored={state == restored}')
    fit_target = gpu.types.GPUTexture((16, 16), format='RGBA32F')
    fit_framebuffer = gpu.types.GPUFrameBuffer(color_slots=[fit_target])
    with fit_framebuffer.bind():
        gpu.state.viewport_set(0, 0, 16, 16)
        fit_framebuffer.clear(color=(*background, 1))
        presenter.draw(texture, image_aspect=16 / 12, viewport_aspect=1.0)
        fit_actual = np.asarray(fit_framebuffer.read_color(
            0, 0, 16, 16, 4, 0, 'FLOAT')).reshape(16, 16, 4)
    bar_error = max(float(np.abs(fit_actual[:2, :, :3] - background).max()),
                    float(np.abs(fit_actual[14:, :, :3] - background).max()))
    content_delta = float(np.abs(fit_actual[4:12, 4:12, :3] - background).max())
    if bar_error > 2e-6 or content_delta < .01:
        raise AssertionError(f'Aspect fit failed: {bar_error=:.6g}, {content_delta=:.6g}')
    report.update(status='passed', max_absolute_error=error, state_restored=True,
                  aspect_fit={'status': 'passed', 'letterbox_error': bar_error,
                              'visible_content_delta': content_delta},
                  backend=gpu.platform.backend_type_get().lower())
except Exception as exc:
    report['error'] = repr(exc)
    report['traceback'] = traceback.format_exc()
finally:
    (view.view_transform, view.look, view.exposure, view.gamma,
     view.use_curve_mapping, view.use_white_balance) = original_view
    if presenter is not None:
        presenter.close()
    presenter = texture = target = framebuffer = fit_target = fit_framebuffer = None
    gc.collect()
    (out/'gpu-presentation-smoke.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print('CROQUIS_PRESENTATION_RESULT=' + json.dumps(report))
sys.exit(0 if report['status'] == 'passed' else 1)
