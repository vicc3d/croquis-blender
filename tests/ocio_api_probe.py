"""Inspect Blender's bundled OpenColorIO API without changing any scene data."""
import importlib.util
import json
import os
import traceback
from pathlib import Path

import bpy

out = Path(os.environ['CROQUIS_TEST_OUT'])
out.mkdir(parents=True, exist_ok=True)
report = {'status': 'failed', 'suite': 'ocio_api_probe',
          'blender_version': bpy.app.version_string,
          'view_settings': {name: str(getattr(bpy.context.scene.view_settings, name, None))
                            for name in ('view_transform', 'look', 'exposure', 'gamma',
                                         'use_curve_mapping', 'use_white_balance',
                                         'white_balance_temperature', 'white_balance_tint')},
          'display_device': bpy.context.scene.display_settings.display_device}
try:
    spec = importlib.util.find_spec('PyOpenColorIO')
    report['module_origin'] = spec.origin if spec else None
    if spec is None:
        raise RuntimeError('Blender Python does not expose PyOpenColorIO')
    import PyOpenColorIO as ocio
    config = ocio.GetCurrentConfig()
    report.update(ocio_version=ocio.GetVersion(),
                  displays=list(config.getDisplays()),
                  looks=[look.getName() for look in config.getLooks()],
          roles={str(role): str(config.getRoleColorSpace(role))
                         for role in (ocio.ROLE_SCENE_LINEAR, ocio.ROLE_DEFAULT)},
                  view_names={display: list(config.getViews(display))
                              for display in config.getDisplays()},
                  scene_properties={name: str(getattr(bpy.context.scene.view_settings, name, None))
                                    for name in dir(bpy.context.scene.view_settings)
                                    if any(key in name.lower() for key in ('curve', 'white', 'look', 'view', 'exposure', 'gamma'))})
    curve_mapping = bpy.context.scene.view_settings.curve_mapping
    report['curve_mapping_api'] = {
        'methods': [name for name in dir(curve_mapping) if not name.startswith('_')],
        'evaluate_doc': curve_mapping.evaluate.__doc__,
        'curve_count': len(curve_mapping.curves),
        'points': [[[float(v) for v in point.location] for point in curve.points]
                   for curve in curve_mapping.curves],
        'sample_values': [[float(curve_mapping.evaluate(curve, value))
                           for value in (0.0, 0.25, 0.5, 0.75, 1.0)]
                          for curve in curve_mapping.curves]}
    report['ocio_api'] = {name: hasattr(config, name) for name in
                          ('getProcessor', 'getDisplays', 'getViews', 'getRoleColorSpace')}
    report['transform_api'] = {name: hasattr(ocio, name) for name in
                               ('DisplayViewTransform', 'ExposureContrastTransform',
                                'PackedImageDesc', 'GpuShaderDesc', 'GPU_LANGUAGE_GLSL_4_0')}
    report['packed_image_desc_doc'] = ocio.PackedImageDesc.__doc__
    report['packed_image_desc_init_doc'] = ocio.PackedImageDesc.__init__.__doc__
    report['packed_image_desc_methods'] = [name for name in dir(ocio.PackedImageDesc)
                                           if not name.startswith('_')]
    display_view = ocio.DisplayViewTransform()
    report['display_view_methods'] = [name for name in dir(display_view) if not name.startswith('_')]
    display_view.setSrc(config.getRoleColorSpace(ocio.ROLE_SCENE_LINEAR))
    display_view.setDisplay('sRGB')
    display_view.setView('AgX')
    processor = config.getProcessor(display_view)
    cpu = processor.getDefaultCPUProcessor()
    pixel = [0.18, 0.3, 0.65, 1.0]
    report['cpu_reference_return'] = str(cpu.applyRGBA(pixel))
    report['cpu_reference'] = pixel
    gpu_processor = processor.getDefaultGPUProcessor()
    shader_desc = ocio.GpuShaderDesc.CreateShaderDesc()
    shader_desc.setLanguage(ocio.GPU_LANGUAGE_GLSL_4_0)
    shader_desc.setFunctionName('croquisOCIODisplay')
    shader_desc.setResourcePrefix('ocio_')
    gpu_processor.extractGpuShaderInfo(shader_desc)
    def read_ocio_value(value):
        return value() if callable(value) else value
    report['gpu_shader'] = {'text': shader_desc.getShaderText(),
                            'uniforms': [str(uniform) for uniform in shader_desc.getUniforms()],
                            'textures': [str(texture) for texture in shader_desc.getTextures()],
                            'textures_3d': [{'str': str(texture),
                                             'methods': [name for name in dir(texture) if not name.startswith('_')],
                                             'edge': read_ocio_value(texture.edgeLen),
                                             'name': read_ocio_value(texture.textureName),
                                             'sampler': read_ocio_value(texture.samplerName),
                                             'interpolation': str(read_ocio_value(texture.interpolation)),
                                             'values_type': str(type(read_ocio_value(texture.getValues))),
                                             'values_len': len(read_ocio_value(texture.getValues)),
                                             'values_head': [float(v) for v in read_ocio_value(texture.getValues)[:18]]}
                                            for texture in shader_desc.get3DTextures()],
                            'desc_methods': [name for name in dir(shader_desc) if not name.startswith('_')],
                            'processor_methods': [name for name in dir(gpu_processor) if not name.startswith('_')]}
    report['status'] = 'passed'
except Exception as exc:
    report['error'] = repr(exc)
    report['traceback'] = traceback.format_exc()
finally:
    (out / 'ocio-api-probe.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print('CROQUIS_OCIO_API_PROBE=' + json.dumps(report))
