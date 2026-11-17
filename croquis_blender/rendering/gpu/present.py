"""Composite scene-linear Croquis output into Blender's GPU viewport."""


class ViewportPresenter:
    """Present Croquis pixels without applying a second display transform.

    RenderEngine.view_draw writes into Blender's scene-linear GPUViewport.
    Blender applies the active OCIO display/view transform when that viewport
    is copied to the window, so this pass only handles texture sampling and
    premultiplied-alpha composition.
    """

    def __init__(self):
        self._shader = self._batch = None

    def close(self):
        self._batch = self._shader = None

    @staticmethod
    def texture_from_rgba(pixels):
        """Upload completed CPU pixels for display in Blender's viewport.

        This is a presentation upload only; the CPU processing mode does not
        instantiate or dispatch Croquis GPU calculation passes.
        """
        import gpu
        import numpy as np

        rgba = np.ascontiguousarray(pixels, dtype=np.float32)
        if rgba.ndim != 3 or rgba.shape[2] != 4:
            raise ValueError("viewport presentation expects an H×W×4 RGBA array")
        height, width = rgba.shape[:2]
        return gpu.types.GPUTexture(
            (width, height), format="RGBA32F",
            data=gpu.types.Buffer("FLOAT", rgba.shape, rgba))

    def draw(self, texture, scene=None, *, image_aspect=None, viewport_aspect=None,
             image_rect=None):
        import gpu

        if self._shader is None:
            from gpu_extras.batch import batch_for_shader

            info = gpu.types.GPUShaderCreateInfo()
            info.vertex_in(0, 'VEC2', 'position')
            interface = gpu.types.GPUStageInterfaceInfo('croquis_present_uv')
            interface.smooth('VEC2', 'uv')
            info.vertex_out(interface)
            info.push_constant('VEC4', 'image_rect')
            info.sampler(0, 'FLOAT_2D', 'image')
            info.fragment_out(0, 'VEC4', 'color')
            info.vertex_source('''void main() {
                uv=position*0.5+0.5;
                vec2 p=position*0.5+0.5;
                gl_Position=vec4(mix(image_rect.xy,image_rect.zw,p),0.0,1.0);
            }''')
            info.fragment_source('''void main() {
                vec4 c=texture(image,uv);
                color=vec4(c.rgb*c.a,c.a);
            }''')
            self._shader = gpu.shader.create_from_info(info)
            self._batch = batch_for_shader(self._shader, 'TRI_STRIP', {
                'position': ((-1, -1), (1, -1), (-1, 1), (1, 1)),
            })

        old = (gpu.state.blend_get(), gpu.state.depth_test_get(),
               gpu.state.depth_mask_get())
        scale = (1.0, 1.0)
        if image_aspect and viewport_aspect and image_aspect > 0 and viewport_aspect > 0:
            relative = image_aspect / viewport_aspect
            scale = (relative, 1.0) if relative < 1.0 else (1.0, 1.0 / relative)
        rect = image_rect or (-scale[0], -scale[1], scale[0], scale[1])
        try:
            gpu.state.blend_set('ALPHA_PREMULT')
            gpu.state.depth_test_set('NONE')
            gpu.state.depth_mask_set(False)
            self._shader.bind()
            self._shader.uniform_float('image_rect', rect)
            self._shader.uniform_sampler('image', texture)
            self._batch.draw(self._shader)
        finally:
            gpu.state.blend_set(old[0])
            gpu.state.depth_test_set(old[1])
            gpu.state.depth_mask_set(old[2])
