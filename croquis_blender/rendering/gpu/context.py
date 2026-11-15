"""Initialize only background GPU contexts; windowed contexts belong to Blender."""


def ensure_context():
    import bpy
    if bpy.app.background:
        import gpu
        gpu.init()
