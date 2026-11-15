# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Victor Crespo (3dvic.com · github.com/vicc3d)
"""Croquis for Blender: the camera's view as an architect's freehand
sketch. The drawing lives in ``core``; the rest of this package reads the
scene for it, shows the panel and saves the result."""
_modules = None


def _integration_modules():
    """Load Blender-facing modules only when the add-on is registered.

    Keeping package import inert lets the drawing core be used and tested in
    ordinary CPython without importing ``bpy``.
    """
    global _modules
    if _modules is None:
        from . import engine, i18n, ops, props, scene_view, styles, ui
        _modules = (i18n, scene_view, styles, props, ops, ui, engine)
    return _modules


def register() -> None:
    for m in _integration_modules():
        m.register()


def unregister() -> None:
    for m in reversed(_integration_modules()):
        m.unregister()
