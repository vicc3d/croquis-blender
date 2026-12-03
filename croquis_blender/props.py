# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Victor Crespo (3dvic.com · github.com/vicc3d)
"""The panel's settings, kept with the scene (saved in the .blend), with
their ranges and the ready-made styles."""

import bpy
from bpy.props import (BoolProperty, EnumProperty, IntProperty,
                       PointerProperty, StringProperty)

from . import styles
from .core import presets as ps
from .rendering import (PROCESSING_CPU, PROCESSING_CPU_GPU,
                        PROCESSING_GPU, gpu_compute_available)

TECHNIQUES = [("marker", "Marker", "Strokes of alcohol marker"),
              ("watercolour", "Watercolour", "Washes of watercolour"),
              ("ink", "Ink only", "Lines only, no colour")]
LIGHTS = [("classic", "Classic", "From the upper left, as a sketcher draws"),
          ("sun", "Sun", "The scene's Sun lamp")]
MATERIALS = [("colour", "Colour", "Each material in the nearest marker"),
             ("greys", "Greys", "Each material by how light it is"),
             ("contrast", "Contrast", "Light and shade only, the shade near black"),
             ("none", "None", "No material colour")]
SIZES = [("1600", "S", "1600 pixels wide"), ("2400", "M", "2400 pixels wide"),
         ("3600", "L", "3600 pixels wide"), ("0", "Custom", "A width of your own")]
PROCESSING_MODES = [
    (PROCESSING_CPU, "CPU", "Calculate every Croquis drawing pass on the CPU"),
    (PROCESSING_GPU, "GPU", "GPU-only drawing is not implemented yet"),
    (PROCESSING_CPU_GPU, "CPU + GPU", "Use the current hybrid renderer when GPU compute is available"),
]
_PROCESSING_MODE_VALUES = {mode: index for index, (mode, _name, _description)
                           in enumerate(PROCESSING_MODES)}
_PROCESSING_MODE_IDS = {value for value in _PROCESSING_MODE_VALUES.values()}

RENDERER_BACKEND_LEGACY = "legacy"
RENDERER_BACKEND_NEXTGEN = "nextgen"
RENDERER_BACKENDS = [
    (RENDERER_BACKEND_LEGACY, "Legacy", "Use the established hybrid/CPU Croquis viewport pipeline"),
    (RENDERER_BACKEND_NEXTGEN, "Next-Gen GPU", "Use the real-time RenderGraph Phase 4 GPU viewport pipeline"),
]

_applying = False


def _papers():
    from .core import paper as pp
    return [(k, label, "") for k, (label, _rgb) in pp.PAPERS.items()] + [
        ("custom", "Your image", "An image of your own")]


def _as_dict(s) -> dict:
    """The settings as the plain dict Croquis's styles read."""
    out = {k: getattr(s, k) for k in ps.DEFAULTS if hasattr(s, k)}
    out["size"] = int(s.size)
    return ps.clean(out)


def _set(s, values: dict) -> None:
    for k, v in values.items():
        if hasattr(s, k):
            setattr(s, k, v)


def _on_style(self, _context) -> None:
    global _applying
    if _applying or self.preset == "custom":
        return
    _applying = True
    try:
        if styles.is_own(self.preset):
            _set(self, styles.own_settings(self.preset))
        else:
            _set(self, ps.PRESETS[self.preset][1])
    finally:
        _applying = False


def _on_choice(self, _context) -> None:
    """Touching a style's choice makes the drawing «Custom», or the style
    it now matches."""
    global _applying
    if _applying:
        return
    _applying = True
    try:
        self.preset = styles.matching(_as_dict(self), self.preset)
    finally:
        _applying = False


def choose(s, key: str) -> None:
    """Show ``key`` as the style without applying it again."""
    global _applying
    _applying = True
    try:
        s.preset = key
    finally:
        _applying = False


def _b(name, default, desc=""):
    return BoolProperty(name=name, default=default, description=desc,
                        update=_on_choice)


def _i(name, key, desc="", subtype="NONE"):
    lo, hi = ps.RANGES[key]
    return IntProperty(name=name, default=ps.DEFAULTS[key], min=lo, max=hi,
                       description=desc, subtype=subtype, update=_on_choice)


def default_processing_mode() -> str:
    """Prefer the current hybrid path only when compute and SSBO are present."""
    return PROCESSING_CPU_GPU if gpu_compute_available() else PROCESSING_CPU


def _get_processing_mode(self) -> int:
    stored = self.get("_processing_mode")
    if stored is not None:
        stored = int(stored)
        if stored in _PROCESSING_MODE_IDS:
            return stored
    default = _PROCESSING_MODE_VALUES[default_processing_mode()]
    owner = getattr(self, "id_data", None)
    # Blender calls RNA property getters on evaluated Scene copies during a
    # viewport draw. Those datablocks are read-only; keep the computed default
    # for this read and only persist it on a local, original scene.
    if (owner is not None and not getattr(owner, "is_evaluated", False)
            and getattr(owner, "library", None) is None):
        try:
            self["_processing_mode"] = default
        except (AttributeError, ReferenceError):
            # Some Blender draw/registration contexts restrict writes even on
            # an original Scene. Keep the safe default for this read; the
            # save_pre and load_post handlers persist it in writable context.
            pass
    return default


def _set_processing_mode(self, value: int) -> None:
    self["_processing_mode"] = int(value)


def _migrate_processing_mode(scene) -> None:
    """Files without a saved mode retain the renderer's former hybrid path."""
    settings = getattr(scene, "croquis", None)
    if settings is not None and settings.get("_processing_mode") is None:
        settings.processing_mode = PROCESSING_CPU_GPU


@bpy.app.handlers.persistent
def _migrate_loaded_processing_modes(_dummy=None) -> None:
    for scene in bpy.data.scenes:
        _migrate_processing_mode(scene)


@bpy.app.handlers.persistent
def _store_default_processing_modes(_dummy=None) -> None:
    """Persist auto-selected defaults so later loads do not re-detect them."""
    for scene in bpy.data.scenes:
        settings = getattr(scene, "croquis", None)
        if settings is not None and settings.get("_processing_mode") is None:
            settings.processing_mode = _PROCESSING_MODE_VALUES[default_processing_mode()]


def _migrate_current_file_after_registration():
    """Retry current-file migration after Blender's restricted register phase."""
    try:
        filepath = bpy.data.filepath
    except (AttributeError, ReferenceError):
        return 0.1
    if filepath:
        _migrate_loaded_processing_modes()
    return None


class CroquisSettings(bpy.types.PropertyGroup):
    # This property is deliberately independent of artistic style settings.
    # Its default also migrates existing .blend files to the prior hybrid path.
    processing_mode: EnumProperty(name="Processing", items=PROCESSING_MODES,
                                  get=_get_processing_mode,
                                  set=_set_processing_mode)
    renderer_backend: EnumProperty(
        name="Viewport Engine",
        items=RENDERER_BACKENDS,
        default=RENDERER_BACKEND_LEGACY,
        description="Select the Croquis interactive viewport rendering architecture",
    )
    preset: EnumProperty(name="Style", items=styles.enum_items,
                         default=styles.BUILT_IN.index(ps.DEFAULTS["preset"]),
                         update=_on_style)
    # Line
    hand: _i("Hand", "hand", "From a ruler (0) to a loose hand (100)", "PERCENTAGE")
    outlines: _b("Outlines", True, "Outlines heavier than the edges inside")
    twice: _b("Twice", True, "Some lines drawn twice")
    breaks: _b("Breaks", True, "Long lines broken where the pen was lifted")
    # Technique, light, materials
    technique: EnumProperty(name="Technique", items=TECHNIQUES,
                            default=ps.DEFAULTS["technique"], update=_on_choice)
    light: EnumProperty(name="Light", items=LIGHTS, default=ps.DEFAULTS["light"],
                        update=_on_choice)
    shadows: _b("Shadows", True, "Cast shadows, on the model and the ground")
    materials: EnumProperty(name="Materials", items=MATERIALS,
                            default=ps.DEFAULTS["materials"], update=_on_choice)
    ink_texture: _b("Dry brush", False, "High contrast: the black breaks up at its edges")
    natural: BoolProperty(name="Natural variation", default=False,
                          description="Each area of colour or hatching its own slant",
                          update=_on_choice)
    # Hatching
    hatching: _b("Hatching in the shade", False, "Hatch the shade in ink")
    hatch_along: _b("Along the faces", True, "Along each face (off: one diagonal)")
    hatch_turn: _i("Turn", "hatch_turn", "Turn the hatching", "NONE")
    # Composition
    unfinished: _b("Free edges", True, "The colour thins out toward the edges")
    construction: _b("Construction", True, "Some lines run on as construction lines")
    ground: _b("Ground", False, "Loose strokes on the ground")
    opacity: _i("Model opacity", "opacity",
                "On clear film: how much the model hides what lies behind it, "
                "its paper under its colour", "PERCENTAGE")
    # Fine settings
    weight: _i("Line weight", "weight", "0: no lines, only colour and shade")
    overshoot: _i("Overshoot", "overshoot")
    offset: _i("Off the lines", "offset")
    nib: _i("Nib", "nib")
    strength: _i("Intensity", "strength")
    # Paper and size
    paper: EnumProperty(name="Paper", items=lambda _s, _c: _papers_cached(),
                        update=_on_choice)
    paper_image: StringProperty(name="Image", subtype="FILE_PATH",
                                description="An image of your own as the paper",
                                update=_on_choice)
    size: EnumProperty(name="Size", items=SIZES, default="2400")
    custom_width: _i("Width", "custom_width", "The drawing's width in pixels", "PIXEL")
    source: EnumProperty(name="From", items=[
        ("camera", "Camera", "The scene's camera, at the render's shape"),
        ("view", "This view", "What the 3D viewport shows")], default="camera")
    show_fine: BoolProperty(name="Fine settings", default=False)


_paper_items: list = []


def _papers_cached():
    # Blender wants the list kept alive while the enum is shown.
    if not _paper_items:
        _paper_items.extend(_papers())
    return _paper_items


def settings_dict(s) -> dict:
    return _as_dict(s)


def scene_for_context(context, name: str = ""):
    """Resolve an explicit or Properties-editor-pinned scene first."""
    if name:
        scene = bpy.data.scenes.get(name)
        if scene is not None:
            return scene
    space = getattr(context, "space_data", None)
    pinned = getattr(space, "pin_id", None)
    if isinstance(pinned, bpy.types.Scene):
        return pinned
    return getattr(context, "scene", None)


classes = (CroquisSettings,)


def register() -> None:
    for c in classes:
        bpy.utils.register_class(c)
    bpy.types.Scene.croquis = PointerProperty(type=CroquisSettings)
    if _migrate_loaded_processing_modes not in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.append(_migrate_loaded_processing_modes)
    if _store_default_processing_modes not in bpy.app.handlers.save_pre:
        bpy.app.handlers.save_pre.append(_store_default_processing_modes)
    try:
        filepath = bpy.data.filepath
    except (AttributeError, ReferenceError):
        if not bpy.app.timers.is_registered(_migrate_current_file_after_registration):
            bpy.app.timers.register(_migrate_current_file_after_registration,
                                    first_interval=0.1)
    else:
        if filepath:
            _migrate_loaded_processing_modes()


def unregister() -> None:
    if bpy.app.timers.is_registered(_migrate_current_file_after_registration):
        bpy.app.timers.unregister(_migrate_current_file_after_registration)
    if _migrate_loaded_processing_modes in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.remove(_migrate_loaded_processing_modes)
    if _store_default_processing_modes in bpy.app.handlers.save_pre:
        bpy.app.handlers.save_pre.remove(_store_default_processing_modes)
    del bpy.types.Scene.croquis
    for c in reversed(classes):
        bpy.utils.unregister_class(c)
