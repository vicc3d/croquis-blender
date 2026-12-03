# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Victor Crespo (3dvic.com · github.com/vicc3d)
"""Croquis controls and drawing/export actions in Scene Properties."""
from __future__ import annotations

import bpy
from . import props


class _Base:
    bl_space_type = "PROPERTIES"
    bl_region_type = "WINDOW"
    bl_context = "scene"

    @staticmethod
    def scene(context):
        """Use the Scene pinned in this Properties editor, when present."""
        return props.scene_for_context(context)

    @classmethod
    def poll(cls, context):
        scene = cls.scene(context)
        return (scene is not None
                and getattr(getattr(scene, "render", None), "engine", None)
                == "CROQUIS_GPU")


class CROQUIS_PT_main(_Base, bpy.types.Panel):
    bl_label = "Croquis"
    bl_order = -10

    def draw(self, context):
        scene = self.scene(context)
        s = scene.croquis
        col = self.layout.column()
        col.prop(s, "processing_mode", expand=True)
        if s.processing_mode == props.PROCESSING_GPU:
            col.label(text="GPU-only Croquis rendering is not available yet. Select CPU + GPU (hybrid) or CPU.",
                      icon="ERROR")
        elif (s.processing_mode == props.PROCESSING_CPU_GPU
              and not props.gpu_compute_available()):
            col.label(text="CPU + GPU requires GPU compute and storage-buffer support. Select CPU.",
                      icon="ERROR")
        col.prop(s, "renderer_backend", expand=True)
        col.template_icon_view(s, "preset", show_labels=True, scale=6.0, scale_popup=5.0)
        row = col.row(align=True)
        row.prop(s, "preset", text="")
        save_style = row.operator("croquis.style_save", text="", icon="ADD")
        save_style.scene_name = scene.name
        delete_style = row.operator("croquis.style_delete", text="", icon="REMOVE")
        delete_style.scene_name = scene.name
        row = col.row(align=True)
        row.prop(s, "source", expand=True)
        row = col.row(align=True)
        row.prop(s, "size", expand=True)
        if s.size == "0":
            col.prop(s, "custom_width")
        col.separator()
        big = col.row()
        big.scale_y = 1.6
        draw = big.operator("croquis.draw", icon="GREASEPENCIL")
        draw.scene_name = scene.name
        col.operator("croquis.save", icon="FILE_TICK")


class CROQUIS_PT_line(_Base, bpy.types.Panel):
    bl_label = "Line"
    bl_parent_id = "CROQUIS_PT_main"

    def draw(self, context):
        s = self.scene(context).croquis
        col = self.layout.column()
        col.prop(s, "hand", slider=True)
        row = col.row(align=True)
        row.prop(s, "outlines", toggle=True)
        row.prop(s, "twice", toggle=True)
        row.prop(s, "breaks", toggle=True)


class CROQUIS_PT_colour(_Base, bpy.types.Panel):
    bl_label = "Technique and light"
    bl_parent_id = "CROQUIS_PT_main"

    def draw(self, context):
        s = self.scene(context).croquis
        col = self.layout.column()
        col.row(align=True).prop(s, "technique", expand=True)
        row = col.row(align=True)
        row.prop(s, "light", expand=True)
        row.prop(s, "shadows", toggle=True)
        col.row(align=True).prop(s, "materials", expand=True)
        if s.materials == "contrast":
            col.prop(s, "ink_texture")


class CROQUIS_PT_hatching(_Base, bpy.types.Panel):
    bl_label = "Hatching in the shade"
    bl_parent_id = "CROQUIS_PT_main"
    bl_options = {"DEFAULT_CLOSED"}

    def draw_header(self, context):
        self.layout.prop(self.scene(context).croquis, "hatching", text="")

    def draw(self, context):
        s = self.scene(context).croquis
        col = self.layout.column()
        col.active = s.hatching
        col.prop(s, "hatch_along")
        col.prop(s, "hatch_turn", slider=True)


class CROQUIS_PT_composition(_Base, bpy.types.Panel):
    bl_label = "Composition and paper"
    bl_parent_id = "CROQUIS_PT_main"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        scene = self.scene(context)
        s = scene.croquis
        col = self.layout.column()
        row = col.row(align=True)
        row.prop(s, "unfinished", toggle=True)
        row.prop(s, "construction", toggle=True)
        row.prop(s, "ground", toggle=True)
        col.prop(scene.render, "film_transparent", text="Transparent film")
        # The scene's Film ▸ Transparent draws on clear film, with no paper.
        clear = scene.render.film_transparent
        if clear:
            col.label(text="The scene's Film is transparent: no paper", icon="IMAGE_ALPHA")
            col.prop(s, "opacity", slider=True)
        sub = col.column()
        # On clear film the paper is only under a model with some opacity.
        sub.active = not clear or s.opacity > 0
        sub.prop(s, "paper")
        if s.paper == "custom":
            sub.prop(s, "paper_image")


class CROQUIS_PT_fine(_Base, bpy.types.Panel):
    bl_label = "Fine settings"
    bl_parent_id = "CROQUIS_PT_main"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        s = self.scene(context).croquis
        col = self.layout.column()
        for k in ("weight", "overshoot", "offset", "nib", "strength"):
            col.prop(s, k, slider=True)
        col.prop(s, "natural")


classes = (CROQUIS_PT_main, CROQUIS_PT_line, CROQUIS_PT_colour,
           CROQUIS_PT_hatching, CROQUIS_PT_composition, CROQUIS_PT_fine)


def register() -> None:
    for c in classes:
        bpy.utils.register_class(c)


def unregister() -> None:
    for c in reversed(classes):
        bpy.utils.unregister_class(c)
