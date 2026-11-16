"""Renderer contracts shared by the CPU reference and GPU adapters.

The package deliberately has no Blender imports. Blender RNA capture belongs
in :mod:`croquis_blender.scene_view`; GPU resources live in ``rendering.gpu``.
"""
from .contracts import RenderFrame, RenderRequest, SceneSnapshot, SnapshotMeshInstance
from .cpu import CpuRenderer

__all__ = ["CpuRenderer", "RenderFrame", "RenderRequest", "SceneSnapshot",
           "SnapshotMeshInstance"]
