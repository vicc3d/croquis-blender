"""Check that the Blender add-on still exposes the original Croquis panel contract.

Runs in an isolated Blender process. This checks real registered RNA and panel
classes; UI control inventory is compared from the panel AST to a frozen copy
of the original 0.6-era interface contract.
"""
from __future__ import annotations

import ast
import json
import os
import sys
from types import SimpleNamespace
from pathlib import Path

import bpy

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import croquis_blender as croquis  # noqa: E402
from croquis_blender import ops, props, styles, ui  # noqa: E402

BASELINE = ROOT / "tests" / "baselines" / "e4169f5" / "feature-contract.json"
CONTRACT = json.loads(BASELINE.read_text(encoding="utf-8"))["addon"]
failures = []


def check(condition, message):
    if not condition:
        failures.append(message)


class PanelInventory(ast.NodeVisitor):
    """Collect visible property/operator identifiers and branch conditions."""

    def __init__(self):
        self.controls = set()
        self.operators = set()
        self.conditions = []
        self.condition_paths = {}
        self.loop_values = {}

    @staticmethod
    def _string(node):
        return node.value if isinstance(node, ast.Constant) and isinstance(node.value, str) else None

    def visit_If(self, node):
        condition = ast.unparse(node.test)
        self.conditions.append(condition)
        for statement in node.body:
            self.visit(statement)
        self.conditions.pop()
        for statement in node.orelse:
            self.visit(statement)

    def visit_For(self, node):
        if isinstance(node.target, ast.Name) and isinstance(node.iter, (ast.Tuple, ast.List)):
            values = [self._string(item) for item in node.iter.elts]
            if all(value is not None for value in values):
                self.loop_values[node.target.id] = values
                for statement in node.body:
                    self.visit(statement)
                self.loop_values.pop(node.target.id, None)
                for statement in node.orelse:
                    self.visit(statement)
                return
        self.generic_visit(node)

    def visit_Call(self, node):
        func = node.func
        method = func.attr if isinstance(func, ast.Attribute) else ""
        if method == "prop" and len(node.args) >= 2:
            field = self._string(node.args[1])
            if field is None and isinstance(node.args[1], ast.Name):
                field = node.args[1].id
            fields = self.loop_values.get(field, [field] if field else [])
            for name in fields:
                self.controls.add(name)
                if self.conditions:
                    self.condition_paths.setdefault(name, []).extend(self.conditions)
        elif method == "template_icon_view" and len(node.args) >= 2:
            field = self._string(node.args[1])
            if field:
                self.controls.add(field)
                if self.conditions:
                    self.condition_paths.setdefault(field, []).extend(self.conditions)
        elif method == "operator" and node.args:
            operator = self._string(node.args[0])
            if operator:
                self.operators.add(operator)
        self.generic_visit(node)


def _panel_ast_inventory():
    source = (ROOT / "croquis_blender" / "ui.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    inventory = {}
    for node in tree.body:
        if not isinstance(node, ast.ClassDef):
            continue
        expected = CONTRACT["panels"].get(node.name)
        if expected is None:
            continue
        analyzer = PanelInventory()
        for child in node.body:
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)) and child.name in {
                    "draw", "draw_header"}:
                analyzer.visit(child)
        inventory[node.name] = analyzer
    return inventory


def _enum_identifiers(rna_property):
    return [item.identifier for item in rna_property.enum_items]


def run_contract():
    croquis.register()
    try:
        check(hasattr(bpy.types.Scene, CONTRACT["settings_pointer"].split('.')[-1]),
              "Scene.croquis pointer property is registered")
        settings = bpy.context.scene.croquis
        rna = bpy.types.Scene.bl_rna.properties['croquis'].fixed_type
        check(rna.identifier == 'CroquisSettings', 'CroquisSettings RNA is registered')
        expected_properties = CONTRACT["properties"]
        for name, expected in expected_properties.items():
            actual = rna.properties.get(name)
            check(actual is not None, f"RNA property {name} exists")
            if actual is None:
                continue
            check(actual.type == expected["type"],
                  f"{name} RNA type {actual.type} equals {expected['type']}")
            value = getattr(settings, name)
            expected_default = (props.default_processing_mode()
                                if expected["default"] == "auto"
                                else expected["default"])
            check(value == expected_default,
                  f"{name} default is {expected_default!r}, got {value!r}")
            if "min" in expected:
                check(actual.hard_min == expected["min"],
                      f"{name} minimum is {expected['min']}, got {actual.hard_min}")
            if "max" in expected:
                check(actual.hard_max == expected["max"],
                      f"{name} maximum is {expected['max']}, got {actual.hard_max}")
            if "subtype" in expected:
                check(actual.subtype == expected["subtype"],
                      f"{name} subtype is {expected['subtype']}, got {actual.subtype}")

        dynamic_enums = {
            "processing_mode": [item[0] for item in props.PROCESSING_MODES],
            "preset": [item[0] for item in styles.enum_items(None, None)],
            "paper": [item[0] for item in props._papers_cached()],
        }
        for name, expected in {**CONTRACT["enums"], 'preset': CONTRACT['presets']}.items():
            actual = dynamic_enums.get(name)
            if actual is None:
                actual = _enum_identifiers(rna.properties[name])
            if name == "preset":
                check(actual[:len(expected)] == expected,
                      f"preset enum starts with original IDs {expected}, got {actual}")
            else:
                check(actual == expected,
                      f"{name} enum IDs equal original {expected}, got {actual}")

        panel_classes = {panel.__name__: panel for panel in ui.classes}
        check(set(panel_classes) == set(CONTRACT["panels"]),
              f"registered panel classes equal baseline: {sorted(panel_classes)}")
        for name, expected in CONTRACT["panels"].items():
            panel = panel_classes.get(name)
            check(panel is not None, f"panel {name} is present in ui.classes")
            if panel is None:
                continue
            check(bpy.types.Panel.bl_rna_get_subclass_py(name, None) is panel,
                  f"panel {name} is registered with Blender")
            check(panel.bl_space_type == "PROPERTIES",
                  f"{name} lives in Properties, got {panel.bl_space_type}")
            check(panel.bl_region_type == "WINDOW",
                  f"{name} uses the Properties window region")
            check(getattr(panel, 'bl_context', '') == "scene",
                  f"{name} is in Scene Properties, got {getattr(panel, 'bl_context', '')!r}")
            check(getattr(panel, 'bl_parent_id', '') == expected["parent"],
                  f"{name} parent is {expected['parent']!r}, got {getattr(panel, 'bl_parent_id', '')!r}")
            croquis_context = SimpleNamespace(scene=SimpleNamespace(
                render=SimpleNamespace(engine="CROQUIS_GPU")))
            other_context = SimpleNamespace(scene=SimpleNamespace(
                render=SimpleNamespace(engine="BLENDER_EEVEE")))
            check(panel.poll(croquis_context), f"{name} is visible with Croquis active")
            check(not panel.poll(other_context), f"{name} is hidden with another engine active")

        pinned_scene = bpy.data.scenes.new("Croquis panel poll scene")
        try:
            pinned_context = SimpleNamespace(
                scene=SimpleNamespace(render=SimpleNamespace(engine="BLENDER_EEVEE")),
                space_data=SimpleNamespace(pin_id=pinned_scene))
            pinned_scene.render.engine = "CROQUIS_GPU"
            check(all(panel.poll(pinned_context) for panel in panel_classes.values()),
                  "Scene Properties panels follow the scene pinned in the editor")
            pinned_scene.render.engine = "BLENDER_EEVEE"
            check(not any(panel.poll(pinned_context) for panel in panel_classes.values()),
                  "a pinned scene with another engine hides Croquis panels")
        finally:
            bpy.data.scenes.remove(pinned_scene)

        original_gpu_check = props.gpu_compute_available
        try:
            props.gpu_compute_available = lambda: False
            cpu_default_scene = bpy.data.scenes.new("Croquis CPU default scene")
            check(cpu_default_scene.croquis.processing_mode == "cpu",
                  "new scenes default to CPU without compute and SSBO support")
            bpy.data.scenes.remove(cpu_default_scene)
            props.gpu_compute_available = lambda: True
            hybrid_default_scene = bpy.data.scenes.new("Croquis hybrid default scene")
            check(hybrid_default_scene.croquis.processing_mode == "cpu_gpu",
                  "new scenes default to CPU + GPU when compute and SSBO are supported")
            bpy.data.scenes.remove(hybrid_default_scene)
        finally:
            props.gpu_compute_available = original_gpu_check

        legacy_scene = bpy.data.scenes.new("Croquis legacy mode scene")
        try:
            props._migrate_processing_mode(legacy_scene)
            check(legacy_scene.croquis.processing_mode == "cpu_gpu",
                  "legacy scenes without a saved mode migrate to CPU + GPU")
        finally:
            bpy.data.scenes.remove(legacy_scene)

        parsed_panels = _panel_ast_inventory()
        check('film_transparent' in parsed_panels['CROQUIS_PT_composition'].controls,
              'transparent film is accessible without a native Eevee Film panel')
        for name, expected in CONTRACT["panels"].items():
            panel = parsed_panels.get(name)
            check(panel is not None, f"{name} has draw code")
            if panel is None:
                continue
            expected_controls = set(expected["controls"]) - {"draw", "save"}
            check(expected_controls <= panel.controls,
                  f"{name} retains original controls; missing {sorted(expected_controls - panel.controls)}")
            check(set(expected.get("operators", ())) <= panel.operators,
                  f"{name} retains original operators; missing "
                  f"{sorted(set(expected.get('operators', ())) - panel.operators)}")

        for name, condition in CONTRACT["conditional_controls"].items():
            found = [panel.condition_paths.get(name, []) for panel in parsed_panels.values()]
            check(any(condition in paths for paths in found),
                  f"conditional control {name} remains under {condition!r}")

        operator_classes = [*ops.classes, *styles.classes]
        registered_operators = {}
        for operator_class in operator_classes:
            if getattr(operator_class, "bl_idname", ""):
                registered_operators[operator_class.bl_idname] = operator_class
        check(set(CONTRACT["operators"]) <= set(registered_operators),
              "all original operator IDs remain registered: "
              f"missing {sorted(set(CONTRACT['operators']) - set(registered_operators))}")
        for identifier in CONTRACT["operators"]:
            operator_class = registered_operators.get(identifier)
            if operator_class is not None:
                actual_operator = getattr(bpy.ops.croquis, identifier.split('.')[-1]).get_rna_type()
                check(actual_operator.identifier == operator_class.__name__,
                      f"operator {identifier} is registered with Blender")

        check([item[0] for item in ops.FORMATS] == CONTRACT["save_formats"],
              "save operator still offers original PNG/SVG/PDF formats")

        from croquis_blender import rendering
        from croquis_blender.rendering import ProcessingModeUnavailable, create_renderer
        gpu_modules_before = {name for name in sys.modules
                              if name.startswith("croquis_blender.rendering.gpu")}
        cpu_renderer = create_renderer("cpu")
        check(cpu_renderer.backend == "cpu", "CPU mode selects the CPU renderer")
        cpu_renderer.close()
        original_mode, original_preset = settings.processing_mode, settings.preset
        settings.processing_mode = "cpu"
        check(settings.preset == original_preset,
              "changing processing mode does not change the artistic preset")
        settings.processing_mode = original_mode
        gpu_modules_after = {name for name in sys.modules
                             if name.startswith("croquis_blender.rendering.gpu")}
        check(gpu_modules_after == gpu_modules_before,
              "CPU mode does not import or initialize the Croquis GPU pipeline")
        try:
            create_renderer("gpu")
        except ProcessingModeUnavailable:
            gpu_only_unavailable = True
        else:
            gpu_only_unavailable = False
        check(gpu_only_unavailable,
              "GPU-only mode is unavailable until every drawing pass is supported")
        original_gpu_capability_check = rendering.gpu_compute_available
        try:
            rendering.gpu_compute_available = lambda: False
            try:
                create_renderer("cpu_gpu")
            except ProcessingModeUnavailable:
                hybrid_unavailable = True
            else:
                hybrid_unavailable = False
            check(hybrid_unavailable,
                  "CPU + GPU reports missing compute support instead of falling back")
        finally:
            rendering.gpu_compute_available = original_gpu_capability_check
        check({name for name in sys.modules
               if name.startswith("croquis_blender.rendering.gpu")} == gpu_modules_before,
              "unavailable modes do not initialize Croquis GPU pass resources")
        save_class = registered_operators.get("croquis.save")
        if save_class is not None:
            fmt_prop = bpy.ops.croquis.save.get_rna_type().properties.get('format')
            check(fmt_prop is not None, "save format is present in registered operator RNA")
            if fmt_prop is not None:
                check(_enum_identifiers(fmt_prop) == CONTRACT["save_formats"],
                      "registered save operator enum offers PNG/SVG/PDF")
    finally:
        croquis.unregister()


run_contract()
report = {'status': 'failed' if failures else 'passed',
          'reference_commit': 'e4169f502bbdff1536ca54c0c9cb2f589bee5968',
          'properties': list(CONTRACT['properties']), 'panels': list(CONTRACT['panels']),
          'operators': CONTRACT['operators'], 'presets': CONTRACT['presets'],
          'failures': failures}
Path(os.environ['CROQUIS_TEST_OUT'], 'feature-contract.json').write_text(
    json.dumps(report, indent=2), encoding='utf-8')
print("FEATURE_CONTRACT_FAILURES:", len(failures))
for failure in failures:
    print("FAIL:", failure)
sys.exit(1 if failures else 0)
