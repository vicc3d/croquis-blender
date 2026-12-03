#!/usr/bin/env python3
"""Isolated, fail-closed Croquis checks for Blender 5.3.

Every Blender check runs in a fresh factory-startup process and private profile.
Suites that need engine functionality which does not exist yet are reported as
not implemented (exit 2), never as a successful skip.
"""
from __future__ import annotations

import argparse
import html
import hashlib
import json
import os
import platform
import signal
import shutil
import subprocess
import sys
import time
import uuid
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
UNIMPLEMENTED = {}
SCRIPTS = {
    "core": [ROOT / "tests" / "check_contracts.py"],
    "blender": [ROOT / "tests" / "check_i18n.py", ROOT / "tests" / "check_draw.py",
                 ROOT / "tests" / "cache_regression.py", ROOT / 'tests' / 'check_feature_contract.py',
                 ROOT / 'tests' / 'shadow_batch_smoke.py',
                 ROOT / 'tests' / 'raster_composite_smoke.py',
                 ROOT / 'tests' / 'marker_grid_smoke.py',
                 ROOT / 'tests' / 'cpu_cache_smoke.py'],
    "gpu": [ROOT / "tests" / "gpu_smoke.py", ROOT / "tests" / "gpu_shadow_smoke.py", ROOT / "tests" / "gpu_paint_smoke.py",
            ROOT / "tests" / "gpu_face_maps_smoke.py",
            ROOT / "tests" / "gpu_material_ties_smoke.py",
            ROOT / 'tests' / 'gpu_visibility_runs_smoke.py',
            ROOT / 'tests' / 'gpu_mixed_instances_smoke.py',
            ROOT / "tests" / "gpu_watercolour_smoke.py", ROOT / "tests" / "gpu_raster_smoke.py",
            ROOT / "tests" / "engine_f12_smoke.py", ROOT / 'tests' / 'gpu_presentation_smoke.py',
            ROOT / 'tests' / 'gpu_cache_smoke.py',
            ROOT / 'tests' / 'gpu_color_management_smoke.py',
            ROOT / 'tests' / 'nextgen_api_probe.py',
            ROOT / 'tests' / 'nextgen_phase2_smoke.py',
            ROOT / 'tests' / 'nextgen_phase3_smoke.py',
            ROOT / 'tests' / 'nextgen_phase4_smoke.py'],
    "visual": [ROOT / "tests" / "check_draw.py"],
    "performance": [ROOT / "tests" / "performance_acceptance.py",
                    ROOT / "tests" / "performance_edit_matrix.py"],
    "viewport": [ROOT / "tests" / "viewport_smoke.py", ROOT / 'tests' / 'cpu_viewport_smoke.py',
                  ROOT / 'tests' / 'viewport_publication.py',
                  ROOT / 'tests' / 'viewport_lifecycle_smoke.py',
                  ROOT / 'tests' / 'render_settings_smoke.py',
                  ROOT / 'tests' / 'viewport_walk_benchmark.py',
                  ROOT / 'tests' / 'nextgen_viewport_smoke.py'],
    "package": [ROOT / "tests" / "package_smoke.py"],
    "project": [ROOT / 'tests' / 'perf_saved_scene.py',
                ROOT / 'tests' / 'perf_saved_scene_cpu.py',
                ROOT / 'tests' / 'compare_saved_scene.py'],
}


def source_fingerprint() -> dict:
    """Identify the actual extension sources, including uncommitted changes."""
    source = ROOT / 'croquis_blender'
    digest = hashlib.sha256()
    count = 0
    for path in sorted(source.rglob('*')):
        if not path.is_file() or '__pycache__' in path.parts or path.suffix == '.pyc':
            continue
        name = path.relative_to(source).as_posix()
        digest.update(name.encode('utf-8') + b'\0' + hashlib.sha256(path.read_bytes()).digest())
        count += 1
    return {'sha256': digest.hexdigest(), 'files': count,
            'scope': 'extension_sources_excluding_bytecode'}


def validation_fingerprint() -> dict:
    """Freeze the gates and their inputs as well as the implementation."""
    paths = [p for directory in ('tests', 'tools', 'requirements', '.github/workflows')
             for p in (ROOT/directory).rglob('*') if p.is_file()
             and '__pycache__' not in p.parts and '.pytest_cache' not in p.parts
             and p.suffix != '.pyc']
    digest = hashlib.sha256()
    for path in sorted(paths, key=lambda p: p.relative_to(ROOT).as_posix()):
        name = path.relative_to(ROOT).as_posix()
        digest.update(name.encode('utf-8') + b'\0' + hashlib.sha256(path.read_bytes()).digest())
    return {'sha256': digest.hexdigest(), 'files': len(paths),
            'scope': 'tests_baselines_tools_requirements_workflows_excluding_bytecode'}


def bootstrap_store_check(args, cli_args, run_dir):
    """The Store launcher grants the package identity needed by its binary.

    The alias exits before Blender. Wait for the runner's own final manifest,
    rather than treating the launcher's zero exit code as a passed check.
    """
    launcher = (args.store_launcher or Path(os.environ.get('LOCALAPPDATA', '')) /
                'Microsoft/WindowsApps/blender-launcher.exe').resolve()
    if not launcher.is_file():
        raise RuntimeError('Blender Store launcher not found; specify --store-launcher')
    if run_dir.exists():
        raise FileExistsError(f'Check output already exists: {run_dir}')
    profile = run_dir.parent / (run_dir.name + '-launcher-profile')
    profile.mkdir(parents=True, exist_ok=False)
    env = os.environ.copy()
    env['CROQUIS_STORE_BOOTSTRAPPED'] = '1'
    for variable, folder in (('BLENDER_USER_CONFIG', 'config'),
            ('BLENDER_USER_SCRIPTS', 'scripts'), ('BLENDER_USER_DATAFILES', 'data'),
            ('BLENDER_USER_EXTENSIONS', 'extensions'), ('TEMP', 'temp'), ('TMP', 'temp')):
        (profile/folder).mkdir(exist_ok=True)
        env[variable] = str(profile/folder)
    if args.blender_deps:
        env['CROQUIS_TEST_DEPENDENCIES'] = str(args.blender_deps.resolve())
    elif sys.version_info[:2] == (3, 13):
        env['CROQUIS_TEST_DEPENDENCIES'] = os.pathsep.join(
            p for p in sys.path if 'site-packages' in p)
    forwarded = list(cli_args)
    if args.output is None:
        forwarded += ['--output', str(run_dir)]
    if args.python_exe is None:
        forwarded += ['--python-exe', sys.executable]
    cmd = [str(launcher), '--background', '--factory-startup', '--python-exit-code', '1',
           '--python', str(Path(__file__).resolve()), '--', *forwarded]
    with (profile/'launcher.log').open('w', encoding='utf-8') as log:
        subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
                         creationflags=subprocess.CREATE_NO_WINDOW)
    manifest_path = run_dir/'manifest.json'
    started = time.monotonic()
    while True:
        if manifest_path.is_file():
            try:
                manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
            except (OSError, json.JSONDecodeError):
                manifest = {}
            status = manifest.get('status')
            if status in {'passed', 'failed', 'incomplete'}:
                print(f"{status}: {run_dir/'report.html'}")
                return {'passed': 0, 'failed': 1, 'incomplete': 2}[status]
        elapsed = time.monotonic()-started
        if elapsed > 30 and not manifest_path.exists():
            raise RuntimeError(f'Store Blender did not start the check runner. See {profile / "launcher.log"}')
        if elapsed > args.gpu_lock_timeout + args.timeout*sum(map(len, SCRIPTS.values())) + 60:
            raise TimeoutError('Store check did not publish a final manifest')
        time.sleep(.25)


def terminate_tree(proc: subprocess.Popen) -> None:
    """End a timed-out runner and any children it started."""
    if proc.poll() is not None:
        return
    if os.name == "nt":
        subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
    else:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    proc.wait()


def process_group_options() -> dict:
    return {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == "nt" else {"start_new_session": True}


def acquire_gpu_lock(timeout: int):
    """Serialize physical GPU suites that share the local device."""
    path = ROOT / "build" / "checks" / ".gpu-exclusive.lock"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.touch(exist_ok=True)
    handle = path.open("r+b")
    if path.stat().st_size == 0:
        handle.write(b"\0")
        handle.flush()
    started = time.monotonic()
    while True:
        try:
            handle.seek(0)
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            return handle, time.monotonic() - started, str(path)
        except OSError:
            if time.monotonic() - started >= timeout:
                handle.close()
                raise TimeoutError(f"GPU device lock not acquired in {timeout}s: {path}")
            time.sleep(1.0)


def release_gpu_lock(handle) -> None:
    if os.name == "nt":
        import msvcrt
        handle.seek(0)
        msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
    else:
        import fcntl
        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
    handle.close()


def write_reports(run_dir: Path, manifest: dict) -> None:
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    testsuite = ET.Element("testsuite", name="croquis", tests=str(len(manifest["results"])),
                           failures=str(sum(r["status"] == "failed" for r in manifest["results"])),
                           skipped=str(sum(r["status"] == "not_implemented" for r in manifest["results"])))
    for result in manifest["results"]:
        case = ET.SubElement(testsuite, "testcase", name=result["suite"],
                             time=f'{result.get("elapsed_seconds", 0):.3f}')
        if result["status"] == "failed":
            fail = ET.SubElement(case, "failure", message=result.get("reason", "process failed"))
            fail.text = result.get("log", "")
        elif result["status"] == "not_implemented":
            ET.SubElement(case, "skipped", message=result.get("reason", "not implemented"))
    ET.ElementTree(testsuite).write(run_dir / "junit.xml", encoding="utf-8", xml_declaration=True)
    rows = []
    for r in manifest["results"]:
        links = ""
        if r.get("artifact_dir"):
            folder = Path(r["artifact_dir"])
            entries = []
            for file in sorted(folder.glob("*")):
                if file.is_file() and file.name != "stdout.log":
                    relative = Path("artifacts") / folder.name / file.name
                    label = html.escape(file.name)
                    entries.append(f"<a href='{html.escape(relative.as_posix())}'>{label}</a>")
                    if file.suffix.lower() == ".png":
                        entries.append(f"<a href='{html.escape(relative.as_posix())}'><img src='{html.escape(relative.as_posix())}' alt='{label}' style='max-width:240px;max-height:160px'></a>")
            links = "<br>".join(entries)
        rows.append("<tr><td>{}</td><td class='{}'>{}</td><td>{}</td><td>{}<br>{}</td></tr>".format(
            html.escape(r["suite"]), html.escape(r["status"]), html.escape(r["status"]),
            html.escape(str(r.get("elapsed_seconds", ""))), html.escape(r.get("reason", r.get("log", ""))[:4000]), links))
    page = """<!doctype html><meta charset='utf-8'><title>Croquis checks</title>
<style>body{{font:15px system-ui;margin:2rem}}table{{border-collapse:collapse;width:100%}}td,th{{border:1px solid #bbb;padding:.5rem;text-align:left}}.passed{{color:#176b32}}.failed{{color:#a11}}.not_implemented{{color:#855b00}}</style>
<h1>Croquis check run: {id}</h1><p>Overall status: <b>{status}</b>. See manifest.json for environment and full paths.</p>
<table><thead><tr><th>Suite</th><th>Status</th><th>Seconds</th><th>Details / log tail</th></tr></thead><tbody>{rows}</tbody></table>""".format(
            id=html.escape(manifest["run_id"]), status=html.escape(manifest["status"]), rows="".join(rows))
    (run_dir / "report.html").write_text(page, encoding="utf-8")


def run_blender(blender: Path, script: Path, out: Path, profile: Path,
                backend: str | None, timeout: int, name: str, blend: Path | None = None) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    for folder in ("config", "scripts", "data", "cache", "extensions"):
        (profile / folder).mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.update({"BLENDER_USER_CONFIG": str(profile / "config"),
                "BLENDER_USER_SCRIPTS": str(profile / "scripts"),
                "BLENDER_USER_DATAFILES": str(profile / "data"),
                "BLENDER_USER_CACHE": str(profile / "cache"),
                "BLENDER_USER_EXTENSIONS": str(profile / "extensions"),
                "CROQUIS_TEST_OUT": str(out),
                "CROQUIS_TEST_DEPENDENCIES": os.pathsep.join(
                    [p for p in sys.path if 'site-packages' in p]
                    + os.environ.get('PYTHONPATH', '').split(os.pathsep)
                    + os.environ.get('CROQUIS_TEST_DEPENDENCIES', '').split(os.pathsep)),
                "CROQUIS_GPU_BACKEND": backend or ""})
    cmd = [str(blender)]
    if backend:
        cmd += ["--gpu-backend", backend]
    windowed = script.name in {'viewport_smoke.py', 'cpu_viewport_smoke.py',
                               'viewport_publication.py', 'render_settings_smoke.py',
                               'viewport_lifecycle_smoke.py', 'viewport_walk_benchmark.py',
                               'nextgen_viewport_smoke.py'}
    cmd += ([] if windowed else ['--background'])
    cmd += ["--factory-startup", "--python-exit-code", "1"]
    if blend is not None:
        cmd.append(str(blend))
    cmd += ['--python', str(script)]
    if windowed:
        dimensions = (('1900', '1080') if script.name in {
                            'viewport_publication.py', 'viewport_lifecycle_smoke.py',
                            'viewport_walk_benchmark.py'} else
                      ('1100', '1000') if script.name == 'render_settings_smoke.py' else ('900', '680'))
        cmd += ['--window-geometry', '0', '0', *dimensions]
    options = process_group_options()
    if windowed and os.name == 'nt':
        startup = subprocess.STARTUPINFO()
        startup.dwFlags |= subprocess.STARTF_USESHOWWINDOW
        startup.wShowWindow = 0
        options['startupinfo'] = startup
    if script.name == "check_draw.py":
        cmd += ["--", str(out)]
    started = time.perf_counter()
    log_path = out / "stdout.log"
    input_info = None
    try:
        if blend is not None:
            stamp = blend.stat()
            with blend.open('rb') as stream:
                digest = hashlib.file_digest(stream, 'sha256').hexdigest()
            input_info = {'path': str(blend), 'bytes': stamp.st_size,
                          'mtime_ns': stamp.st_mtime_ns, 'sha256': digest}
        with log_path.open("w", encoding="utf-8", errors="replace") as log:
            proc = subprocess.Popen(cmd, cwd=out, env=env, stdout=log, stderr=subprocess.STDOUT,
                                    **options)
            try:
                code = proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                terminate_tree(proc)
                code = 124
                log.write("\nTIMEOUT: Blender exceeded {} seconds and was terminated.\n".format(timeout))
        status = "passed" if code == 0 else "failed"
        reason = "" if code == 0 else ("timeout" if code == 124 else f"Blender exited {code}")
    except OSError as exc:
        code, status, reason = 125, "failed", f"could not launch Blender: {exc!r}"
        log_path.write_text(reason, encoding="utf-8")
    payloads = {}
    for report_path in out.glob("*.json"):
        try:
            payloads[report_path.name] = json.loads(report_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            payloads[report_path.name] = {"status": "invalid_json"}
    bad_reports = [key for key, value in payloads.items()
                   if value.get('status') in {'failed', 'invalid_json'}]
    if bad_reports:
        status, reason = 'failed', 'Failed result reports: ' + ', '.join(bad_reports)
    if blend is not None and input_info is not None:
        try:
            stamp = blend.stat()
            if (stamp.st_size, stamp.st_mtime_ns) != (input_info['bytes'], input_info['mtime_ns']):
                status, reason = 'failed', 'Input blend changed during this check; results are not a fixed reference'
        except OSError:
            status, reason = 'failed', 'Input blend disappeared during this check'
    required_reports = {
        'viewport_smoke.py': 'viewport-smoke.json',
        'cpu_viewport_smoke.py': 'cpu-viewport-smoke.json',
        'viewport_publication.py': 'viewport-publication.json',
        'viewport_lifecycle_smoke.py': 'viewport-lifecycle-smoke.json',
        'render_settings_smoke.py': 'render-settings-smoke.json',
        'check_feature_contract.py': 'feature-contract.json',
        'shadow_batch_smoke.py': 'shadow-batch-smoke.json',
        'raster_composite_smoke.py': 'raster-composite-smoke.json',
        'cpu_cache_smoke.py': 'cpu-cache-smoke.json',
        'marker_grid_smoke.py': 'marker-grid-smoke.json',
        'gpu_visibility_runs_smoke.py': 'gpu-visibility-runs-smoke.json',
        'gpu_mixed_instances_smoke.py': 'gpu-mixed-instances-smoke.json',
        'package_smoke.py': 'package-smoke.json',
        'performance_acceptance.py': 'performance-acceptance.json',
        'performance_edit_matrix.py': 'performance-edit-matrix.json',
        'nextgen_api_probe.py': 'nextgen-api-probe.json',
        'nextgen_phase2_smoke.py': 'nextgen-phase2-smoke.json',
        'nextgen_phase3_smoke.py': 'nextgen-phase3-smoke.json',
        'nextgen_phase4_smoke.py': 'nextgen-phase4-smoke.json',
        'nextgen_viewport_smoke.py': 'nextgen-viewport-smoke.json',
    }
    required_report = required_reports.get(script.name)
    if required_report and required_report not in payloads:
        status, reason = 'failed', 'Required result report was not produced'
    return {"suite": name, "script": str(script), "artifact_dir": str(out), "exit_code": code,
            "elapsed_seconds": time.perf_counter() - started, "status": status,
            "reason": reason, "log": log_path.read_text(encoding="utf-8", errors="replace")[-12000:],
            "reports": payloads, 'input_blend': input_info}


def run_python_core(python_exe: Path, out: Path, timeout: int) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    junit = out / "pytest.xml"
    core_tests = [
        ROOT / "tests" / "test_core_contracts.py",
        ROOT / "tests" / "test_plane_keys.py",
        ROOT / "tests" / "test_visibility_depth_buffer.py",
        ROOT / "tests" / "test_raster_composite.py",
        ROOT / "tests" / "test_ground_shadow_batch.py",
        ROOT / "tests" / "test_nextgen_core.py",
        ROOT / "tests" / "test_nextgen_phase2.py",
        ROOT / "tests" / "test_nextgen_phase3.py",
        ROOT / "tests" / "test_nextgen_phase4.py",
    ]
    cmd = [str(python_exe), "-m", "pytest", "-q",
           *(str(path) for path in core_tests),
           f"--junitxml={junit}"]
    started = time.perf_counter()
    log_path = out / "stdout.log"
    try:
        with log_path.open("w", encoding="utf-8", errors="replace") as log:
            proc = subprocess.Popen(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                    **process_group_options())
            try:
                code = proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                terminate_tree(proc)
                code = 124
                log.write(f"\nTIMEOUT: pytest exceeded {timeout} seconds and was terminated.\n")
        status = "passed" if code == 0 else "failed"
        reason = "" if code == 0 else ("timeout" if code == 124 else f"pytest exited {code}")
    except OSError as exc:
        code, status, reason = 125, "failed", f"could not launch pytest: {exc!r}"
        log_path.write_text(reason, encoding="utf-8")
    return {"suite": "core_cpython", "script": str(ROOT / "tests" / "test_core_contracts.py"),
            "artifact_dir": str(out), "exit_code": code,
            "elapsed_seconds": time.perf_counter() - started, "status": status,
            "reason": reason, "log": log_path.read_text(encoding="utf-8", errors="replace")[-12000:]}


def run_visual_compare(python_exe: Path, current_dir: Path, out: Path,
                       timeout: int, cases: list[str] | None) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    junit = out / "visual-comparison.xml"
    cmd = [str(python_exe), str(ROOT / "tests" / "compare_baselines.py"),
           "--baseline-dir", str(ROOT / "tests" / "baselines" / "e4169f5"),
           "--current-dir", str(current_dir), "--out", str(out)]
    for case in cases or []:
        cmd += ["--case", case]
    started = time.perf_counter()
    log_path = out / "stdout.log"
    try:
        with log_path.open("w", encoding="utf-8", errors="replace") as log:
            proc = subprocess.Popen(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                    **process_group_options())
            try:
                code = proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                terminate_tree(proc)
                code = 124
                log.write(f"\nTIMEOUT: baseline comparison exceeded {timeout} seconds.\n")
        status = "passed" if code == 0 else "failed"
        reason = "" if code == 0 else ("timeout" if code == 124 else f"baseline comparator exited {code}")
    except OSError as exc:
        code, status, reason = 125, "failed", f"could not launch baseline comparator: {exc!r}"
        log_path.write_text(reason, encoding="utf-8")
    report_path = out / "baseline-comparison.json"
    reports = {}
    if report_path.is_file():
        try:
            reports[report_path.name] = json.loads(report_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            reports[report_path.name] = {"status": "invalid_json"}
    return {"suite": "visual_cpu_baseline", "script": str(ROOT / "tests" / "compare_baselines.py"),
            "artifact_dir": str(out), "exit_code": code,
            "elapsed_seconds": time.perf_counter() - started, "status": status,
            "reason": reason, "log": log_path.read_text(encoding="utf-8", errors="replace")[-12000:],
            "reports": reports}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--blender", required=True, help="Blender 5.3 executable")
    ap.add_argument("--suite", choices=("core", "blender", "gpu", "visual", "viewport", "performance", "package", "project", "all"), default="all")
    ap.add_argument('--blend', type=Path, help='Saved project to read in isolated project/viewport checks')
    ap.add_argument('--store-launcher', type=Path, help='Optional Blender Microsoft Store execution alias')
    ap.add_argument('--blender-deps', type=Path, help='Blender-compatible development dependencies (Python 3.13)')
    ap.add_argument("--backend", choices=("vulkan", "opengl"))
    ap.add_argument("--timeout", type=int, default=600)
    ap.add_argument("--gpu-lock-timeout", type=int, default=3600,
                    help="Maximum wait for exclusive use of the physical GPU")
    ap.add_argument("--python-exe", type=Path, help="CPython used for core pytest (defaults to this runner)")
    ap.add_argument("--case", choices=("colour_marker", "watercolour", "hatched"), action="append",
                    help="Limit visual baseline cases (repeatable)")
    ap.add_argument('--check', action='append', choices=sorted({s.stem for v in SCRIPTS.values() for s in v}),
                    help='Run only named Blender checks within the selected suite (repeatable)')
    ap.add_argument("--output", type=Path, help="Optional run directory; otherwise build/checks/<run-id>")
    cli_args = sys.argv[1:]
    # Also allow the runner to be started as a Blender Python script on hosts
    # where the Blender executable cannot be launched directly by the shell.
    if "--" in cli_args:
        cli_args = cli_args[cli_args.index("--") + 1:]
    args = ap.parse_args(cli_args)
    if args.blender_deps:
        if not args.blender_deps.is_dir():
            ap.error('--blender-deps must be a directory of Python 3.13 packages')
        os.environ['CROQUIS_TEST_DEPENDENCIES'] = str(args.blender_deps.resolve())
    if args.suite == 'project' and (args.blend is None or not args.blend.is_file()):
        ap.error('--suite project requires an existing --blend file')
    if args.blend is not None and not args.blend.is_file():
        ap.error('--blend must name an existing file')
    selected = ("core", "blender", "gpu", "visual", "viewport", "performance", "package") if args.suite == "all" else (args.suite,)
    if args.check:
        available = {s.stem for name in selected for s in SCRIPTS.get(name, [])}
        if not set(args.check) <= available:
            ap.error('--check must name a check in the selected suite')
    blender = Path(args.blender).resolve()
    if not blender.is_file():
        ap.error(f"Blender executable does not exist: {blender}")
    run_id = time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:8]
    run_dir = args.output.resolve() if args.output else ROOT / "build" / "checks" / run_id
    if (os.name == 'nt' and 'windowsapps' in str(blender).lower()
            and 'bpy' not in sys.modules and not os.environ.get('CROQUIS_STORE_BOOTSTRAPPED')):
        return bootstrap_store_check(args, cli_args, run_dir)
    run_dir.mkdir(parents=True, exist_ok=False)
    (run_dir / "artifacts").mkdir()
    manifest = {"run_id": run_id, "timestamp": time.time(), "suite_requested": args.suite,
                "checks_requested": args.check, "suites_selected": selected,
                "visual_cases_requested": args.case,
                "backend_requested": args.backend, "blender_executable": str(blender),
                "host": platform.platform(), "runner_python": sys.version,
                "source_tree": source_fingerprint(),
                "validation_tree": validation_fingerprint(),
                "status": "running", "results": [],
                "artifacts_dir": str(run_dir / "artifacts")}
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    profile = run_dir / "profile"
    rc = 0
    for name in selected:
        if name in UNIMPLEMENTED:
            manifest["results"].append({"suite": name, "status": "not_implemented", "exit_code": None,
                                        "elapsed_seconds": 0, "reason": UNIMPLEMENTED[name]})
            continue
        if name == "core":
            python_exe = args.python_exe.resolve() if args.python_exe else Path(sys.executable).resolve()
            result = run_python_core(python_exe, run_dir / "artifacts" / "core-cpython", args.timeout)
            manifest["results"].append(result)
            if result["status"] == "failed":
                rc = 1
        gpu_lock = None
        if name in {"gpu", "viewport", "package", "performance", "project"}:
            try:
                gpu_lock, lock_wait, lock_path = acquire_gpu_lock(args.gpu_lock_timeout)
                manifest["gpu_lock"] = {"exclusive": True, "path": lock_path,
                                        "wait_seconds": lock_wait}
            except TimeoutError as exc:
                manifest["results"].append({"suite": "gpu", "status": "failed", "exit_code": 125,
                                            "elapsed_seconds": args.gpu_lock_timeout,
                                            "reason": str(exc)})
                manifest["gpu_lock"] = {"exclusive": False, "error": str(exc)}
                rc = 1
                continue
        for idx, script in enumerate(SCRIPTS[name]):
            if args.check and script.stem not in args.check:
                continue
            if not script.is_file():
                result = {"suite": name, "status": "failed", "exit_code": 2, "elapsed_seconds": 0,
                          "reason": f"required test script missing: {script}"}
            else:
                suffix = f"-{idx + 1}" if len(SCRIPTS[name]) > 1 else ""
                result = run_blender(blender, script, run_dir / "artifacts" / f"{name}{suffix}",
                                     profile / name, args.backend, args.timeout, name,
                                     blend=args.blend.resolve() if args.blend is not None and name in {'project', 'viewport'} else None)
            manifest["results"].append(result)
            if result["status"] == "failed":
                rc = 1
        if name == "visual":
            current_dir = run_dir / "artifacts" / "visual"
            result = run_visual_compare(
                args.python_exe.resolve() if args.python_exe else Path(sys.executable).resolve(),
                current_dir, run_dir / "artifacts" / "visual-compare", args.timeout, args.case)
            manifest["results"].append(result)
            if result["status"] == "failed":
                rc = 1
        if gpu_lock is not None:
            release_gpu_lock(gpu_lock)
    manifest['source_tree_after'] = source_fingerprint()
    if manifest['source_tree_after'] != manifest['source_tree']:
        manifest['results'].append({'suite': 'source_snapshot', 'status': 'failed',
            'exit_code': 1, 'elapsed_seconds': 0,
            'reason': 'Extension source changed during this run; repeat against fixed sources'})
    manifest['validation_tree_after'] = validation_fingerprint()
    if manifest['validation_tree_after'] != manifest['validation_tree']:
        manifest['results'].append({'suite': 'validation_snapshot', 'status': 'failed',
            'exit_code': 1, 'elapsed_seconds': 0,
            'reason': 'Validation code or baselines changed during this run; repeat against fixed gates'})
    failed = any(r["status"] == "failed" for r in manifest["results"])
    incomplete = any(r["status"] == "not_implemented" for r in manifest["results"])
    manifest["status"] = "failed" if failed else "incomplete" if incomplete else "passed"
    manifest["not_implemented"] = [r["suite"] for r in manifest["results"] if r["status"] == "not_implemented"]
    write_reports(run_dir, manifest)
    print(json.dumps(manifest, indent=2))
    print(f"Reports: {run_dir / 'manifest.json'} | {run_dir / 'junit.xml'} | {run_dir / 'report.html'}")
    return rc or (2 if incomplete else 0)


if __name__ == "__main__":
    raise SystemExit(main())
