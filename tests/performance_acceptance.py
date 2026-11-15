"""Thirty completed warm camera edits per style on 1.7M unique triangles."""
import json
import os
import subprocess
import sys
import traceback
from pathlib import Path

import bpy
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
out = Path(os.environ['CROQUIS_TEST_OUT'])
out.mkdir(parents=True, exist_ok=True)
report = {'status': 'running', 'suite': 'performance', 'styles': {},
          'scope': 'unique_geometry_30_warm_camera_edits_1080p',
          'instance_and_geometry_edit_matrix': 'separate_check_performance_edit_matrix', 'target_p95_ms': 1000}
try:
    # Children own GPU contexts, so repeated styles cannot reuse an earlier
    # style's output or leak GPU allocations into a later measurement.
    styles = ('ink', 'grey_marker', 'colour_marker', 'watercolour', 'hatched', 'contrast')
    for style in styles:
        folder = out / style
        folder.mkdir()
        env = os.environ.copy()
        env.update(CROQUIS_TEST_OUT=str(folder), CROQUIS_PERF_GRID='922',
                   CROQUIS_PERF_FRAMES='31', CROQUIS_PERF_STYLE=style)
        cmd = [bpy.app.binary_path, '--gpu-backend', os.environ.get('CROQUIS_GPU_BACKEND') or 'vulkan',
               '--background', '--factory-startup', '--python-exit-code', '1',
               '--python', str(ROOT/'tests/perf_gpu.py')]
        with (folder/'stdout.log').open('w', encoding='utf-8') as log:
            run = subprocess.run(cmd, cwd=folder, env=env, stdout=log, stderr=subprocess.STDOUT,
                                 timeout=300)
        if run.returncode:
            raise AssertionError(f'{style}: benchmark exited {run.returncode}')
        data = json.loads((folder/'gpu-performance.json').read_text(encoding='utf-8'))
        requested = os.environ.get('CROQUIS_GPU_BACKEND') or 'vulkan'
        if data['backend'] != requested:
            raise AssertionError(f'{style}: requested {requested}, got {data["backend"]}')
        warm = [frame['full_frame_ms'] for frame in data['frames'] if not frame['cold']]
        if len(warm) != 30 or data['unique_triangles'] < 1700000:
            raise AssertionError(f'{style}: incomplete warm-edit fixture')
        p95 = float(np.percentile(warm, 95))
        report['styles'][style] = {'status': 'passed' if p95 <= 1000 else 'failed',
                                   'p95_ms': p95, 'median_ms': float(np.median(warm)),
                                   'cold_ms': data['frames'][0]['full_frame_ms'],
                                   'samples': len(warm), 'triangles': data['unique_triangles'],
                                   'backend': data['backend']}
        (out/'performance-acceptance.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    report['status'] = 'passed' if all(v['status'] == 'passed' for v in report['styles'].values()) else 'failed'
except Exception as exc:
    report['status'] = 'failed'
    report['error'] = repr(exc)
    report['traceback'] = traceback.format_exc()
finally:
    (out/'performance-acceptance.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print('CROQUIS_PERFORMANCE_RESULT=' + json.dumps(report))
sys.exit(0 if report['status'] == 'passed' else 1)
