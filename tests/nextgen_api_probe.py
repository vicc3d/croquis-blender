"""Phase 0 RHI probe for Blender 5.3 Vulkan & OpenGL capabilities and native DLL loading."""
import gc
import json
import os
import sys
import traceback
from pathlib import Path

import bpy
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

out_env = os.environ.get("CROQUIS_TEST_OUT")
out = Path(out_env) if out_env else (ROOT / "build" / "checks" / "manual-nextgen-probe")
out.mkdir(parents=True, exist_ok=True)

report = {
    "status": "failed",
    "suite": "nextgen_api_probe",
    "scope": "blender_5_3_rhi_vulkan_opengl_primitives_and_native_abi",
    "backend_requested": os.getenv("CROQUIS_GPU_BACKEND") or None,
    "probes": {},
}

_KEEPALIVE_FREE = []


def _create_unit_quad_batch(origin_zero_to_one: bool = True):
    import gpu
    if origin_zero_to_one:
        coords = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
    else:
        coords = [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)]
    fmt = gpu.types.GPUVertFormat()
    fmt.attr_add(id="pos", comp_type="F32", len=2, fetch_mode="FLOAT")
    vbo = gpu.types.GPUVertBuf(fmt, len(coords))
    vbo.attr_fill(id="pos", data=coords)
    batch = gpu.types.GPUBatch(type="TRIS", buf=vbo)
    return batch, vbo


def _read_tex_uint32(tex, width: int, height: int, channels: int) -> tuple[np.ndarray, dict]:
    """Read raw 32-bit uint texture via bit-cast view (avoids float-to-uint truncation)."""
    raw = tex.read()
    mv = memoryview(raw)
    meta = {"format": mv.format, "shape": list(mv.shape), "itemsize": mv.itemsize}
    arr = np.asarray(raw)
    if arr.dtype != np.uint32:
        arr = arr.view(np.uint32)
    shape = (height, width) if channels == 1 else (height, width, channels)
    return arr.reshape(shape).copy(), meta


def _probe_1_compute_to_instanced_vertex(gpu) -> dict:
    info_diag = {"status": "failed", "candidates_tested": {}}
    ssbo = cs = gfx = tex = fb = batch = vbo = init_buf = None
    try:
        init_arr = np.zeros(4 * 8, dtype=np.float32)
        init_buf = gpu.types.Buffer("FLOAT", len(init_arr), init_arr)
        ssbo = gpu.types.GPUStorageBuf(init_buf)

        cinfo = gpu.types.GPUShaderCreateInfo()
        cinfo.local_group_size(4, 1, 1)
        cinfo.typedef_source("struct ProbeInstance { vec4 rect; vec4 color; };")
        cinfo.storage_buf(0, "ProbeInstance", "instances[]", qualifiers={"WRITE"})
        cinfo.compute_source(r"""
            void main() {
                uint i = gl_GlobalInvocationID.x;
                if (i >= 4u) return;
                if (i == 0u) {
                    instances[i].rect = vec4(-0.9, -0.9, -0.1, -0.1);
                    instances[i].color = vec4(1.0, 0.0, 0.0, 1.0);
                } else if (i == 1u) {
                    instances[i].rect = vec4(0.1, -0.9, 0.9, -0.1);
                    instances[i].color = vec4(0.0, 1.0, 0.0, 1.0);
                } else if (i == 2u) {
                    instances[i].rect = vec4(-0.9, 0.1, -0.1, 0.9);
                    instances[i].color = vec4(0.0, 0.0, 1.0, 1.0);
                } else {
                    instances[i].rect = vec4(0.1, 0.1, 0.9, 0.9);
                    instances[i].color = vec4(1.0, 1.0, 0.0, 1.0);
                }
            }
        """)
        cs = gpu.shader.create_from_info(cinfo)
        cs.bind()
        cs.storage_block("instances", ssbo)
        gpu.compute.dispatch(cs, 1, 1, 1)

        w, h = 64, 64
        tex = gpu.types.GPUTexture((w, h), format="RGBA16F")
        fb = gpu.types.GPUFrameBuffer(color_slots=[tex])
        batch, vbo = _create_unit_quad_batch(origin_zero_to_one=True)

        selected = None
        for candidate in ("gpu_InstanceIndex", "gl_InstanceIndex", "gl_InstanceID"):
            try:
                ginfo = gpu.types.GPUShaderCreateInfo()
                ginfo.typedef_source("struct ProbeInstance { vec4 rect; vec4 color; };")
                ginfo.storage_buf(0, "ProbeInstance", "instances[]", qualifiers={"READ"})
                ginfo.vertex_in(0, "VEC2", "pos")
                iface = gpu.types.GPUStageInterfaceInfo("probe1_iface")
                iface.flat("VEC4", "v_color")
                ginfo.vertex_out(iface)
                ginfo.fragment_out(0, "VEC4", "fragColor")
                ginfo.vertex_source(f"""
                    void main() {{
                        uint inst_id = uint({candidate});
                        ProbeInstance inst = instances[inst_id];
                        vec2 ndc = mix(inst.rect.xy, inst.rect.zw, pos);
                        gl_Position = vec4(ndc, 0.0, 1.0);
                        v_color = inst.color;
                    }}
                """)
                ginfo.fragment_source(r"""
                    void main() {
                        fragColor = v_color;
                    }
                """)
                gfx = gpu.shader.create_from_info(ginfo)

                with fb.bind():
                    fb.clear(color=(0.0, 0.0, 0.0, 1.0))
                    gpu.state.depth_test_set("NONE")
                    gpu.state.blend_set("NONE")
                    gfx.bind()
                    gfx.storage_block("instances", ssbo)
                    batch.draw_instanced(gfx, instance_count=4)
                    raw = fb.read_color(0, 0, w, h, 4, 0, "FLOAT")

                pixels = np.asarray(raw, dtype=np.float32).reshape(h, w, 4)
                q_bl = pixels[16, 16].tolist()
                q_br = pixels[16, 48].tolist()
                q_tl = pixels[48, 16].tolist()
                q_tr = pixels[48, 48].tolist()
                expected_set = {(1.0, 0.0, 0.0, 1.0), (0.0, 1.0, 0.0, 1.0),
                                (0.0, 0.0, 1.0, 1.0), (1.0, 1.0, 0.0, 1.0)}
                observed = {
                    tuple(round(v, 2) for v in q_bl),
                    tuple(round(v, 2) for v in q_br),
                    tuple(round(v, 2) for v in q_tl),
                    tuple(round(v, 2) for v in q_tr),
                }
                exact_gl_order = (
                    np.allclose(q_bl, [1, 0, 0, 1], atol=1e-3)
                    and np.allclose(q_br, [0, 1, 0, 1], atol=1e-3)
                    and np.allclose(q_tl, [0, 0, 1, 1], atol=1e-3)
                    and np.allclose(q_tr, [1, 1, 0, 1], atol=1e-3)
                )
                ok = observed == expected_set
                info_diag["candidates_tested"][candidate] = {
                    "compiled": True,
                    "quadrant_samples": {"bl": q_bl, "br": q_br, "tl": q_tl, "tr": q_tr},
                    "gl_bottom_up_match": bool(exact_gl_order),
                    "distinct_4_instances_ok": bool(ok),
                }
                gfx = None
                if ok and selected is None:
                    selected = candidate
                    info_diag["y_orientation"] = "bottom_up" if exact_gl_order else "flipped"
            except Exception as exc:
                info_diag["candidates_tested"][candidate] = {
                    "compiled": False,
                    "error": repr(exc),
                }
                gfx = None

        if selected is None:
            raise RuntimeError(f"No working instance index builtin: {info_diag['candidates_tested']}")
        info_diag["status"] = "passed"
        info_diag["instance_index_builtin"] = selected
    except Exception as exc:
        info_diag["error"] = repr(exc)
        info_diag["traceback"] = traceback.format_exc()
    finally:
        ssbo = cs = gfx = fb = tex = batch = vbo = init_buf = None
    return info_diag


def _probe_2_multiply_blend(gpu) -> dict:
    info_diag = {"status": "failed", "formats": {}}
    batch = vbo = shader = tex = fb = None
    try:
        ginfo = gpu.types.GPUShaderCreateInfo()
        ginfo.vertex_in(0, "VEC2", "pos")
        ginfo.push_constant("VEC4", "u_color")
        ginfo.fragment_out(0, "VEC4", "fragColor")
        ginfo.vertex_source(r"""
            void main() {
                gl_Position = vec4(pos, 0.0, 1.0);
            }
        """)
        ginfo.fragment_source(r"""
            void main() {
                fragColor = u_color;
            }
        """)
        shader = gpu.shader.create_from_info(ginfo)
        batch, vbo = _create_unit_quad_batch(origin_zero_to_one=False)

        any_passed = False
        for fmt in ("R32F", "RGBA16F"):
            fmt_report = {"supported": False}
            try:
                w, h = 16, 16
                tex = gpu.types.GPUTexture((w, h), format=fmt)
                fb = gpu.types.GPUFrameBuffer(color_slots=[tex])
                channels = 1 if fmt == "R32F" else 4
                with fb.bind():
                    fb.clear(color=(1.0, 1.0, 1.0, 1.0))
                    gpu.state.depth_test_set("NONE")
                    gpu.state.blend_set("MULTIPLY")
                    shader.bind()
                    shader.uniform_float("u_color", (0.5, 0.5, 0.5, 1.0))
                    batch.draw(shader)
                    shader.uniform_float("u_color", (0.4, 0.4, 0.4, 1.0))
                    batch.draw(shader)
                    gpu.state.blend_set("NONE")
                    raw_fb = fb.read_color(0, 0, w, h, channels, 0, "FLOAT")

                arr_fb = np.asarray(raw_fb, dtype=np.float32)
                sample_fb = arr_fb.reshape(h, w, channels)[h // 2, w // 2].tolist()
                raw_tex = tex.read()
                arr_tex = np.asarray(raw_tex, dtype=np.float32)
                sample_tex = arr_tex.reshape(h, w, channels)[h // 2, w // 2].tolist()
                ok = abs(float(sample_fb[0]) - 0.2) < 2e-3 and abs(float(sample_tex[0]) - 0.2) < 2e-3
                if channels == 4:
                    ok = ok and all(abs(float(sample_fb[c]) - 0.2) < 2e-3 for c in range(3))
                fmt_report.update({
                    "supported": bool(ok),
                    "center_read_color": sample_fb,
                    "center_tex_read": sample_tex,
                    "expected_rgb": 0.2,
                })
                if ok:
                    any_passed = True
            except Exception as exc:
                fmt_report["error"] = repr(exc)
            finally:
                gpu.state.blend_set("NONE")
                fb = tex = None
            info_diag["formats"][fmt] = fmt_report

        if not any_passed:
            raise RuntimeError(f"MULTIPLY blend failed on all tested formats: {info_diag['formats']}")
        info_diag["status"] = "passed"
    except Exception as exc:
        info_diag["error"] = repr(exc)
        info_diag["traceback"] = traceback.format_exc()
    finally:
        gpu.state.blend_set("NONE")
        batch = vbo = shader = tex = fb = None
    return info_diag


def _probe_3_reversed_z_mrt_gbuffer(gpu) -> dict:
    info_diag = {"status": "failed"}
    depth_tex = c0 = c1 = c2 = fb = mrt_shader = clear_shader = batch = vbo = None
    pack_cs = pack_ssbo = None
    try:
        w, h = 32, 32
        depth_tex = gpu.types.GPUTexture((w, h), format="DEPTH_COMPONENT32F")
        c0 = gpu.types.GPUTexture((w, h), format="R32F")
        c1 = gpu.types.GPUTexture((w, h), format="R32UI")
        c2 = gpu.types.GPUTexture((w, h), format="RGBA32UI")
        fb = gpu.types.GPUFrameBuffer(depth_slot=depth_tex, color_slots=[c0, c1, c2])

        ginfo = gpu.types.GPUShaderCreateInfo()
        ginfo.vertex_in(0, "VEC2", "pos")
        ginfo.push_constant("VEC4", "u_rect")
        ginfo.push_constant("FLOAT", "u_ndc_z")
        ginfo.push_constant("FLOAT", "u_val_f")
        ginfo.push_constant("INT", "u_val_u")
        ginfo.push_constant("IVEC4", "u_val_u4")
        ginfo.fragment_out(0, "FLOAT", "out_lin_depth")
        ginfo.fragment_out(1, "UINT", "out_face_id")
        ginfo.fragment_out(2, "UVEC4", "out_packed")
        ginfo.vertex_source(r"""
            void main() {
                vec2 ndc = mix(u_rect.xy, u_rect.zw, pos);
                gl_Position = vec4(ndc, u_ndc_z, 1.0);
            }
        """)
        ginfo.fragment_source(r"""
            void main() {
                out_lin_depth = u_val_f;
                out_face_id = uint(u_val_u);
                out_packed = uvec4(u_val_u4);
            }
        """)
        mrt_shader = gpu.shader.create_from_info(ginfo)
        batch, vbo = _create_unit_quad_batch(origin_zero_to_one=True)

        clear_method = "unknown"
        fb_clear_error = None
        try:
            with fb.bind():
                fb.clear(color=(0.0, 0.0, 0.0, 0.0), depth=0.0)
            c0_init = np.asarray(c0.read(), dtype=np.float32)
            c1_init, c1_meta = _read_tex_uint32(c1, w, h, 1)
            c2_init, c2_meta = _read_tex_uint32(c2, w, h, 4)
            info_diag["c1_buffer_protocol"] = c1_meta
            info_diag["c2_buffer_protocol"] = c2_meta
            if np.all(c0_init == 0.0) and np.all(c1_init == 0) and np.all(c2_init == 0):
                clear_method = "GPUFrameBuffer.clear"
            else:
                clear_method = "GPUFrameBuffer.clear_incomplete"
                info_diag["fb_clear_c2_sample"] = c2_init[0, 0].tolist()
        except Exception as exc:
            fb_clear_error = repr(exc)
            clear_method = "fullscreen_shader_clear"

        def _ensure_clear_shader():
            nonlocal clear_shader
            if clear_shader is None:
                clr = gpu.types.GPUShaderCreateInfo()
                clr.vertex_in(0, "VEC2", "pos")
                clr.depth_write("ANY")
                clr.fragment_out(0, "FLOAT", "out_f")
                clr.fragment_out(1, "UINT", "out_u")
                clr.fragment_out(2, "UVEC4", "out_u4")
                clr.vertex_source("void main() { gl_Position = vec4(mix(vec2(-1.0), vec2(1.0), pos), 0.0, 1.0); }")
                clr.fragment_source(r"""
                    void main() {
                        gl_FragDepth = 0.0;
                        out_f = 0.0;
                        out_u = 0u;
                        out_u4 = uvec4(0u);
                    }
                """)
                clear_shader = gpu.shader.create_from_info(clr)

        with fb.bind():
            if clear_method != "GPUFrameBuffer.clear":
                _ensure_clear_shader()
                gpu.state.depth_mask_set(True)
                gpu.state.depth_test_set("ALWAYS")
                gpu.state.blend_set("NONE")
                clear_shader.bind()
                batch.draw(clear_shader)
                if clear_method == "GPUFrameBuffer.clear_incomplete":
                    clear_method = "fb_clear_incomplete_fallback_shader"

            gpu.state.depth_mask_set(True)
            gpu.state.depth_test_set("GREATER")
            gpu.state.blend_set("NONE")
            mrt_shader.bind()

            def _draw_quad(rect, z_val, f_val, u_val, u4_val):
                mrt_shader.uniform_float("u_rect", rect)
                mrt_shader.uniform_float("u_ndc_z", float(z_val))
                mrt_shader.uniform_float("u_val_f", float(f_val))
                mrt_shader.uniform_int("u_val_u", int(u_val))
                mrt_shader.uniform_int("u_val_u4", u4_val)
                batch.draw(mrt_shader)

            _draw_quad((-0.8, -0.8, 0.4, 0.8), 0.25, 0.25, 101, (1, 2, 3, 4))
            _draw_quad((-0.2, -0.8, 0.8, 0.8), 0.75, 0.75, 202, (5, 6, 7, 8))
            _draw_quad((-0.8, -0.8, -0.3, 0.8), 0.10, 0.10, 303, (9, 9, 9, 9))

            gpu.state.depth_test_set("GREATER_EQUAL")
            _draw_quad((0.5, -0.8, 0.8, 0.8), 0.75, 0.76, 203, (11, 12, 13, 14))

            try:
                raw_fb_c2 = fb.read_color(0, 0, w, h, 4, 2, "UINT")
                arr_fb_c2 = np.asarray(raw_fb_c2)
                if arr_fb_c2.dtype != np.uint32:
                    arr_fb_c2 = arr_fb_c2.view(np.uint32)
                arr_fb_c2 = arr_fb_c2.reshape(h, w, 4).copy()
                info_diag["fb_read_color_slot2_quad_a"] = arr_fb_c2[h // 2, 8].tolist()
            except Exception as exc:
                info_diag["fb_read_color_slot2_error"] = repr(exc)

        gpu.state.depth_test_set("NONE")
        gpu.state.depth_mask_set(False)

        arr_c0 = np.asarray(c0.read(), dtype=np.float32).reshape(h, w)
        arr_c1, _ = _read_tex_uint32(c1, w, h, 1)
        arr_c2, _ = _read_tex_uint32(c2, w, h, 4)

        y = h // 2
        bg_u, a_u, b_u, eq_u = int(arr_c1[y, 0]), int(arr_c1[y, 8]), int(arr_c1[y, 17]), int(arr_c1[y, 27])
        bg_f, a_f, b_f, eq_f = float(arr_c0[y, 0]), float(arr_c0[y, 8]), float(arr_c0[y, 17]), float(arr_c0[y, 27])
        cpu_a_u4 = arr_c2[y, 8].tolist()
        cpu_b_u4 = arr_c2[y, 17].tolist()
        info_diag["cpu_tex_read_c2_quad_a"] = cpu_a_u4
        info_diag["cpu_tex_read_c2_quad_b"] = cpu_b_u4

        # GPU-side verification of RGBA32UI via compute texelFetch -> SSBO
        pack_ssbo = gpu.types.GPUStorageBuf(np.zeros(8, dtype=np.uint32))
        pinfo = gpu.types.GPUShaderCreateInfo()
        pinfo.local_group_size(1, 1, 1)
        pinfo.sampler(0, "UINT_2D", "gbuf_packed")
        pinfo.storage_buf(0, "uint", "out_words[]", qualifiers={"WRITE"})
        pinfo.push_constant("INT", "sample_y")
        pinfo.compute_source(r"""
            void main() {
                uvec4 qa = texelFetch(gbuf_packed, ivec2(8, sample_y), 0);
                uvec4 qb = texelFetch(gbuf_packed, ivec2(17, sample_y), 0);
                out_words[0] = qa.x; out_words[1] = qa.y; out_words[2] = qa.z; out_words[3] = qa.w;
                out_words[4] = qb.x; out_words[5] = qb.y; out_words[6] = qb.z; out_words[7] = qb.w;
            }
        """)
        pack_cs = gpu.shader.create_from_info(pinfo)
        pack_cs.bind()
        pack_cs.uniform_sampler("gbuf_packed", c2)
        pack_cs.storage_block("out_words", pack_ssbo)
        pack_cs.uniform_int("sample_y", y)
        gpu.compute.dispatch(pack_cs, 1, 1, 1)
        words = np.frombuffer(memoryview(pack_ssbo.read()), dtype=np.uint32)[:8].tolist()
        gpu_a_u4 = words[:4]
        gpu_b_u4 = words[4:8]
        info_diag["gpu_sample_quad_a"] = gpu_a_u4
        info_diag["gpu_sample_quad_b"] = gpu_b_u4

        if cpu_a_u4 != gpu_a_u4 or cpu_b_u4 != gpu_b_u4:
            info_diag["rgba32ui_cpu_read_quirk"] = True
        else:
            info_diag["rgba32ui_cpu_read_quirk"] = False

        a_u4 = gpu_a_u4
        b_u4 = gpu_b_u4

        clip_z_diag = {}
        try:
            with fb.bind():
                if clear_method == "GPUFrameBuffer.clear":
                    fb.clear(color=(0.0, 0.0, 0.0, 0.0), depth=0.0)
                else:
                    _ensure_clear_shader()
                    gpu.state.depth_mask_set(True)
                    gpu.state.depth_test_set("ALWAYS")
                    clear_shader.bind()
                    batch.draw(clear_shader)
                gpu.state.depth_mask_set(True)
                gpu.state.depth_test_set("GREATER")
                mrt_shader.bind()
                _draw_quad((-0.9, -0.9, -0.1, 0.9), -0.25, 0.1, 77, (7, 7, 7, 7))
                _draw_quad((0.1, -0.9, 0.9, 0.9), 0.05, 0.2, 88, (8, 8, 8, 8))
            gpu.state.depth_test_set("NONE")
            gpu.state.depth_mask_set(False)
            arr_clip, _ = _read_tex_uint32(c1, w, h, 1)
            neg_z_kept = int(arr_clip[h // 2, w // 4]) == 77
            pos_z_kept = int(arr_clip[h // 2, (3 * w) // 4]) == 88
            clip_z_diag = {
                "neg_0_25_kept_against_zero_depth": neg_z_kept,
                "pos_0_05_kept_against_zero_depth": pos_z_kept,
                "inferred_ndc_z_range": "[0, 1]" if (not neg_z_kept and pos_z_kept) else "[-1, 1]",
            }
        except Exception as exc:
            clip_z_diag = {"error": repr(exc)}

        assert bg_u == 0 and abs(bg_f) < 1e-6, f"Background not cleared: {bg_u}, {bg_f}"
        assert a_u == 101 and abs(a_f - 0.25) < 1e-4 and a_u4 == [1, 2, 3, 4], f"Quad A mismatch: {a_u}, {a_f}, {a_u4}"
        assert b_u == 202 and abs(b_f - 0.75) < 1e-4 and b_u4 == [5, 6, 7, 8], f"Quad B mismatch: {b_u}, {b_f}, {b_u4}"
        assert eq_u == 203 and abs(eq_f - 0.76) < 1e-4, f"GREATER_EQUAL mismatch: {eq_u}, {eq_f}"

        info_diag.update({
            "status": "passed",
            "integer_mrt_clear_method": clear_method,
            "fb_clear_error": fb_clear_error,
            "samples": {
                "bg": [bg_f, bg_u],
                "quad_a": [a_f, a_u, a_u4],
                "quad_b": [b_f, b_u, b_u4],
                "quad_eq": [eq_f, eq_u],
            },
            "clip_z_range": clip_z_diag,
        })
    except Exception as exc:
        info_diag["error"] = repr(exc)
        info_diag["traceback"] = traceback.format_exc()
    finally:
        gpu.state.depth_test_set("NONE")
        gpu.state.depth_mask_set(False)
        depth_tex = c0 = c1 = c2 = fb = mrt_shader = clear_shader = batch = vbo = None
        pack_cs = pack_ssbo = None
    return info_diag


def _probe_4_compute_image2d_and_shared_mem(gpu) -> dict:
    info_diag = {"status": "failed", "shared_candidates": {}}
    tex = tex_out = cs = ssbo = ssbo_shader = load_shader = None
    try:
        tex = gpu.types.GPUTexture((64, 1), format="RGBA16F")
        tex_out = gpu.types.GPUTexture((64, 1), format="RGBA16F")

        # 1. Test compute imageStore + imageLoad + SSBO atomicAdd + barrier()
        ssbo = gpu.types.GPUStorageBuf(np.zeros(4, dtype=np.uint32))
        sinfo = gpu.types.GPUShaderCreateInfo()
        sinfo.local_group_size(64, 1, 1)
        sinfo.storage_buf(0, "uint", "counters[]", qualifiers={"READ", "WRITE"})
        sinfo.image(0, "RGBA16F", "FLOAT_2D", "out_img", qualifiers={"WRITE"})
        sinfo.compute_source(r"""
            void main() {
                uint tid = gl_LocalInvocationIndex;
                atomicAdd(counters[0], tid);
                imageStore(out_img, ivec2(int(tid), 0), vec4(float(tid), 2.0, 3.0, 1.0));
                barrier();
                if (tid == 0u) {
                    atomicExchange(counters[1], 77u);
                }
            }
        """)
        ssbo_shader = gpu.shader.create_from_info(sinfo)
        ssbo_shader.bind()
        ssbo_shader.storage_block("counters", ssbo)
        ssbo_shader.image("out_img", tex)
        gpu.compute.dispatch(ssbo_shader, 1, 1, 1)

        linfo = gpu.types.GPUShaderCreateInfo()
        linfo.local_group_size(64, 1, 1)
        linfo.image(0, "RGBA16F", "FLOAT_2D", "src_img", qualifiers={"READ"})
        linfo.image(1, "RGBA16F", "FLOAT_2D", "dst_img", qualifiers={"WRITE"})
        linfo.compute_source(r"""
            void main() {
                ivec2 p = ivec2(int(gl_LocalInvocationIndex), 0);
                vec4 v = imageLoad(src_img, p);
                imageStore(dst_img, p, vec4(v.x * 2.0, v.y + 1.0, v.z, v.w));
            }
        """)
        load_shader = gpu.shader.create_from_info(linfo)
        load_shader.bind()
        load_shader.image("src_img", tex)
        load_shader.image("dst_img", tex_out)
        gpu.compute.dispatch(load_shader, 1, 1, 1)

        raw_counters = np.frombuffer(memoryview(ssbo.read()), dtype=np.uint32)[:2]
        out_arr = np.asarray(tex_out.read(), dtype=np.float32).reshape(1, 64, 4)
        load_ok = bool(np.allclose(out_arr[0, 10], [20.0, 3.0, 3.0, 1.0], atol=1e-3))
        atomics_ok = int(raw_counters[0]) == 2016 and int(raw_counters[1]) == 77
        info_diag["image2d_and_atomic_add"] = {
            "sum": int(raw_counters[0]),
            "barrier_tag": int(raw_counters[1]),
            "expected": 2016,
            "image_load_sample_10": out_arr[0, 10].tolist(),
            "image_load_ok": load_ok,
            "ok": atomics_ok and load_ok,
        }

        # 2. Test where Blender 5.3 GPUShaderCreateInfo accepts `shared` workgroup arrays.
        reduction_body = r"""
            void main() {
                uint tid = gl_LocalInvocationIndex;
                s_vals[tid] = tid;
                barrier();
                for (uint stride = 32u; stride > 0u; stride >>= 1u) {
                    if (tid < stride) {
                        s_vals[tid] += s_vals[tid + stride];
                    }
                    barrier();
                }
                imageStore(out_img, ivec2(int(tid), 0), vec4(float(tid), float(s_vals[0]), 0.0, 1.0));
            }
        """
        candidates = (
            ("typedef_source_shared", "shared uint s_vals[64];", reduction_body),
            ("typedef_source_no_size_or_define", "#define SHARED_ARR_DECL shared uint s_vals[64];", "SHARED_ARR_DECL\n" + reduction_body),
            ("col0_compute_source", "", "shared uint s_vals[64];\n" + reduction_body),
            (
                "inside_main_shared",
                "",
                r"""
                void main() {
                    shared uint s_vals[64];
                    uint tid = gl_LocalInvocationIndex;
                    s_vals[tid] = tid;
                    barrier();
                    for (uint stride = 32u; stride > 0u; stride >>= 1u) {
                        if (tid < stride) {
                            s_vals[tid] += s_vals[tid + stride];
                        }
                        barrier();
                    }
                    imageStore(out_img, ivec2(int(tid), 0), vec4(float(tid), float(s_vals[0]), 0.0, 1.0));
                }
                """,
            ),
        )

        working_method = None
        expected_sum = 63 * 64 // 2
        for label, td, csrc in candidates:
            cs = None
            try:
                cinfo = gpu.types.GPUShaderCreateInfo()
                cinfo.local_group_size(64, 1, 1)
                if td:
                    cinfo.typedef_source(td)
                cinfo.image(0, "RGBA16F", "FLOAT_2D", "out_img", qualifiers={"WRITE"})
                cinfo.compute_source(csrc)
                cs = gpu.shader.create_from_info(cinfo)
                cs.bind()
                cs.image("out_img", tex)
                gpu.compute.dispatch(cs, 1, 1, 1)

                arr = np.asarray(tex.read(), dtype=np.float32).reshape(1, 64, 4)
                val = float(arr[0, 0, 1])
                ok = bool(np.allclose(arr[0, :, 1], float(expected_sum), atol=1e-2))
                info_diag["shared_candidates"][label] = {"compiled": True, "shared_sum": val, "ok": ok}
                if ok and working_method is None:
                    working_method = label
                    info_diag["shared_sum"] = val
            except Exception as exc:
                info_diag["shared_candidates"][label] = {"compiled": False, "error": repr(exc)}
            finally:
                cs = None

        if not info_diag["image2d_and_atomic_add"]["ok"]:
            raise AssertionError(f"image2D load/store + atomicAdd failed: {info_diag['image2d_and_atomic_add']}")

        info_diag["shared_memory_supported"] = working_method is not None
        info_diag["shared_declaration_method"] = working_method
        if working_method is None:
            info_diag["fallback_strategy"] = "ssbo_atomics_and_multipass_scan"
        info_diag["expected_sum"] = expected_sum
        info_diag["status"] = "passed"
    except Exception as exc:
        info_diag["error"] = repr(exc)
        info_diag["traceback"] = traceback.format_exc()
    finally:
        tex = tex_out = cs = ssbo = ssbo_shader = load_shader = None
    return info_diag


def _probe_5_hiz_pyramid_compute(gpu) -> dict:
    info_diag = {"status": "failed"}
    mips = []
    cs = init_buf = None
    try:
        tex_methods = sorted(
            name for name in dir(gpu.types.GPUTexture)
            if not name.startswith("_")
        )
        info_diag["gpu_texture_methods"] = tex_methods

        base = np.full((32, 32, 2), 0.5, dtype=np.float32)
        base[5, 7] = [0.05, 0.05]
        base[29, 30] = [0.95, 0.95]
        init_buf = gpu.types.Buffer("FLOAT", base.size, np.ascontiguousarray(base).reshape(-1))
        mips.append(gpu.types.GPUTexture((32, 32), format="RG32F", data=init_buf))
        for size in (16, 8, 4, 2, 1):
            mips.append(gpu.types.GPUTexture((size, size), format="RG32F"))

        cinfo = gpu.types.GPUShaderCreateInfo()
        cinfo.local_group_size(8, 8, 1)
        cinfo.sampler(0, "FLOAT_2D", "src_mip")
        cinfo.image(0, "RG32F", "FLOAT_2D", "dst_mip", qualifiers={"WRITE"})
        cinfo.push_constant("IVEC2", "dst_size")
        cinfo.push_constant("IVEC2", "src_size")
        cinfo.compute_source(r"""
            void main() {
                ivec2 p = ivec2(gl_GlobalInvocationID.xy);
                if (p.x >= dst_size.x || p.y >= dst_size.y) return;
                ivec2 s0 = p * 2;
                vec2 v00 = texelFetch(src_mip, clamp(s0 + ivec2(0, 0), ivec2(0), src_size - 1), 0).xy;
                vec2 v10 = texelFetch(src_mip, clamp(s0 + ivec2(1, 0), ivec2(0), src_size - 1), 0).xy;
                vec2 v01 = texelFetch(src_mip, clamp(s0 + ivec2(0, 1), ivec2(0), src_size - 1), 0).xy;
                vec2 v11 = texelFetch(src_mip, clamp(s0 + ivec2(1, 1), ivec2(0), src_size - 1), 0).xy;
                float dmin = min(min(v00.x, v10.x), min(v01.x, v11.x));
                float dmax = max(max(v00.y, v10.y), max(v01.y, v11.y));
                imageStore(dst_mip, p, vec4(dmin, dmax, 0.0, 0.0));
            }
        """)
        cs = gpu.shader.create_from_info(cinfo)

        src_sizes = [(32, 32), (16, 16), (8, 8), (4, 4), (2, 2)]
        dst_sizes = [(16, 16), (8, 8), (4, 4), (2, 2), (1, 1)]
        for idx, ((sw, sh), (dw, dh)) in enumerate(zip(src_sizes, dst_sizes)):
            cs.bind()
            cs.uniform_sampler("src_mip", mips[idx])
            cs.image("dst_mip", mips[idx + 1])
            cs.uniform_int("src_size", (sw, sh))
            cs.uniform_int("dst_size", (dw, dh))
            gpu.compute.dispatch(cs, (dw + 7) // 8, (dh + 7) // 8, 1)

        top = np.asarray(mips[-1].read(), dtype=np.float32).reshape(-1)
        if abs(float(top[0]) - 0.05) > 1e-4 or abs(float(top[1]) - 0.95) > 1e-4:
            raise AssertionError(f"Hi-Z top mip mismatch: got {top.tolist()} expected [0.05, 0.95]")
        info_diag.update({
            "status": "passed",
            "top_mip_min_max": [float(top[0]), float(top[1])],
            "mip_levels": len(mips),
        })
    except Exception as exc:
        info_diag["error"] = repr(exc)
        info_diag["traceback"] = traceback.format_exc()
    finally:
        mips.clear()
        cs = init_buf = None
    return info_diag


def _probe_6_croquis_native() -> dict:
    info_diag = {"status": "failed"}
    try:
        from croquis_blender.native import loader

        info = loader.load_native(force_reload=True)
        if not loader.NATIVE_AVAILABLE:
            raise RuntimeError(f"Native library unavailable inside Blender Python: {info}")
        abi = loader.native_abi_version()
        if abi != 1:
            raise AssertionError(f"Expected croquis_abi_version()==1, got {abi}")

        verts = np.array(
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            dtype=np.float32,
        )
        tris = np.array([[0, 1, 2], [0, 1, 3], [1, 2, 3], [2, 0, 3]], dtype=np.uint32)
        topo_cpp = loader.extract_mesh_topology(verts, tris, use_native=True)
        topo_py = loader.extract_mesh_topology(verts, tris, use_native=False)
        if len(topo_cpp["edges"]) != 6 or not np.array_equal(topo_cpp["edges"]["flags"], topo_py["edges"]["flags"]):
            raise AssertionError("Native vs Python topology mismatch inside Blender")

        info_diag.update({
            "status": "passed",
            "abi_version": abi,
            "library_path": str(loader.native_library_path()),
            "edge_count": int(len(topo_cpp["edges"])),
            "python_version": sys.version.split()[0],
        })
    except Exception as exc:
        info_diag["error"] = repr(exc)
        info_diag["traceback"] = traceback.format_exc()
    return info_diag


try:
    import gpu
    gpu.init()
    backend = str(gpu.platform.backend_type_get()).lower()
    report["blender"] = bpy.app.version_string
    report["backend_effective"] = backend
    report["gpu"] = f"{gpu.platform.vendor_get()} / {gpu.platform.renderer_get()}"
    report["gpu_shader_create_info_methods"] = sorted(
        name for name in dir(gpu.types.GPUShaderCreateInfo) if not name.startswith("_")
    )
    requested = report["backend_requested"]
    if requested and requested.lower() != backend:
        raise RuntimeError(f"Requested GPU backend {requested}, got {backend}")

    report["probes"]["compute_to_instanced_vertex"] = _probe_1_compute_to_instanced_vertex(gpu)
    report["probes"]["multiply_blend_coverage"] = _probe_2_multiply_blend(gpu)
    report["probes"]["reversed_z_mrt_gbuffer"] = _probe_3_reversed_z_mrt_gbuffer(gpu)
    report["probes"]["compute_image2d_and_shared_mem"] = _probe_4_compute_image2d_and_shared_mem(gpu)
    report["probes"]["hiz_pyramid_compute"] = _probe_5_hiz_pyramid_compute(gpu)
    report["probes"]["croquis_native"] = _probe_6_croquis_native()

    all_passed = all(p.get("status") == "passed" for p in report["probes"].values())
    if all_passed:
        report["status"] = "passed"
except Exception as exc:
    report["error"] = repr(exc)
    report["traceback"] = traceback.format_exc()
finally:
    _KEEPALIVE_FREE.clear()
    gc.collect()
    (out / "nextgen-api-probe.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("CROQUIS_NEXTGEN_API_PROBE_RESULT=" + json.dumps(report, sort_keys=True))

sys.exit(0 if report["status"] == "passed" else 1)
