#!/usr/bin/env python3
"""
Mobile Game PNG Optimizer - Web App
모든 이미지 분석 & 리사이즈 로직이 하나의 파일에 포함됩니다.
"""
import os
import io
import uuid
import time
import base64
from typing import Optional, Tuple

from flask import Flask, render_template, request, jsonify, send_file
from PIL import Image, ImageFilter
import numpy as np

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 50 * 1024 * 1024  # 50 MB

# ── 임시 저장소 ───────────────────────────────────────────────────
_store: dict = {}

def _cleanup():
    cutoff = time.time() - 3600
    for k in [k for k, v in _store.items() if v["time"] < cutoff]:
        del _store[k]


# ══════════════════════════════════════════════════════════════════
# 이미지 분석
# ══════════════════════════════════════════════════════════════════

def analyze_image(img: Image.Image) -> dict:
    w, h = img.size
    has_alpha = img.mode in ("RGBA", "LA") or (
        img.mode == "P" and "transparency" in img.info
    )

    gray = np.array(img.convert("L")).astype(np.float32)
    gx = np.abs(np.diff(gray, axis=1))
    gy = np.abs(np.diff(gray, axis=0))
    edge_density = float(np.mean(gx) + np.mean(gy))

    lap = np.array(
        img.convert("L").filter(
            ImageFilter.Kernel(size=(3, 3), kernel=[0,-1,0,-1,4,-1,0,-1,0], scale=1)
        )
    )
    detail_variance = float(np.var(lap))

    arr = np.array(img.convert("RGB"))
    flat = arr.reshape(-1, 3)
    unique_ratio = len(np.unique(flat, axis=0)) / max(len(flat), 1)

    alpha_ratio = 0.0
    if has_alpha and img.mode in ("RGBA", "LA"):
        alpha_arr = np.array(img.split()[-1])
        alpha_ratio = float(np.mean(alpha_arr < 128))

    return {
        "width": w, "height": h, "mode": img.mode,
        "has_alpha": has_alpha,
        "edge_density": edge_density,
        "detail_variance": detail_variance,
        "unique_color_ratio": unique_ratio,
        "transparent_pixel_ratio": alpha_ratio,
        "is_pixel_art": _detect_pixel_art(img),
        "aspect_ratio": w / h,
    }


def _detect_pixel_art(img: Image.Image) -> bool:
    w, h = img.size
    if w > 512 or h > 512:
        return False
    arr = np.array(img.convert("RGB"))
    row_changes = np.sum(np.any(np.diff(arr, axis=1) != 0, axis=2))
    col_changes = np.sum(np.any(np.diff(arr, axis=0) != 0, axis=2))
    change_ratio = (row_changes + col_changes) / (w * h * 2)
    return bool(change_ratio < 0.15)


# ══════════════════════════════════════════════════════════════════
# 크기 / 필터 결정
# ══════════════════════════════════════════════════════════════════

def recommend_size(analysis: dict, target_hint: Optional[Tuple[int,int]], force_pow2: bool) -> Tuple[int,int]:
    src_w, src_h = analysis["width"], analysis["height"]
    if target_hint:
        max_w, max_h = target_hint
    else:
        d = analysis["detail_variance"]
        if d > 500:
            max_w, max_h = src_w, src_h
        elif d > 100:
            max_w, max_h = min(src_w, 1024), min(src_h, 1024)
        else:
            max_w, max_h = min(src_w, 512), min(src_h, 512)
    scale = min(max_w / src_w, max_h / src_h, 1.0)
    return max(1, int(src_w * scale)), max(1, int(src_h * scale))


def choose_filter(analysis: dict, src_size: Tuple[int,int], dst_size: Tuple[int,int]) -> Image.Resampling:
    scale = (dst_size[0] / src_size[0] + dst_size[1] / src_size[1]) / 2
    if analysis["is_pixel_art"]:
        return Image.Resampling.NEAREST
    if scale < 1.0:
        return Image.Resampling.LANCZOS
    return Image.Resampling.BICUBIC if analysis["detail_variance"] > 200 else Image.Resampling.BILINEAR


def smart_resize(img: Image.Image, target_size: Tuple[int,int], analysis: dict) -> Image.Image:
    src_w, src_h = img.size
    dst_w, dst_h = target_size
    scale = min(dst_w / src_w, dst_h / src_h)

    if scale < 0.5 and not analysis["is_pixel_art"]:
        step = img
        while True:
            cw, ch = step.size
            nw = max(dst_w, int(cw * 0.5))
            nh = max(dst_h, int(ch * 0.5))
            f = choose_filter(analysis, (cw, ch), (nw, nh))
            step = step.resize((nw, nh), resample=f)
            if (nw, nh) == (dst_w, dst_h):
                break
            if nw <= dst_w or nh <= dst_h:
                step = step.resize((dst_w, dst_h), resample=Image.Resampling.LANCZOS)
                break
        return step

    return img.resize(target_size, resample=choose_filter(analysis, (src_w, src_h), target_size))


# ══════════════════════════════════════════════════════════════════
# 세 가지 크기 계산
# ══════════════════════════════════════════════════════════════════

LABELS = ["large", "optimal", "small"]   # frontend translates
DESCS  = ["large", "optimal", "small"]


def three_sizes(analysis: dict, optimal: Tuple[int,int]) -> list:
    src_w, src_h = analysis["width"], analysis["height"]
    sx = optimal[0] / src_w
    raw = [
        min(sx * 1.35, 1.0),
        sx,
        max(sx * 0.65, 8 / max(src_w, src_h)),
    ]
    result, seen = [], set()
    for s in raw:
        wh = (max(1, round(src_w * s)), max(1, round(src_h * s)))
        if wh not in seen:
            seen.add(wh); result.append(wh)
    fallbacks = [(1.0, 0), (0.75, 0), (0.5, 0)]
    for s, _ in fallbacks:
        if len(result) >= 3:
            break
        wh = (max(1, round(src_w * s)), max(1, round(src_h * s)))
        if wh not in seen:
            seen.add(wh); result.append(wh)
    return result[:3]


# ══════════════════════════════════════════════════════════════════
# 저장 / Base64 변환
# ══════════════════════════════════════════════════════════════════

def to_bytes(img: Image.Image, analysis: dict) -> bytes:
    buf = io.BytesIO()
    ha = bool(analysis["has_alpha"])
    if analysis["is_pixel_art"] or analysis.get("unique_color_ratio", 1) < 0.005:
        try:
            src = img.convert("RGBA" if ha else "RGB")
            src.quantize(colors=256, dither=0).save(buf, format="PNG", optimize=True, compress_level=9)
            return buf.getvalue()
        except Exception:
            buf = io.BytesIO()
    img.convert("RGBA" if ha else "RGB").save(buf, format="PNG", optimize=True, compress_level=6)
    return buf.getvalue()


def to_base64(img: Image.Image, has_alpha: bool) -> str:
    buf = io.BytesIO()
    img.convert("RGBA" if has_alpha else "RGB").save(buf, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def scaled_preview(img: Image.Image, size: Tuple[int,int], max_px: int = 440) -> Image.Image:
    s = max_px / max(size)
    if s >= 1.0:
        return img
    return img.resize(
        (max(1, int(size[0]*s)), max(1, int(size[1]*s))),
        Image.Resampling.LANCZOS,
    )


# ══════════════════════════════════════════════════════════════════
# Flask 라우트
# ══════════════════════════════════════════════════════════════════

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/analyze", methods=["POST"])
def analyze():
    _cleanup()
    f = request.files.get("image")
    if not f:
        return jsonify({"error": "이미지 파일이 없습니다."}), 400
    if not f.filename.lower().endswith(".png"):
        return jsonify({"error": "PNG 파일만 지원합니다."}), 400

    raw = f.read()
    img = Image.open(io.BytesIO(raw))

    try:
        analysis = analyze_image(img)
    except Exception as e:
        return jsonify({"error": f"분석 실패: {e}"}), 500

    optimal = recommend_size(analysis, None, False)
    sizes   = three_sizes(analysis, optimal)

    sid = str(uuid.uuid4())
    _store[sid] = {"data": raw, "filename": f.filename, "time": time.time()}

    previews = []
    for i, size in enumerate(sizes):
        resized   = smart_resize(img, size, analysis)
        out_bytes = to_bytes(resized, analysis)
        prev_img  = scaled_preview(resized, size)
        flt       = choose_filter(analysis, (analysis["width"], analysis["height"]), size)

        previews.append({
            "label":          LABELS[i],
            "width":          size[0],
            "height":         size[1],
            "file_size_kb":   round(len(out_bytes) / 1024, 1),
            "filter":         flt.name,
            "preview_data":   to_base64(prev_img, bool(analysis["has_alpha"])),
            "is_recommended": i == 1,
        })

    return jsonify({
        "session_id": sid,
        "analysis": {
            "width":           analysis["width"],
            "height":          analysis["height"],
            "mode":            analysis["mode"],
            "has_alpha":       bool(analysis["has_alpha"]),
            "is_pixel_art":    bool(analysis["is_pixel_art"]),
            "detail_variance": round(float(analysis["detail_variance"]), 1),
            "edge_density":    round(float(analysis["edge_density"]), 2),
        },
        "previews": previews,
    })


@app.route("/zoom", methods=["POST"])
def zoom():
    """100% 스케일 미리보기용 풀해상도 이미지 반환."""
    body   = request.json or {}
    sid    = body.get("session_id")
    width  = int(body.get("width",  0))
    height = int(body.get("height", 0))

    if sid not in _store:
        return jsonify({"error": "세션이 만료되었습니다."}), 400

    entry    = _store[sid]
    img      = Image.open(io.BytesIO(entry["data"]))
    analysis = analyze_image(img)
    resized  = smart_resize(img, (width, height), analysis)

    buf = io.BytesIO()
    resized.convert("RGBA" if bool(analysis["has_alpha"]) else "RGB").save(buf, format="PNG")
    b64 = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
    flt = choose_filter(analysis, (analysis["width"], analysis["height"]), (width, height))
    return jsonify({"image": b64, "width": width, "height": height, "filter": flt.name})


@app.route("/previews", methods=["POST"])
def custom_previews():
    """프리셋 크기 목록으로 미리보기 생성."""
    body  = request.json or {}
    sid   = body.get("session_id")
    sizes = body.get("sizes", [])   # [[w1,h1], [w2,h2], [w3,h3]]

    if sid not in _store:
        return jsonify({"error": "세션이 만료되었습니다."}), 400

    entry    = _store[sid]
    img      = Image.open(io.BytesIO(entry["data"]))
    analysis = analyze_image(img)

    result = []
    for size in sizes:
        w, h      = max(1, int(size[0])), max(1, int(size[1]))
        resized   = smart_resize(img, (w, h), analysis)
        out_bytes = to_bytes(resized, analysis)
        prev_img  = scaled_preview(resized, (w, h))
        flt       = choose_filter(analysis, (analysis["width"], analysis["height"]), (w, h))

        result.append({
            "width":        w,
            "height":       h,
            "file_size_kb": round(len(out_bytes) / 1024, 1),
            "filter":       flt.name,
            "preview_data": to_base64(prev_img, bool(analysis["has_alpha"])),
        })

    return jsonify({"previews": result})


@app.route("/download", methods=["POST"])
def download():
    body   = request.json or {}
    sid    = body.get("session_id")
    width  = int(body.get("width",  0))
    height = int(body.get("height", 0))

    if sid not in _store:
        return jsonify({"error": "세션이 만료되었습니다. 다시 업로드해주세요."}), 400

    entry    = _store[sid]
    img      = Image.open(io.BytesIO(entry["data"]))
    analysis = analyze_image(img)
    resized  = smart_resize(img, (width, height), analysis)
    out      = to_bytes(resized, analysis)

    stem     = os.path.splitext(entry["filename"])[0]
    return send_file(
        io.BytesIO(out),
        mimetype="image/png",
        as_attachment=True,
        download_name=f"{stem}_{width}x{height}.png",
    )


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8080))
    print(f"\n✅ 서버 시작 완료 — 브라우저에서 접속하세요:")
    print(f"   http://127.0.0.1:{port}\n")
    app.run(host="0.0.0.0", debug=False, port=port)
