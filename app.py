"""Temporary memory and speed test for Option B (ONNX on Render free).

This is NOT the DUAL backend. It repeats the heavy work of one screening
so we can see whether it fits in Render free (512 MB):

  POST /upload  like the backend's image upload: full-size photo -> decode
                -> re-encode original -> crop_fundus -> resize to 512 -> JPEG.
                Returns the 512 JPEG (what the backend stores as {id}_512.jpg).
  POST /screen  like the screening step reading that stored 512 JPEG (review
                point 8): decode -> ONNX model (both scores + both heatmaps in
                one run) -> calibration -> two overlays (matplotlib jet, as in
                backend/real_model/gradcam.py) -> JPEG overlays -> small PDF.

Database and Supabase calls are left out (they move small amounts of data).
Both endpoints share one lock, so only one heavy step runs at a time
(unless ?one_at_a_time=0). /upload?lean=1 runs the memory-lean version of the
upload step, which gives exactly the same 512 image.
"""

import hashlib
import io
import json
import math
import os
import resource
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, HTTPException, Response, UploadFile
from fpdf import FPDF
from matplotlib import colormaps

HERE = Path(__file__).resolve().parent
MODEL_PATH = HERE / "dual_seed42.onnx"
MODEL_SHA256 = "45b03285b61dda12eb02091dd1ae51c58012dd2e4305e4035d924976dc092d5e"
SETTINGS_PATH = HERE / "frozen_settings.json"
TARGET_SIZE = 512
OVERLAY_ALPHA = 0.40
CONDITIONS = ("cataract", "glaucoma")


def crop_fundus(image):
    """Copied unchanged from scripts/preprocess_images.py in the team repo."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (9, 9), 0)
    _, mask = cv2.threshold(blurred, 10, 255, cv2.THRESH_BINARY)
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        largest = max(contours, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(largest)
        image_area = image.shape[0] * image.shape[1]
        detected_area = w * h
        if detected_area >= image_area * 0.20:
            cx = x + w // 2
            cy = y + h // 2
            side = min(max(w, h), image.shape[0], image.shape[1])
            half = side // 2
            x1 = max(0, cx - half)
            y1 = max(0, cy - half)
            x1 = min(x1, image.shape[1] - side)
            y1 = min(y1, image.shape[0] - side)
            crop = image[y1:y1 + side, x1:x1 + side]
            if crop.size > 0:
                return crop
    height, width = image.shape[:2]
    side = min(height, width)
    x1 = (width - side) // 2
    y1 = (height - side) // 2
    return image[y1:y1 + side, x1:x1 + side]


KERNEL = np.ones((5, 5), np.uint8)


def crop_fundus_lean(image):
    """Same steps and same output as crop_fundus, but reuses one grayscale buffer
    instead of making four full-size copies, and returns a copy of the crop so the
    full-size photo can be freed right away."""
    work = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    cv2.GaussianBlur(work, (9, 9), 0, dst=work)
    cv2.threshold(work, 10, 255, cv2.THRESH_BINARY, dst=work)
    cv2.morphologyEx(work, cv2.MORPH_CLOSE, KERNEL, dst=work)
    contours, _ = cv2.findContours(work, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    del work
    if contours:
        largest = max(contours, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(largest)
        image_area = image.shape[0] * image.shape[1]
        if w * h >= image_area * 0.20:
            cx = x + w // 2
            cy = y + h // 2
            side = min(max(w, h), image.shape[0], image.shape[1])
            half = side // 2
            x1 = max(0, cx - half)
            y1 = max(0, cy - half)
            x1 = min(x1, image.shape[1] - side)
            y1 = min(y1, image.shape[0] - side)
            crop = image[y1:y1 + side, x1:x1 + side]
            if crop.size > 0:
                return crop.copy()
    height, width = image.shape[:2]
    side = min(height, width)
    x1 = (width - side) // 2
    y1 = (height - side) // 2
    return image[y1:y1 + side, x1:x1 + side].copy()


def load_settings():
    """Frozen Task 12 Platt settings for the shared seed 42 model."""
    document = json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
    if document.get("status") != "frozen" or document.get("frozen") is not True:
        raise RuntimeError("Calibration settings are not frozen")
    rows = {
        row["disease"]: row
        for row in document["runs"]
        if row["model_kind"] == "shared" and row["seed"] == 42
    }
    if set(rows) != set(CONDITIONS):
        raise RuntimeError("Missing calibration rows")
    return rows


def check_model_file():
    digest = hashlib.sha256()
    with MODEL_PATH.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    digest = digest.hexdigest()
    if digest != MODEL_SHA256:
        raise RuntimeError(f"ONNX file hash mismatch: {digest}")


def memory_mb():
    """Current and peak memory. On Linux also the container peak (what Render limits)."""
    info = {}
    status = Path("/proc/self/status")
    if status.exists():
        for line in status.read_text().splitlines():
            key, _, value = line.partition(":")
            if key in ("VmRSS", "VmHWM"):
                info["process_now_mb" if key == "VmRSS" else "process_peak_mb"] = round(
                    int(value.split()[0]) / 1024, 1
                )
        for name, label in (("memory.current", "container_now_mb"), ("memory.peak", "container_peak_mb")):
            path = Path("/sys/fs/cgroup") / name
            try:
                info[label] = round(int(path.read_text().strip()) / 2**20, 1)
            except (OSError, ValueError):
                pass
    else:
        # macOS reports ru_maxrss in bytes, Linux in kilobytes.
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        divisor = 2**20 if sys.platform == "darwin" else 1024
        info["process_peak_mb"] = round(peak / divisor, 1)
    return info


check_model_file()
SETTINGS = load_settings()
options = ort.SessionOptions()
options.intra_op_num_threads = int(os.environ.get("ORT_THREADS", "1"))
SESSION = ort.InferenceSession(str(MODEL_PATH), options, providers=["CPUExecutionProvider"])
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
ONE_AT_A_TIME = threading.Lock()
MEMORY_AFTER_LOAD = memory_mb()

app = FastAPI(title="DUAL ONNX memory test (temporary)")


def classify(probability, settings):
    if abs(probability - settings["threshold"]) <= settings["uncertain_margin"]:
        return "uncertain"
    return "refer" if probability >= settings["threshold"] else "no_concern"


def overlay(image_bgr, cam):
    lowest, highest = float(cam.min()), float(cam.max())
    if not np.isfinite(cam).all() or highest <= 0 or highest <= lowest:
        return None
    cam = (cam - lowest) / (highest - lowest)
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    heat = colormaps["jet"](cam)[..., :3].astype(np.float32)
    mixed = np.clip(((1 - OVERLAY_ALPHA) * rgb + OVERLAY_ALPHA * heat) * 255, 0, 255).astype(np.uint8)
    return cv2.cvtColor(mixed, cv2.COLOR_RGB2BGR)


def run_upload(content, lean=False):
    """Upload step: full-size photo in, stored 512 JPEG out.

    lean=False: as the backend does it today (re-encode the original, crop_fundus).
    lean=True:  keep the uploaded bytes as the original (no re-encode), use
                crop_fundus_lean and free the full-size photo before resizing.
                The 512 image is pixel-identical (checked on all 7,000 ODIR and
                2,159 external photos).
    """
    started = time.perf_counter()
    photo = cv2.imdecode(np.frombuffer(content, np.uint8), cv2.IMREAD_COLOR)
    if photo is None:
        raise HTTPException(422, "Unable to decode uploaded image")
    if lean:
        crop = crop_fundus_lean(photo)
        del photo
        processed = cv2.resize(crop, (TARGET_SIZE, TARGET_SIZE), interpolation=cv2.INTER_AREA)
        del crop
    else:
        original_jpeg = cv2.imencode(".jpg", photo)[1].tobytes()
        processed = cv2.resize(crop_fundus(photo), (TARGET_SIZE, TARGET_SIZE), interpolation=cv2.INTER_AREA)
        del photo, original_jpeg
    processed_jpeg = cv2.imencode(".jpg", processed)[1].tobytes()
    return processed_jpeg, time.perf_counter() - started


def run_screening(content):
    """Screening step: stored 512 JPEG in, results, overlays and PDF out."""
    started = time.perf_counter()
    image = cv2.imdecode(np.frombuffer(content, np.uint8), cv2.IMREAD_COLOR)
    if image is None or image.shape != (TARGET_SIZE, TARGET_SIZE, 3):
        raise HTTPException(422, "Expected the 512x512 JPEG returned by /upload")
    batch = ((cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0 - MEAN) / STD)
    batch = batch.transpose(2, 0, 1)[None].copy()
    model_started = time.perf_counter()
    cataract, glaucoma, cams = SESSION.run(None, {"image": batch})
    model_seconds = time.perf_counter() - model_started

    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("helvetica", size=10)
    results = {}
    for index, (condition, logit) in enumerate((("cataract", cataract), ("glaucoma", glaucoma))):
        settings = SETTINGS[condition]
        adjusted = settings["scale"] * float(logit[0, 0]) + settings["offset"]
        probability = 1.0 / (1.0 + math.exp(-adjusted))
        picture = overlay(image, cams[0, index])
        if picture is not None:
            encoded = cv2.imencode(".jpg", picture)[1].tobytes()
            pdf.image(io.BytesIO(encoded), w=60)
        results[condition] = {
            "probability": probability,
            "result": classify(probability, settings),
            "heatmap": "Valid" if picture is not None else "No positive activation",
        }
        pdf.cell(0, 8, f"{condition}: {probability:.4f} {results[condition]['result']}",
                 new_x="LMARGIN", new_y="NEXT")
    report_bytes = len(bytes(pdf.output()))
    return {
        "results": results,
        "seconds_total": round(time.perf_counter() - started, 3),
        "seconds_model": round(model_seconds, 3),
        "report_kb": report_bytes // 1024,
    }


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/mem")
def mem():
    return {"after_model_load": MEMORY_AFTER_LOAD, "now": memory_mb(),
            "ort_threads": options.intra_op_num_threads}


def limited(step, one_at_a_time, *args):
    if one_at_a_time:
        with ONE_AT_A_TIME:
            return step(*args)
    return step(*args)


@app.post("/upload")
def upload(file: UploadFile, one_at_a_time: int = 1, lean: int = 0):
    processed_jpeg, seconds = limited(run_upload, one_at_a_time, file.file.read(), bool(lean))
    return Response(processed_jpeg, media_type="image/jpeg",
                    headers={"X-Seconds": f"{seconds:.3f}"})


@app.post("/screen")
def screen(file: UploadFile, one_at_a_time: int = 1):
    return limited(run_screening, one_at_a_time, file.file.read())
