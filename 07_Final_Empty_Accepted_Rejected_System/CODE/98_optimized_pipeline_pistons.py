# CREST | Real-time conveyor pallet inspection in smart manufacturing
# Optimized runtime (derived from Phase 98).
# Pipeline: camera -> preprocessing -> pallet detection -> path tracking ->
# object and marking classifiers -> temporal evidence -> RFID association ->
# fresh station validation -> PLC requests and operator display.
# RFID polling and PLC output use separate workers. Only actual observations
# may contribute classification or authorize a station stop.
# Live outputs are opt-in. Independently verify station mapping, PLC watchdog,
# interlocks and emergency stop before connecting to physical actuation.
# Internal historical function names are retained to preserve compatibility.

from __future__ import annotations
from collections import deque
import csv
import json
import queue
import threading
from concurrent.futures import ThreadPoolExecutor
import sys
import importlib.util
from pathlib import Path
import time
import cv2
import numpy as np
from ultralytics import YOLO
# 01 | Project paths and runtime files
CODE_DIR = Path(__file__).resolve().parent
SYSTEM_ROOT = CODE_DIR.parent
STAGE08_FILE = CODE_DIR / 'dynamic_live_pallet_detection.py'
# Keep the exact improved detector: use the lab checkpoint when available,
# otherwise locate the same Stage 00 checkpoint in this repository checkout.
LAB_PALLET_MODEL = Path('C:/Do_Not_Delete_PLC/Conference/00_Pallet_100_YOLO26_Training/pallet_yolo26_100_v2/weights/best.pt')
REPO_PALLET_MODEL = SYSTEM_ROOT.parent / '00_Pallet_100_YOLO26_Training' / 'pallet_yolo26_100_v2' / 'weights' / 'best.pt'
PALLET_MODEL_PATH = LAB_PALLET_MODEL if LAB_PALLET_MODEL.is_absolute() and LAB_PALLET_MODEL.is_file() else REPO_PALLET_MODEL
OBJECT_MODEL_PATH = SYSTEM_ROOT / 'MODELS' / 'empty_object_yolo26n_cls_best.pt'
SYMBOL_MODEL_PATH = SYSTEM_ROOT / 'MODELS' / 'x_no_x_yolo26n_medium_focus_final_hard_best.pt'
BOUNDARY_FILE = SYSTEM_ROOT / 'CONFIG' / 'conveyor_boundary.json'
SAVE_DIR = SYSTEM_ROOT / 'RESULTS' / '98_Optimized_Pipeline_Pistons'
DEBUG_DIR = SAVE_DIR / 'Latest_Medium_Focus_ROIs'
SAVE_DIR.mkdir(parents=True, exist_ok=True)
DEBUG_DIR.mkdir(parents=True, exist_ok=True)
# 02 | Camera acquisition settings
CAMERA_INDEX_CANDIDATES = [1, 0, 2, 3, 4]
CAMERA_WIDTH = 1920
CAMERA_HEIGHT = 1080
CAMERA_FPS = 30
CAMERA_EXPOSURE = -7.0
# 03 | Detection and tracking thresholds
PALLET_CONFIDENCE = 0.1
PALLET_CONFIRM_FRAMES = 5
PALLET_CROP_PADDING = 0.03
TRACK_DISPLAY_GRACE_FRAMES = 2
TRACK_STATE_MEMORY_FRAMES = 12
STATE_BRIDGE_MAX_MISSED_FRAMES = 10
STATE_BRIDGE_MIN_SIZE_RATIO = 0.8
STATE_BRIDGE_MIN_SMALLER_OVERLAP = 0.2
STATE_BRIDGE_MIN_IOU = 0.08
STATE_BRIDGE_MAX_HORIZONTAL_CENTER_RATIO = 0.45
STATE_BRIDGE_MAX_VERTICAL_CENTER_RATIO = 0.35
STATE_BRIDGE_MIN_SCORE = 1.1
STATE_BRIDGE_UNIQUE_MARGIN = 0.25
DUPLICATE_MIN_SIZE_RATIO = 0.6
DUPLICATE_MIN_VERTICAL_OVERLAP = 0.7
DUPLICATE_MIN_SMALLER_OVERLAP = 0.18
DUPLICATE_MAX_HORIZONTAL_CENTER_RATIO = 0.82
DUPLICATE_MAX_VERTICAL_CENTER_RATIO = 0.35
STALE_TRANSFER_OVERLAP = 0.1
STALE_TRANSFER_IOU = 0.02
STALE_TRANSFER_CENTER_RATIO = 1.25
# Time-based continuity settings; older frame-based settings are retained for legacy helpers.
TRACK_DISPLAY_HOLD_SECONDS = 1.0
TRACK_STATE_MEMORY_SECONDS = 2.5
STATE_BRIDGE_MAX_MISSING_SECONDS = 2.0
HELD_BOX_VELOCITY_DECAY = 1.0
HELD_BOX_MAX_SHIFT_PER_FRAME = 15.0
HELD_BOX_HIDE_OVERLAP = 0.5
SYMBOL_CLEAN_ALLOW_BOTH_DIRECTIONS = True
SYMBOL_CLEAN_REQUIRE_HORIZONTAL = True
SYMBOL_CLEAN_MIN_SPEED = 0.6
BRIDGE_YOUNG_TRACK_MAX_OBJECT_SAMPLES = 3
RELAXED_BRIDGE_MIN_SIZE_RATIO = 0.5
RELAXED_BRIDGE_MAX_HORIZONTAL_CENTER_RATIO = 1.0
RELAXED_BRIDGE_MAX_VERTICAL_CENTER_RATIO = 0.5
# 04 | Diagnostic event logging
EVENT_LOG_ENABLED = True
EVENT_LOG_FILE = SAVE_DIR / 'decision_events.log'

def log_event(message):
    if not EVENT_LOG_ENABLED:
        return
    try:
        with open(EVENT_LOG_FILE, 'a', encoding='utf-8') as handle:
            handle.write(time.strftime('%H:%M:%S ') + message + '\n')
    except Exception:
        pass
# 05 | Image enhancement and model settings
PALLET_GAMMA = 0.6
pallet_clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
# Object-presence classifier: confirmation and removal rules.
OBJECT_IMAGE_SIZE = 320
OBJECT_MIN_CONFIDENCE = 0.5
OBJECT_HISTORY_FRAMES = 7
OBJECT_PRESENT_INITIAL_VOTES = 2
EMPTY_INITIAL_VOTES = 5
OBJECT_RECOVERY_VOTES = 2
OBJECT_RECOVERY_MIN_CONFIDENCE = 0.75
OBJECT_FAST_ADD_CONSECUTIVE_VOTES = 3
OBJECT_FAST_ADD_MIN_CONFIDENCE = 0.85
OBJECT_OBSERVATION_MIN_SECONDS = 0.18
OBJECT_REMOVAL_CONSECUTIVE_VOTES = 5
OBJECT_REMOVAL_MIN_CONFIDENCE = 0.85
# Marking classifier: input size, crop, view quality and voting thresholds.
SYMBOL_IMAGE_SIZE = 640
SYMBOL_MIN_CONFIDENCE = 0.65
FOCUS_X1 = 0.15
FOCUS_Y1 = 0.0
FOCUS_X2 = 0.85
FOCUS_Y2 = 0.67
SYMBOL_REQUIRED_OBSERVATIONS = 3
SYMBOL_REQUIRED_VOTES = 2
SYMBOL_SAMPLE_MIN_CENTER_DISTANCE_RATIO = 0.22
SYMBOL_SAMPLE_MIN_SECONDS = 0.2
SYMBOL_CLEAN_MIN_LEFTWARD_VX = 0.6
SYMBOL_CLEAN_HORIZONTAL_DOMINANCE = 1.25
SYMBOL_CLEAN_MIN_DETECT_CONFIDENCE = 0.2
SYMBOL_CLEAN_MIN_RING_OVERLAP = 0.3
SYMBOL_CLEAN_REQUIRED_STABLE_FRAMES = 5
SYMBOL_CLEAN_RECOVERY_SECONDS = 0.25
SYMBOL_CLEAN_MIN_BOX_IOU = 0.5
SYMBOL_CLEAN_MIN_SIZE_RATIO = 0.82
SYMBOL_CLEAN_MAX_HORIZONTAL_CENTER_RATIO = 0.22
SYMBOL_CLEAN_MAX_VERTICAL_CENTER_RATIO = 0.2
SYMBOL_CHANGE_REQUIRED_OPPOSITE_VOTES = 3
# Fast marking check after a newly placed object is confirmed.
FAST_SYMBOL_START_DELAY_SECONDS = 0.35
FAST_SYMBOL_WINDOW_SECONDS = 2.5
FAST_SYMBOL_SAMPLE_MIN_SECONDS = 0.16
FAST_SYMBOL_MIN_CENTER_DISTANCE_RATIO = 0.05
FAST_SYMBOL_REQUIRED_IDENTICAL_VOTES = 3
FAST_SYMBOL_MIN_DETECT_CONFIDENCE = 0.2
FAST_SYMBOL_MIN_RING_OVERLAP = 0.25
# 06 | Audit and diagnostic state
BRIDGE_DIAG_FILE = SAVE_DIR / 'bridge_diagnostics.log'
fast_no_x_deferred = {}
AUDIT_DIR = SAVE_DIR / 'Decision_Audit'
SAMPLES_DIR = SAVE_DIR / 'Decision_Samples'
AUDIT_LOG_FILE = SAVE_DIR / 'decision_audit.log'
AUDIT_MAX_SAMPLES_PER_TRACK = 8
sample_audit = {}
audit_prev_box = {}
audit_frame_info = {}
track_born = {}
track_lineage = {}
track_bridged_at = {}
# 07 | Operator display colors (OpenCV BGR)
COLOR_EMPTY = (0, 255, 0)
COLOR_ACCEPTED = (255, 255, 0)
COLOR_REJECTED = (0, 0, 255)
COLOR_CHECKING = (0, 255, 255)
COLOR_UNKNOWN = (255, 255, 255)

# 08 | Load detector helper and open the camera
def load_stage08():
    spec = importlib.util.spec_from_file_location('dynamic_pallet_stage', str(STAGE08_FILE))
    if spec is None or spec.loader is None:
        raise RuntimeError(f'Could not import tracker stage:\n{STAGE08_FILE}')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.BOUNDARY_FILE = BOUNDARY_FILE
    module.YOLO_CONFIDENCE = PALLET_CONFIDENCE
    module.YOLO_IMAGE_SIZE = 640
    module.YOLO_NMS_IOU = 0.5
    module.CONFIRM_FRAMES = PALLET_CONFIRM_FRAMES
    return module

def open_camera():
    for index in CAMERA_INDEX_CANDIDATES:
        print(f'Trying camera index {index}...')
        cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap.release()
            cap = cv2.VideoCapture(index)
        if not cap.isOpened():
            cap.release()
            continue
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
        cap.set(cv2.CAP_PROP_FPS, CAMERA_FPS)
        cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)
        cap.set(cv2.CAP_PROP_EXPOSURE, CAMERA_EXPOSURE)
        readable = False
        for _ in range(5):
            success, frame = cap.read()
            if success and frame is not None:
                readable = True
                break
        if readable:
            print(f'Using camera index {index}.')
            return (cap, index)
        cap.release()
    raise RuntimeError(f'Could not open any camera index in {CAMERA_INDEX_CANDIDATES}.')
# 09 | Precompute pixel transformations once rather than for every frame
_P98_PALLET_LUT = np.array([(v / 255.0) ** PALLET_GAMMA * 255 for v in range(256)], dtype=np.uint8)
_P98_SYMBOL_GAMMA = np.array([(v / 255.0) ** 1.15 * 255 for v in range(256)], dtype=np.uint8)
_P98_SYMBOL_LUT = np.stack([np.clip(_P98_SYMBOL_GAMMA.astype(np.float32) * gain, 0, 255).astype(np.uint8) for gain in (0.8, 1.0, 0.9)],
    axis=1).reshape(256,
    1,
    3)

# 09 | Image preprocessing: brighten dark pallets and preserve marking details
def make_pallet_frame(frame):
    bright = cv2.LUT(frame, _P98_PALLET_LUT)
    lab = cv2.cvtColor(bright, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)
    l_channel = pallet_clahe.apply(l_channel)
    lab = cv2.merge((l_channel, a_channel, b_channel))
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

def make_symbol_frame(frame):
    processed = cv2.LUT(frame, _P98_SYMBOL_LUT)
    blurred = cv2.GaussianBlur(processed, (0, 0), 0.7)
    return cv2.addWeighted(processed, 1.3, blurred, -0.3, 0)

# 10 | Extract a padded pallet crop, clipped to the image boundary
def crop_pallet(frame, box):
    height, width = frame.shape[:2]
    x1, y1, x2, y2 = box
    box_width = x2 - x1
    box_height = y2 - y1
    pad_x = int(box_width * PALLET_CROP_PADDING)
    pad_y = int(box_height * PALLET_CROP_PADDING)
    x1 = max(0, x1 - pad_x)
    y1 = max(0, y1 - pad_y)
    x2 = min(width, x2 + pad_x)
    y2 = min(height, y2 + pad_y)
    if x2 <= x1 or y2 <= y1:
        return None
    crop = frame[y1:y2, x1:x2].copy()
    if crop.size == 0:
        return None
    return crop

# 11 | Bounding-box geometry used for matching and overlap checks
def box_iou(box_a, box_b):
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    iw = max(0, ix2 - ix1)
    ih = max(0, iy2 - iy1)
    intersection = iw * ih
    area_a = max(1, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(1, (bx2 - bx1) * (by2 - by1))
    union = area_a + area_b - intersection
    if union <= 0:
        return 0.0
    return intersection / union

def smaller_box_overlap_ratio(box_a, box_b):
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    iw = max(0, ix2 - ix1)
    ih = max(0, iy2 - iy1)
    intersection = iw * ih
    area_a = max(1, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(1, (bx2 - bx1) * (by2 - by1))
    smaller_area = min(area_a, area_b)
    return intersection / smaller_area

def vertical_overlap_ratio(box_a, box_b):
    _, ay1, _, ay2 = box_a
    _, by1, _, by2 = box_b
    overlap = max(0, min(ay2, by2) - max(ay1, by1))
    height_a = max(1, ay2 - ay1)
    height_b = max(1, by2 - by1)
    return overlap / min(height_a, height_b)

def box_size_ratio(box_a, box_b):
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    area_a = max(1, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(1, (bx2 - bx1) * (by2 - by1))
    return min(area_a, area_b) / max(area_a, area_b)

def center_ratios(box_a, box_b):
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    acx = (ax1 + ax2) / 2.0
    acy = (ay1 + ay2) / 2.0
    bcx = (bx1 + bx2) / 2.0
    bcy = (by1 + by2) / 2.0
    avg_width = max(1.0, (ax2 - ax1 + (bx2 - bx1)) / 2.0)
    avg_height = max(1.0, (ay2 - ay1 + (by2 - by1)) / 2.0)
    horizontal_ratio = abs(acx - bcx) / avg_width
    vertical_ratio = abs(acy - bcy) / avg_height
    return (horizontal_ratio, vertical_ratio)

# 12 | Combine detections from the raw and enhanced views
def merge_pallet_detections(primary, secondary):
    merged = [dict(detection) for detection in primary]
    for candidate in secondary:
        matching_index = None
        matching_iou = 0.0
        for index, existing in enumerate(merged):
            overlap = box_iou(candidate['box'], existing['box'])
            if overlap > matching_iou:
                matching_iou = overlap
                matching_index = index
        if matching_index is not None and matching_iou >= 0.45:
            if candidate['confidence'] > merged[matching_index]['confidence']:
                merged[matching_index] = dict(candidate)
        else:
            merged.append(dict(candidate))
    return merged

# 13 | Duplicate detection and track suppression
def current_boxes_are_duplicate(box_a, box_b):
    size_ratio = box_size_ratio(box_a, box_b)
    vertical_ratio = vertical_overlap_ratio(box_a, box_b)
    smaller_overlap = smaller_box_overlap_ratio(box_a, box_b)
    horizontal_center_ratio, vertical_center_ratio = center_ratios(box_a, box_b)
    return size_ratio >= DUPLICATE_MIN_SIZE_RATIO and vertical_ratio >= DUPLICATE_MIN_VERTICAL_OVERLAP and (smaller_overlap >= DUPLICATE_MIN_SMALLER_OVERLAP) and (horizontal_center_ratio <= DUPLICATE_MAX_HORIZONTAL_CENTER_RATIO) and (vertical_center_ratio <= DUPLICATE_MAX_VERTICAL_CENTER_RATIO)

def p94_strong_duplicate(a, b):
    h, v = center_ratios(a, b)
    return box_size_ratio(a, b) >= 0.5 and smaller_box_overlap_ratio(a, b) >= 0.75 and (h <= 0.2) and (v <= 0.2)

def p94_deduplicate_detections(detections):
    kept = []
    for d in sorted(detections, key=lambda x: x['confidence'], reverse=True):
        if not any((p94_strong_duplicate(d['box'], k['box']) for k in kept)):
            kept.append(d)
    return kept

def p94_committed(tid, object_decision, symbol_decision):
    obj = object_decision.get(tid)
    return obj == 'EMPTY' or (obj == 'OBJECT_PRESENT' and symbol_decision.get(tid) in ('ACCEPTED', 'REJECTED'))

def filter_current_duplicate_tracks(confirmed_tracks, symbol_history, track_cache, object_decision, symbol_decision):
    fusion = TOP_RFID_FUSION

    def pid(tid):
        if fusion is None:
            return None
        return fusion.track_to_physical.get(tid)

    def priority(t):
        tid = t['track_id']
        return (not p94_committed(tid, object_decision, symbol_decision),
            pid(tid) is None,
            tid not in track_cache,
            -t.get('hits', 0),
            tid)
    kept, suppressed = ([], [])
    for t in sorted(confirmed_tracks, key=priority):
        tid = t['track_id']
        duplicate = False
        for k in kept:
            kid = k['track_id']
            if not p94_strong_duplicate(t['box'], k['box']):
                continue
            if pid(tid) is not None and pid(kid) is not None and (pid(tid) != pid(kid)):
                continue
            if pid(tid) is not None and pid(kid) is None:
                continue
            if p94_committed(tid, object_decision, symbol_decision):
                if (object_decision.get(tid),
                    symbol_decision.get(tid)) != (object_decision.get(kid),
                    symbol_decision.get(kid)):
                    continue
            duplicate = True
            break
        if duplicate:
            suppressed.append(tid)
        else:
            kept.append(t)
    return (kept, suppressed)

# 14 | Legacy cross-ID recovery helpers (retained for compatibility; the live path tracker retains IDs
# instead)
def old_new_tracks_match(old_box, new_box):
    overlap = smaller_box_overlap_ratio(old_box, new_box)
    iou = box_iou(old_box, new_box)
    horizontal_ratio, vertical_ratio = center_ratios(old_box, new_box)
    combined_center_ratio = (horizontal_ratio ** 2 + vertical_ratio ** 2) ** 0.5
    return overlap >= STALE_TRANSFER_OVERLAP and iou >= STALE_TRANSFER_IOU and (combined_center_ratio <= STALE_TRANSFER_CENTER_RATIO)

def state_bridge_score(old_box, new_box):
    """Return a strict geometric continuity score, or None if unsafe."""
    size_ratio = box_size_ratio(old_box, new_box)
    if size_ratio < STATE_BRIDGE_MIN_SIZE_RATIO:
        return None
    smaller_overlap = smaller_box_overlap_ratio(old_box, new_box)
    iou = box_iou(old_box, new_box)
    horizontal_ratio, vertical_ratio = center_ratios(old_box, new_box)
    if horizontal_ratio > STATE_BRIDGE_MAX_HORIZONTAL_CENTER_RATIO or vertical_ratio > STATE_BRIDGE_MAX_VERTICAL_CENTER_RATIO:
        return None
    if smaller_overlap < STATE_BRIDGE_MIN_SMALLER_OVERLAP and iou < STATE_BRIDGE_MIN_IOU:
        return None
    score = 1.8 * iou + 1.4 * smaller_overlap + 0.55 * size_ratio - 0.35 * horizontal_ratio - 0.55 * vertical_ratio
    return float(score)

def has_meaningful_track_state(track_id, object_history, object_decision, symbol_history, symbol_decision):
    return track_id in object_decision or track_id in symbol_decision or (track_id in object_history and len(object_history[track_id]) > 0) or (track_id in symbol_history and len(symbol_history[track_id]) > 0)

def move_track_state(old_track_id,
    new_track_id,
    new_box,
    track_cache,
    object_history,
    object_decision,
    symbol_history,
    symbol_decision,
    symbol_sample_state,
    fast_symbol_start_after,
    fast_symbol_until):
    """Move state from a lost tracker ID to a strict reacquired ID."""
    if old_track_id in object_history:
        object_history[new_track_id] = object_history.pop(old_track_id)
    if old_track_id in object_decision:
        object_decision[new_track_id] = object_decision.pop(old_track_id)
    if old_track_id in symbol_history:
        symbol_history[new_track_id] = symbol_history.pop(old_track_id)
    if old_track_id in symbol_decision:
        symbol_decision[new_track_id] = symbol_decision.pop(old_track_id)
    if old_track_id in symbol_sample_state:
        symbol_sample_state[new_track_id] = symbol_sample_state.pop(old_track_id)
    if old_track_id in fast_symbol_start_after:
        fast_symbol_start_after[new_track_id] = fast_symbol_start_after.pop(old_track_id)
    if old_track_id in fast_symbol_until:
        fast_symbol_until[new_track_id] = fast_symbol_until.pop(old_track_id)
    if old_track_id in sample_audit:
        sample_audit[new_track_id] = sample_audit.pop(old_track_id)
    track_lineage[new_track_id] = track_lineage.pop(old_track_id, [old_track_id]) + [new_track_id]
    track_bridged_at[new_track_id] = time.time()
    old_cache = track_cache.pop(old_track_id, None)
    if old_cache is not None:
        old_cache['box'] = new_box
        old_cache['missed'] = 0
        old_cache['t_seen'] = time.monotonic()
        track_cache[new_track_id] = old_cache
    if TOP_RFID_FUSION is not None:
        TOP_RFID_FUSION.bridge(old_track_id, new_track_id)

def track_can_receive_state(track_id, object_history, symbol_decision):
    """
    A new id may take over a lost pallet's state only while it is still young.
    (Phase 27 refused it as soon as it had ANY history, i.e. after its very
    first processed frame, so one imperfect first frame made the loss permanent.)
    """
    return track_id not in symbol_decision and len(object_history.get(track_id,
        ())) <= BRIDGE_YOUNG_TRACK_MAX_OBJECT_SAMPLES

def transfer_bridged_state(old_track_id,
    new_track_id,
    new_box,
    how,
    track_cache,
    object_history,
    object_decision,
    symbol_history,
    symbol_decision,
    symbol_sample_state,
    fast_symbol_start_after,
    fast_symbol_until):
    log_event(f'STATE BRIDGE ({how}) P{old_track_id} -> P{new_track_id} | object={object_decision.get(old_track_id)} | symbol={symbol_decision.get(old_track_id)}')
    for store in (object_history,
        object_decision,
        symbol_history,
        symbol_decision,
        symbol_sample_state,
        fast_symbol_start_after,
        fast_symbol_until):
        store.pop(new_track_id, None)
    move_track_state(old_track_id,
        new_track_id,
        new_box,
        track_cache,
        object_history,
        object_decision,
        symbol_history,
        symbol_decision,
        symbol_sample_state,
        fast_symbol_start_after,
        fast_symbol_until)

def p94_bridge_candidates(tracks, old_ids, cache, now, fusion):
    pairs = {}
    for old in old_ids:
        d = cache[old]
        age = now - d['t_seen']
        for t in tracks:
            new, box = (t['track_id'], t['box'])
            if fusion is not None:
                a = fusion.track_to_physical.get(old)
                b = fusion.track_to_physical.get(new)
                if a is not None and b is not None and (a != b):
                    continue
            old_box = d['box']
            boxes = [old_box]
            if age <= 0.5:
                boxes.append(d.get('last_real_box', old_box))
            scores = []
            for candidate in boxes:
                score = state_bridge_score(candidate, box)
                if score is not None and score >= STATE_BRIDGE_MIN_SCORE:
                    scores.append(score)
                h, v = center_ratios(candidate, box)
                if age <= 0.5 and box_size_ratio(candidate,
                    box) >= 0.65 and (smaller_box_overlap_ratio(candidate, box) >= 0.75) and (h <= 0.22) and (v <= 0.22):
                    scores.append(1.8 * box_iou(candidate,
                        box) + 1.4 * smaller_box_overlap_ratio(candidate,
                        box) + 0.55 * box_size_ratio(candidate,
                        box) - 0.35 * h - 0.55 * v)
            if scores:
                pairs[old, new] = max(scores)
    return pairs

def p94_unique_pairs(pairs):
    result = []
    for (old, new), score in pairs.items():
        rivals = [v for (o, n), v in pairs.items() if (o == old or n == new) and (o, n) != (old, new)]
        if not rivals or score - max(rivals) >= STATE_BRIDGE_UNIQUE_MARGIN:
            result.append((old, new))
    return result

def bridge_reacquired_tracks(confirmed_tracks,
    current_track_ids,
    track_cache,
    object_history,
    object_decision,
    symbol_history,
    symbol_decision,
    symbol_sample_state,
    fast_symbol_start_after,
    fast_symbol_until,
    tracker,
    object_sample_state,
    symbol_quality_state):
    now = time.monotonic()
    old_ids = [tid for tid,
        d in track_cache.items() if tid not in current_track_ids and 0 <= now - d.get('t_seen', now) <= STATE_BRIDGE_MAX_MISSING_SECONDS and p94_committed(tid, object_decision, symbol_decision)]
    pairs = p94_bridge_candidates(confirmed_tracks, old_ids, track_cache, now, TOP_RFID_FUSION)
    tracks = {t['track_id']: t for t in confirmed_tracks}
    for old, new in p94_unique_pairs(pairs):
        if p94_committed(new, object_decision, symbol_decision):
            continue
        if not track_can_receive_state(new, object_history, symbol_decision):
            continue
        if old not in track_cache:
            continue
        transfer_bridged_state(old,
            new,
            tracks[new]['box'],
            'P94 continuity',
            track_cache,
            object_history,
            object_decision,
            symbol_history,
            symbol_decision,
            symbol_sample_state,
            fast_symbol_start_after,
            fast_symbol_until)
        tracker.tracks.pop(old, None)
        object_history[new] = deque(maxlen=OBJECT_HISTORY_FRAMES)
        symbol_history.pop(new, None)
        symbol_sample_state.pop(new, None)
        fast_symbol_start_after.pop(new, None)
        fast_symbol_until.pop(new, None)
        for store in (object_sample_state, symbol_quality_state):
            store.pop(old, None)
            store.pop(new, None)
        log_event(f'P94 RETIRED P{old}; state retained by P{new}')

# 15 | Normalize model class labels
def normalize_object_class(name):
    text = str(name).strip().upper().replace('-', '_').replace(' ', '_')
    if 'EMPTY' in text:
        return 'EMPTY'
    if 'OBJECT' in text or 'PRESENT' in text or 'REJECT' in text:
        return 'OBJECT_PRESENT'
    return text

def normalize_symbol_class(name):
    text = str(name).strip().upper().replace('-', '_').replace(' ', '_')
    if text == 'X':
        return 'X'
    if text == 'NO_X' or 'NO_X' in text:
        return 'NO_X'
    return text

# 16 | Object classification and asymmetric temporal confirmation
def classify_empty_object(classifier, crop):
    result = classifier.predict(source=crop, imgsz=OBJECT_IMAGE_SIZE, device=0, verbose=False)[0]
    if result.probs is None:
        return ('UNKNOWN', 0.0)
    class_id = int(result.probs.top1)
    confidence = float(result.probs.top1conf.item())
    class_name = normalize_object_class(result.names[class_id])
    return (class_name, confidence)

def update_object_decision(track_id,
    observed_state,
    observed_confidence,
    object_history,
    object_decision,
    object_sample_state,
    allow_state_change):
    """
    Stable EMPTY / OBJECT_PRESENT state machine.

    Key behavior:
      * New pallets may establish their initial state normally.
      * Once a pallet is OBJECT_PRESENT, an unsafe EMPTY observation caused by
        a hand, pole, wire, partial occlusion, or unstable view is IGNORED.
      * Once a pallet is EMPTY, an unsafe OBJECT_PRESENT observation is IGNORED.
      * Real state changes are allowed only in a clean/stable view and require
        spaced, repeated evidence.

    This prevents a temporary obstruction from clearing ACCEPTED/REJECTED and
    forcing the symbol stage to start CHECKING again.
    """
    if track_id not in object_history:
        object_history[track_id] = deque(maxlen=OBJECT_HISTORY_FRAMES)
    history = object_history[track_id]
    current_decision = object_decision.get(track_id)
    valid_observation = observed_state in ('EMPTY', 'OBJECT_PRESENT') and observed_confidence >= OBJECT_MIN_CONFIDENCE
    now = time.time()
    previous_sample_time = float(object_sample_state.get(track_id, 0.0))
    time_ready = now - previous_sample_time >= OBJECT_OBSERVATION_MIN_SECONDS
    should_append = valid_observation and time_ready
    if should_append and current_decision == 'OBJECT_PRESENT':
        if observed_state == 'EMPTY' and (not allow_state_change):
            should_append = False
    elif should_append and current_decision == 'EMPTY':
        if observed_state == 'OBJECT_PRESENT' and (not allow_state_change) and (observed_confidence < OBJECT_FAST_ADD_MIN_CONFIDENCE):
            should_append = False
    if should_append:
        history.append((observed_state, observed_confidence))
        object_sample_state[track_id] = now
    empty_votes = sum((1 for state, _ in history if state == 'EMPTY'))
    object_votes = sum((1 for state, _ in history if state == 'OBJECT_PRESENT'))
    current_decision = object_decision.get(track_id)
    if current_decision is None:
        if object_votes >= OBJECT_PRESENT_INITIAL_VOTES:
            object_decision[track_id] = 'OBJECT_PRESENT'
        elif empty_votes >= EMPTY_INITIAL_VOTES:
            object_decision[track_id] = 'EMPTY'
    elif current_decision == 'EMPTY':
        if allow_state_change:
            required_votes = OBJECT_RECOVERY_VOTES
            minimum_confidence = OBJECT_RECOVERY_MIN_CONFIDENCE
            transition_name = 'clean'
        else:
            required_votes = OBJECT_FAST_ADD_CONSECUTIVE_VOTES
            minimum_confidence = OBJECT_FAST_ADD_MIN_CONFIDENCE
            transition_name = 'fast'
        strong_object_streak = 0
        for state, confidence in reversed(history):
            if state == 'OBJECT_PRESENT' and confidence >= minimum_confidence:
                strong_object_streak += 1
            else:
                break
        if strong_object_streak >= required_votes:
            object_decision[track_id] = 'OBJECT_PRESENT'
            log_event(f'P{track_id} OBJECT CHANGE: EMPTY -> OBJECT_PRESENT ({strong_object_streak} {transition_name} strong object observations)')
    elif current_decision == 'OBJECT_PRESENT':
        if allow_state_change:
            strong_empty_streak = 0
            for state, confidence in reversed(history):
                if state == 'EMPTY' and confidence >= OBJECT_REMOVAL_MIN_CONFIDENCE:
                    strong_empty_streak += 1
                else:
                    break
            if strong_empty_streak >= OBJECT_REMOVAL_CONSECUTIVE_VOTES:
                object_decision[track_id] = 'EMPTY'
                log_event(f'P{track_id} OBJECT CHANGE: OBJECT_PRESENT -> EMPTY ({strong_empty_streak} clean strong EMPTY observations)')
    stable_state = object_decision.get(track_id)
    matching_confidences = [confidence for state, confidence in history if state == stable_state]
    stable_confidence = sum(matching_confidences) / len(matching_confidences) if matching_confidences else 0.0
    return (stable_state, stable_confidence, empty_votes, object_votes)

# 17 | Marking crop and inference
def prepare_medium_focus(symbol_crop):
    if symbol_crop is None or symbol_crop.size == 0:
        return None
    height, width = symbol_crop.shape[:2]
    x1 = int(round(FOCUS_X1 * width))
    y1 = int(round(FOCUS_Y1 * height))
    x2 = int(round(FOCUS_X2 * width))
    y2 = int(round(FOCUS_Y2 * height))
    x1 = max(0, min(width - 1, x1))
    y1 = max(0, min(height - 1, y1))
    x2 = max(x1 + 1, min(width, x2))
    y2 = max(y1 + 1, min(height, y2))
    focused = symbol_crop[y1:y2, x1:x2].copy()
    if focused.size == 0:
        return None
    focus_height, focus_width = focused.shape[:2]
    scale = min(SYMBOL_IMAGE_SIZE / focus_width, SYMBOL_IMAGE_SIZE / focus_height)
    new_width = max(1, int(round(focus_width * scale)))
    new_height = max(1, int(round(focus_height * scale)))
    resized = cv2.resize(focused, (new_width, new_height), interpolation=cv2.INTER_LINEAR)
    mean_bgr = np.mean(focused.reshape(-1, 3), axis=0)
    fill = tuple((int(round(value)) for value in mean_bgr))
    canvas = np.empty((SYMBOL_IMAGE_SIZE, SYMBOL_IMAGE_SIZE, 3), dtype=np.uint8)
    canvas[:, :] = fill
    left = (SYMBOL_IMAGE_SIZE - new_width) // 2
    top = (SYMBOL_IMAGE_SIZE - new_height) // 2
    canvas[top:top + new_height, left:left + new_width] = resized
    return canvas

def classify_medium_focus_symbol(verifier, prepared_crop):
    result = verifier.predict(source=prepared_crop, imgsz=SYMBOL_IMAGE_SIZE, device=0, verbose=False)[0]
    if result.probs is None:
        return ('UNKNOWN', 0.0, 0.0, 0.0)
    probabilities = result.probs.data.detach().cpu().tolist()
    probability_map = {normalize_symbol_class(result.names[index]): float(probability) for index,
        probability in enumerate(probabilities)}
    p_x = probability_map.get('X', 0.0)
    p_no_x = probability_map.get('NO_X', 0.0)
    if p_x >= p_no_x:
        return ('X', p_x, p_x, p_no_x)
    return ('NO_X', p_no_x, p_x, p_no_x)

# 18 | Select reliable and sufficiently separated marking views
def box_center_and_diagonal(box):
    x1, y1, x2, y2 = box
    center_x = (x1 + x2) / 2.0
    center_y = (y1 + y2) / 2.0
    width = max(1.0, x2 - x1)
    height = max(1.0, y2 - y1)
    diagonal = float(np.hypot(width, height))
    return (center_x, center_y, diagonal)

def is_left_turn_hold_zone(box, frame_width):
    """Return True when a pallet is in the known unstable left-hand turn."""
    x1, _, x2, _ = box
    center_x = (x1 + x2) / 2.0
    if frame_width <= 0:
        return False
    center_ratio = center_x / float(frame_width)
    return center_ratio <= LEFT_TURN_HOLD_X_RATIO

def update_dynamic_symbol_gate(track_id, track, symbol_quality_state, manual_recheck=False):
    """
    Decide whether the CURRENT tracked view is safe for X/NO_X voting.

    No fixed image rectangle is used.  During normal clockwise motion a trusted
    symbol view must be:
      * moving left (the lower straight after the right-side wire),
      * moving mostly horizontally (not a turn),
      * detected with reasonable confidence/ring overlap,
      * geometrically stable for several consecutive frames.

    Any unstable/wire/turn view resets the stability counter and starts a short
    recovery timer.
    """
    now = time.time()
    box = track['box']
    if manual_recheck:
        symbol_quality_state[track_id] = {'box': box,
            'stable_frames': SYMBOL_CLEAN_REQUIRED_STABLE_FRAMES,
            'recover_until': 0.0}
        return (True, 'MANUAL')
    velocity_x = float(track.get('velocity_x', 0.0))
    velocity_y = float(track.get('velocity_y', 0.0))
    confidence = float(track.get('confidence', 0.0))
    ring_overlap = float(track.get('overlap', 0.0))
    if SYMBOL_CLEAN_ALLOW_BOTH_DIRECTIONS:
        if SYMBOL_CLEAN_REQUIRE_HORIZONTAL:
            moving_left = abs(velocity_x) >= SYMBOL_CLEAN_MIN_SPEED
        else:
            moving_left = float(np.hypot(velocity_x, velocity_y)) >= SYMBOL_CLEAN_MIN_SPEED
    else:
        moving_left = velocity_x <= -SYMBOL_CLEAN_MIN_LEFTWARD_VX
    mostly_horizontal = abs(velocity_x) >= SYMBOL_CLEAN_HORIZONTAL_DOMINANCE * max(abs(velocity_y),
        0.25) or not SYMBOL_CLEAN_REQUIRE_HORIZONTAL
    detector_good = confidence >= SYMBOL_CLEAN_MIN_DETECT_CONFIDENCE and ring_overlap >= SYMBOL_CLEAN_MIN_RING_OVERLAP
    previous = symbol_quality_state.get(track_id)
    if previous is None:
        symbol_quality_state[track_id] = {'box': box,
            'stable_frames': 1 if moving_left and mostly_horizontal and detector_good else 0,
            'recover_until': now + SYMBOL_CLEAN_RECOVERY_SECONDS}
        return (False, 'WARMUP')
    previous_box = previous.get('box', box)
    current_iou = box_iou(previous_box, box)
    current_size_ratio = box_size_ratio(previous_box, box)
    horizontal_center_ratio, vertical_center_ratio = center_ratios(previous_box, box)
    geometry_stable = current_iou >= SYMBOL_CLEAN_MIN_BOX_IOU and current_size_ratio >= SYMBOL_CLEAN_MIN_SIZE_RATIO and (horizontal_center_ratio <= SYMBOL_CLEAN_MAX_HORIZONTAL_CENTER_RATIO) and (vertical_center_ratio <= SYMBOL_CLEAN_MAX_VERTICAL_CENTER_RATIO)
    clean_now = moving_left and mostly_horizontal and detector_good and geometry_stable
    if clean_now:
        stable_frames = int(previous.get('stable_frames', 0)) + 1
        recover_until = float(previous.get('recover_until', 0.0))
    else:
        stable_frames = 0
        recover_until = now + SYMBOL_CLEAN_RECOVERY_SECONDS
    symbol_quality_state[track_id] = {'box': box, 'stable_frames': stable_frames, 'recover_until': recover_until}
    if not moving_left:
        return (False, 'HOLD-DIRECTION')
    if not mostly_horizontal:
        return (False, 'HOLD-TURN')
    if not detector_good:
        return (False, 'HOLD-DETECT')
    if not geometry_stable:
        return (False, 'HOLD-RECOVER')
    if now < recover_until:
        return (False, 'HOLD-RECOVER')
    if stable_frames < SYMBOL_CLEAN_REQUIRED_STABLE_FRAMES:
        return (False, f'STABILIZE-{stable_frames}/{SYMBOL_CLEAN_REQUIRED_STABLE_FRAMES}')
    return (True, 'CLEAN')

def should_take_symbol_sample(track_id, box, symbol_sample_state, manual_recheck=False, fast_mode=False):
    now = time.time()
    center_x, center_y, diagonal = box_center_and_diagonal(box)
    previous = symbol_sample_state.get(track_id)
    if previous is None:
        return (True, now, center_x, center_y, diagonal)
    elapsed = now - previous['time']
    center_distance = float(np.hypot(center_x - previous['center_x'], center_y - previous['center_y']))
    reference_diagonal = max(1.0, (diagonal + previous['diagonal']) / 2.0)
    distance_ratio = center_distance / reference_diagonal
    if manual_recheck:
        allowed = elapsed >= SYMBOL_SAMPLE_MIN_SECONDS
    elif fast_mode:
        allowed = elapsed >= FAST_SYMBOL_SAMPLE_MIN_SECONDS and distance_ratio >= FAST_SYMBOL_MIN_CENTER_DISTANCE_RATIO
    else:
        allowed = elapsed >= SYMBOL_SAMPLE_MIN_SECONDS and distance_ratio >= SYMBOL_SAMPLE_MIN_CENTER_DISTANCE_RATIO
    return (allowed, now, center_x, center_y, diagonal)

def commit_sample_position(track_id, sample_time, center_x, center_y, diagonal, symbol_sample_state):
    symbol_sample_state[track_id] = {'time': sample_time,
        'center_x': center_x,
        'center_y': center_y,
        'diagonal': diagonal}

# 19 | Reset and audit marking evidence
def clear_symbol_state(track_id, symbol_history, symbol_decision, symbol_sample_state):
    fast_no_x_deferred.pop(track_id, None)
    sample_audit.pop(track_id, None)
    symbol_history.pop(track_id, None)
    symbol_decision.pop(track_id, None)
    symbol_sample_state.pop(track_id, None)

def _audit_float(value):
    try:
        return round(float(value), 4)
    except Exception:
        return None

def audit_note_tracks(confirmed_tracks):
    try:
        now = time.time()
        for track in confirmed_tracks:
            track_born.setdefault(track['track_id'], now)
    except Exception:
        pass

def audit_note_frame(track_id, track, clean_view_ready, gate_reason, symbol_quality_state):
    """Remember this frame's gate result + box-stability numbers (read only)."""
    try:
        box = track['box']
        previous = audit_prev_box.get(track_id)
        if previous is None:
            iou = size_ratio = h = v = None
        else:
            iou = box_iou(previous, box)
            size_ratio = box_size_ratio(previous, box)
            h, v = center_ratios(previous, box)
        audit_prev_box[track_id] = box
        audit_frame_info[track_id] = {'clean_view': bool(clean_view_ready),
            'gate_reason': str(gate_reason),
            'vx': _audit_float(track.get('velocity_x', 0.0)),
            'vy': _audit_float(track.get('velocity_y', 0.0)),
            'detector_confidence': _audit_float(track.get('confidence', 0.0)),
            'ring_overlap': _audit_float(track.get('overlap', 0.0)),
            'stable_frames': symbol_quality_state.get(track_id, {}).get('stable_frames'),
            'box_iou_vs_prev_frame': _audit_float(iou) if iou is not None else None,
            'size_ratio_vs_prev_frame': _audit_float(size_ratio) if size_ratio is not None else None,
            'center_h_ratio': _audit_float(h) if h is not None else None,
            'center_v_ratio': _audit_float(v) if v is not None else None}
    except Exception:
        pass

def audit_record_sample(track_id,
    symbol_state,
    symbol_confidence,
    p_x,
    p_no_x,
    sample_time,
    center_x,
    center_y,
    diagonal,
    box,
    mode,
    stored,
    prepared_crop,
    full_crop):
    """One X/NO_X sample that passed the minimum confidence (stored or deferred)."""
    try:
        if track_id not in sample_audit:
            sample_audit[track_id] = deque(maxlen=AUDIT_MAX_SAMPLES_PER_TRACK)
        info = dict(audit_frame_info.get(track_id, {}))
        info.update({'time': float(sample_time),
            'time_text': time.strftime('%H:%M:%S', time.localtime(sample_time)),
            'center': (round(float(center_x), 1), round(float(center_y), 1)),
            'diagonal': round(float(diagonal), 1),
            'box': tuple((int(v) for v in box)),
            'state': str(symbol_state),
            'confidence': _audit_float(symbol_confidence),
            'p_x': _audit_float(p_x),
            'p_no_x': _audit_float(p_no_x),
            'mode': mode,
            'stored_as_vote': bool(stored),
            'crop': None if prepared_crop is None else prepared_crop.copy(),
            'full_crop': None if full_crop is None else full_crop.copy()})
        sample_audit[track_id].append(info)
    except Exception:
        pass

def audit_commit(track_id,
    decision_before,
    decision_after,
    fast_mode,
    clean_view_ready,
    gate_reason,
    x_votes,
    no_x_votes,
    observations,
    object_state,
    object_confidence,
    track,
    box,
    frame):
    """Everything needed to reconstruct why a terminal decision was made."""
    try:
        import json
        now = time.time()
        stamp = time.strftime('%H%M%S', time.localtime(now)) + f'_{int(now % 1 * 1000):03d}'
        mode = 'FAST' if fast_mode else 'CLEAN'
        kind = 'FIRST' if decision_before is None else f'CHANGE {decision_before}->{decision_after}'
        tag = f'{stamp}_P{track_id}_{decision_after}_{mode}'
        records = list(sample_audit.get(track_id, ()))
        stored = [r for r in records if r['stored_as_vote']][-3:]
        deferred = [r for r in records if not r['stored_as_vote']]
        movement = []
        for first, second in zip(stored, stored[1:]):
            dx = second['center'][0] - first['center'][0]
            dy = second['center'][1] - first['center'][1]
            distance = (dx * dx + dy * dy) ** 0.5
            diagonal = max(1.0, (first['diagonal'] + second['diagonal']) / 2.0)
            movement.append({'px': round(distance, 1),
                'ratio_of_diagonal': round(distance / diagonal, 3),
                'seconds': round(second['time'] - first['time'], 3)})
        total_px = None
        if len(stored) >= 2:
            dx = stored[-1]['center'][0] - stored[0]['center'][0]
            dy = stored[-1]['center'][1] - stored[0]['center'][1]
            total_px = round((dx * dx + dy * dy) ** 0.5, 1)
        violation = [r['time_text'] for r in stored if r['state'] == 'NO_X' and (not r['clean_view']) and (r['mode'] != 'MANUAL')]
        born = track_born.get(track_id)
        bridged = track_bridged_at.get(track_id)
        lineage = track_lineage.get(track_id, [track_id])
        files = []
        SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
        for number, record in enumerate(stored, start=1):
            if record['crop'] is not None:
                name = f'{tag}_obs{number}.jpg'
                cv2.imwrite(str(SAMPLES_DIR / name), record['crop'])
                files.append(name)
        audit_folder = AUDIT_DIR / tag
        audit_folder.mkdir(parents=True, exist_ok=True)
        annotated = frame.copy()
        x1, y1, x2, y2 = [int(v) for v in box]
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 255), 3)
        cv2.putText(annotated,
            f'P{track_id} {decision_after} {mode}',
            (x1, max(20, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 255),
            2)
        cv2.imwrite(str(audit_folder / 'frame.jpg'), annotated)
        if stored and stored[-1]['full_crop'] is not None:
            cv2.imwrite(str(audit_folder / 'pallet_crop.jpg'), stored[-1]['full_crop'])

        def public(record):
            return {k: v for k, v in record.items() if k not in ('crop', 'full_crop')}
        audit = {'time': time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(now)),
            'track': f'P{track_id}',
            'kind': kind,
            'decision': decision_after,
            'mode': mode,
            'clean_view_ready_at_commit': bool(clean_view_ready),
            'gate_reason_at_commit': str(gate_reason),
            'votes': {'X': x_votes, 'NO_X': no_x_votes, 'observations': observations},
            'object_state': object_state,
            'object_confidence': _audit_float(object_confidence),
            'box': tuple((int(v) for v in box)),
            'center': ((x1 + x2) / 2.0, (y1 + y2) / 2.0),
            'detector_confidence': _audit_float(track.get('confidence', 0.0)),
            'ring_overlap': _audit_float(track.get('overlap', 0.0)),
            'vx': _audit_float(track.get('velocity_x', 0.0)),
            'vy': _audit_float(track.get('velocity_y', 0.0)),
            'tracker_lineage': ' -> '.join((f'P{i}' for i in lineage)),
            'seconds_since_id_first_seen': None if born is None else round(now - born, 2),
            'seconds_since_last_bridge_into_id': None if bridged is None else round(now - bridged, 2),
            'samples_used': [public(r) for r in stored],
            'sample_crop_files': files,
            'movement_between_samples': movement,
            'total_movement_px_first_to_last': total_px,
            'samples_NOT_stored_unsafe_view_NO_X': [public(r) for r in deferred][-6:],
            'RULE_VIOLATION_unsafe_NO_X_counted': violation}
        with open(audit_folder / 'decision.json', 'w', encoding='utf-8') as handle:
            json.dump(audit, handle, indent=2, default=str)
        lines = ['',
            f"DECISION COMMIT  {audit['time']}  track=P{track_id}  {kind}",
            f'  decision={decision_after}  mode={mode}  clean_view={bool(clean_view_ready)}  gate={gate_reason}',
            f'  votes X={x_votes} NO_X={no_x_votes} obs={observations}  object={object_state} {object_confidence:.2f}',
            f"  box={audit['box']} center=({audit['center'][0]:.0f},{audit['center'][1]:.0f}) det_conf={audit['detector_confidence']} ring={audit['ring_overlap']} vx={audit['vx']} vy={audit['vy']}",
            f"  lineage={audit['tracker_lineage']}  id_age={audit['seconds_since_id_first_seen']}s  since_bridge={audit['seconds_since_last_bridge_into_id']}s"]
        for number, record in enumerate(stored, start=1):
            lines.append(f"  sample {number}: {record['state']} conf={record['confidence']} p_x={record['p_x']} p_no_x={record['p_no_x']} mode={record['mode']} clean={record.get('clean_view')} gate={record.get('gate_reason')} center={record['center']} t={record['time_text']} stable={record.get('stable_frames')} iou={record.get('box_iou_vs_prev_frame')} size={record.get('size_ratio_vs_prev_frame')}")
        lines.append(f'  movement={movement}  total={total_px}px')
        lines.append(f"  deferred unsafe NO_X samples (not counted): {len(deferred)}  RULE_VIOLATION={(violation if violation else 'none')}")
        lines.append(f'  files: {files}  folder: {audit_folder.name}')
        with open(AUDIT_LOG_FILE, 'a', encoding='utf-8') as handle:
            handle.write('\n'.join(lines) + '\n')
        if violation:
            log_event(f'P{track_id} AUDIT RULE VIOLATION: unsafe NO_X counted at {violation}')
    except Exception as error:
        try:
            with open(AUDIT_LOG_FILE, 'a', encoding='utf-8') as handle:
                handle.write(f'AUDIT ERROR P{track_id}: {error!r}\n')
        except Exception:
            pass

def should_store_symbol_sample(symbol_state, view_is_clean):
    """
    Evidence quality rule for X / NO_X samples.

    X seen            -> positive evidence, stored from any view.
    NO_X, clean view  -> reliable, stored.
    NO_X, NOT clean   -> the X may be hidden by the angle / turn / wire / an
                         unstable box, so it proves nothing: NOT stored.
    (A larger number of such samples would not help: they all come from the
    same bad view.  Only a clean view can show that no X is present.)
    """
    if symbol_state == 'NO_X':
        return bool(view_is_clean)
    return True

def note_deferred_no_x(track_id):
    count = fast_no_x_deferred.get(track_id, 0) + 1
    fast_no_x_deferred[track_id] = count
    if count == 3:
        log_event(f'P{track_id} FAST NO_X DEFERRED | 3 NO_X samples from a NOT-clean view were not counted (Phase 32 would have committed ACCEPTED here); staying CHECKING until a clean view decides')

def log_bridge_diag(message):
    try:
        with open(BRIDGE_DIAG_FILE, 'a', encoding='utf-8') as handle:
            handle.write(time.strftime('%H:%M:%S ') + message + '\n')
    except Exception:
        pass

def diagnose_unbridged_tracks(confirmed_tracks,
    current_track_ids,
    track_cache,
    object_history,
    object_decision,
    symbol_history,
    symbol_decision):
    """
    DIAGNOSTIC ONLY - reads state, changes nothing.

    For every brand-new tracker id that got no state although a lost pallet
    with state is still remembered, write every candidate's metrics and the
    first bridge condition that failed (same order as state_bridge_score).
    """
    now = time.monotonic()
    lost = [old_id for old_id,
        data in track_cache.items() if old_id not in current_track_ids and has_meaningful_track_state(old_id, object_history, object_decision, symbol_history, symbol_decision)]
    if not lost:
        return
    for track in confirmed_tracks:
        new_id = track['track_id']
        if new_id in track_cache:
            continue
        new_box = track['box']
        young = track_can_receive_state(new_id, object_history, symbol_decision)
        rows = []
        scored = []
        for old_id in lost:
            old = track_cache[old_id]
            old_box = old['box']
            missing = now - old.get('t_seen', now)
            size_ratio = box_size_ratio(old_box, new_box)
            iou = box_iou(old_box, new_box)
            overlap = smaller_box_overlap_ratio(old_box, new_box)
            horizontal, vertical = center_ratios(old_box, new_box)
            score = state_bridge_score(old_box, new_box)
            if missing > STATE_BRIDGE_MAX_MISSING_SECONDS:
                reason = f'missing {missing:.2f}s > {STATE_BRIDGE_MAX_MISSING_SECONDS:.2f}s'
            elif size_ratio < STATE_BRIDGE_MIN_SIZE_RATIO:
                reason = f'size_ratio {size_ratio:.2f} < {STATE_BRIDGE_MIN_SIZE_RATIO:.2f}'
            elif horizontal > STATE_BRIDGE_MAX_HORIZONTAL_CENTER_RATIO:
                reason = f'horizontal {horizontal:.2f} > {STATE_BRIDGE_MAX_HORIZONTAL_CENTER_RATIO:.2f}'
            elif vertical > STATE_BRIDGE_MAX_VERTICAL_CENTER_RATIO:
                reason = f'vertical {vertical:.2f} > {STATE_BRIDGE_MAX_VERTICAL_CENTER_RATIO:.2f}'
            elif overlap < STATE_BRIDGE_MIN_SMALLER_OVERLAP and iou < STATE_BRIDGE_MIN_IOU:
                reason = f'overlap {overlap:.2f} < {STATE_BRIDGE_MIN_SMALLER_OVERLAP:.2f} and iou {iou:.2f} < {STATE_BRIDGE_MIN_IOU:.2f}'
            elif score is not None and score < STATE_BRIDGE_MIN_SCORE:
                reason = f'score {score:.2f} < {STATE_BRIDGE_MIN_SCORE:.2f}'
            else:
                reason = 'geometry passes'
                scored.append((score, old_id))
            rows.append(f"    old=P{old_id} symbol={symbol_decision.get(old_id)} object={object_decision.get(old_id)} missing={missing:.2f}s old_box={tuple((int(v) for v in old_box))} size_ratio={size_ratio:.2f} iou={iou:.2f} overlap={overlap:.2f} h={horizontal:.2f} v={vertical:.2f} score={('-' if score is None else format(score,
                '.2f'))} -> {reason}")
        scored.sort(reverse=True)
        if not young:
            verdict = 'new id is not young (already has a symbol decision or > 3 object samples)'
        elif len(scored) > 1 and scored[0][0] - scored[1][0] < STATE_BRIDGE_UNIQUE_MARGIN:
            verdict = f'AMBIGUOUS: best {scored[0][0]:.2f} vs second {scored[1][0]:.2f} (margin < {STATE_BRIDGE_UNIQUE_MARGIN:.2f})'
        elif scored and scored[0][0] < STATE_BRIDGE_MIN_SCORE:
            verdict = 'best score below minimum'
        elif scored:
            verdict = f'strict geometry passes for P{scored[0][1]} (taken by another id?)'
        else:
            verdict = 'no candidate passes the strict geometry'
        log_bridge_diag(f'BRIDGE REJECT new=P{new_id} new_box={tuple((int(v) for v in new_box))} young={young} | {verdict}')
        for row in rows:
            log_bridge_diag(row)

# 20 | Establish or revise the marking decision from eligible votes
def update_three_view_decision(track_id, symbol_history, symbol_decision, fast_mode=False):
    history = symbol_history.get(track_id, deque())
    observations = len(history)
    x_votes = sum((1 for state, _ in history if state == 'X'))
    no_x_votes = sum((1 for state, _ in history if state == 'NO_X'))
    current_decision = symbol_decision.get(track_id)
    if current_decision is None and observations >= SYMBOL_REQUIRED_OBSERVATIONS:
        if fast_mode:
            if x_votes >= FAST_SYMBOL_REQUIRED_IDENTICAL_VOTES:
                symbol_decision[track_id] = 'REJECTED'
            elif no_x_votes >= FAST_SYMBOL_REQUIRED_IDENTICAL_VOTES:
                symbol_decision[track_id] = 'ACCEPTED'
        elif x_votes >= SYMBOL_REQUIRED_VOTES:
            symbol_decision[track_id] = 'REJECTED'
        elif no_x_votes >= SYMBOL_REQUIRED_VOTES:
            symbol_decision[track_id] = 'ACCEPTED'
    elif current_decision == 'ACCEPTED' and observations >= SYMBOL_REQUIRED_OBSERVATIONS and (x_votes >= SYMBOL_CHANGE_REQUIRED_OPPOSITE_VOTES):
        symbol_decision[track_id] = 'REJECTED'
        log_event(f'P{track_id} SYMBOL CHANGE CONFIRMED: ACCEPTED -> REJECTED | reliable votes X={x_votes} NO_X={no_x_votes}')
    elif current_decision == 'REJECTED' and observations >= SYMBOL_REQUIRED_OBSERVATIONS and (no_x_votes >= SYMBOL_CHANGE_REQUIRED_OPPOSITE_VOTES):
        symbol_decision[track_id] = 'ACCEPTED'
        log_event(f'P{track_id} SYMBOL CHANGE CONFIRMED: REJECTED -> ACCEPTED | reliable votes X={x_votes} NO_X={no_x_votes}')
    return (symbol_decision.get(track_id), x_votes, no_x_votes, observations)

# 21 | Operator overlay and display helpers
def draw_pallet(output, box, label, color, thickness=4):
    x1, y1, x2, y2 = box
    cv2.rectangle(output, (x1, y1), (x2, y2), color, thickness)
    cv2.putText(output, label, (x1, max(30, y1 - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)

def advance_held_box(data, frame_width, frame_height, belt_moving=True, ring_mask=None):
    """
    Move a not-detected pallet's remembered box by its last velocity - but only
    when that is physically plausible:

      * belt_moving False  -> nothing on the belt is moving, so a pallet that is
        merely undetected has not moved either: the box stays where it is.
      * ring_mask given    -> a pallet on the conveyor cannot leave the
        conveyor: a move that would put the box centre outside the ring is not
        made (the box stays at its last position inside it).
    """
    if not belt_moving:
        return
    vx = float(data.get('vx', 0.0))
    vy = float(data.get('vy', 0.0))
    shift_x = max(-HELD_BOX_MAX_SHIFT_PER_FRAME, min(HELD_BOX_MAX_SHIFT_PER_FRAME, vx))
    shift_y = max(-HELD_BOX_MAX_SHIFT_PER_FRAME, min(HELD_BOX_MAX_SHIFT_PER_FRAME, vy))
    x1, y1, x2, y2 = data['box']
    box_width = x2 - x1
    box_height = y2 - y1
    x1 = max(0, min(frame_width - box_width, x1 + shift_x))
    y1 = max(0, min(frame_height - box_height, y1 + shift_y))
    if ring_mask is not None:
        center_x = int(round(x1 + box_width / 2.0))
        center_y = int(round(y1 + box_height / 2.0))
        mask_height, mask_width = ring_mask.shape[:2]
        if not (0 <= center_x < mask_width and 0 <= center_y < mask_height and (ring_mask[center_y, center_x] > 0)):
            return
    data['box'] = (int(round(x1)), int(round(y1)), int(round(x1 + box_width)), int(round(y1 + box_height)))
    data['vx'] = vx * HELD_BOX_VELOCITY_DECAY
    data['vy'] = vy * HELD_BOX_VELOCITY_DECAY

def build_visible_track_cache(track_cache, current_track_ids, now):
    """Draw/count only current confirmed observations; keep hidden state internal.

    Predicted boxes in track_cache remain available for the continuity bridge,
    but never enter the live display or physical pallet count.
    """
    return {tid: data for tid, data in track_cache.items() if tid in current_track_ids and data.get('missed', 0) == 0}
# 22 | Physical RFID identity and PLC input configuration
TOP_RFID_FUSION = None
TOP_RFID_PLC_IP = '192.168.82.231'
TOP_RFID_WORDS = [f'IO_Link_Master_ST1_to_ST4:I1.Data[{i}]' for i in range(128, 132)]
RFID_PHYSICAL_MAP = {(-8188, 336, -18499, -14824): 1,
    (-8188, 336, -18498, 7750): 2,
    (-8188, 336, -18499, 21259): 3,
    (-8188, 336, -18498, 11138): 4,
    (-8188, 336, -18498, 5934): 5,
    (-8188, 336, -18499, 12969): 6}
RFID_NONE = (0, 0, 0, 0)
TOP_RFID_DEFAULT_ZONE = (1050, 535, 1255, 720)
TOP_RFID_ZONE_FILE = SYSTEM_ROOT / 'CONFIG' / '63_top_rfid_center_zone.json'
TOP_RFID_OUTPUT_DIR = SYSTEM_ROOT / 'RESULTS' / '69_Dual_RFID_Persistent_Readonly'
TOP_RFID_EVENT_MAX_AGE_S = 2.0
TOP_RFID_CENTER_PRE_EVENT_S = 0.75
TOP_RFID_POLL_DELAY_S = 0.055
TOP_RFID_DIRECTION_EPS = 0.5
TOP_RFID_COLOR = (255, 0, 255)
RFID_RECOVER_MAX_MISSING_SECONDS = 6.0
RFID_RECOVER_MIN_SIZE_RATIO = 0.65
RFID_RECOVER_UNIQUE_SCORE_MARGIN = 0.2
RFID_SIX_VISIBLE_CONFIRM_FRAMES = 4

def top_rfid_validate_zone(zone, width=1920, height=1080):
    try:
        x1, y1, x2, y2 = [int(v) for v in zone]
    except (ValueError, TypeError):
        return None
    if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
        return None
    if x2 - x1 < 35 or y2 - y1 < 30:
        return None
    return (x1, y1, x2, y2)

# Legacy single-reader polling implementation retained for reference/compatibility.
class TopRFIDReadOnly:
    """Background PLC reader. Never calls PLC.Write or modifies Phase40."""

    def __init__(self):
        self.events = queue.Queue(maxsize=64)
        self.stop = threading.Event()
        self.thread = None
        self.status = 'STARTING'

    def start(self):
        self.thread = threading.Thread(target=self._poll, daemon=True)
        self.thread.start()

    def close(self):
        self.stop.set()
        if self.thread is not None:
            self.thread.join(timeout=0.3)

    def _poll(self):
        try:
            from pylogix import PLC
        except ImportError:
            self.status = 'PYLOGIX MISSING: python -m pip install pylogix'
            print('[P63 RFID] pylogix missing. Vision will continue.')
            return
        previous = None
        last_error_print = 0.0
        while not self.stop.is_set():
            try:
                with PLC() as comm:
                    comm.IPAddress = TOP_RFID_PLC_IP
                    comm.SocketTimeout = 2
                    while not self.stop.is_set():
                        t0 = time.monotonic()
                        replies = comm.Read(TOP_RFID_WORDS)
                        if not isinstance(replies, (list, tuple)) or len(replies) != 4:
                            raise RuntimeError(f"PLC batch read invalid: {getattr(replies, 'Status', replies)}")
                        if any((str(x.Status) != 'Success' or x.Value is None for x in replies)):
                            raise RuntimeError('PLC batch read failed: ' + ', '.join((str(x.Status) for x in replies)))
                        raw = tuple((int(x.Value) for x in replies))
                        t1 = time.monotonic()
                        self.status = 'ONLINE'
                        if raw == RFID_NONE:
                            previous = None
                        else:
                            physical = RFID_PHYSICAL_MAP.get(raw)
                            if physical is not None and physical != previous:
                                previous = physical
                                try:
                                    self.events.put_nowait({'id': physical,
                                        'monotonic': (t0 + t1) / 2.0,
                                        'wall': time.strftime('%Y-%m-%d %H:%M:%S'),
                                        'raw': raw})
                                except queue.Full:
                                    print('[P63 RFID] Event queue full; discarded event')
                            elif physical is None:
                                pass
                        self.stop.wait(TOP_RFID_POLL_DELAY_S)
            except Exception as exc:
                self.status = 'PLC READ ERROR'
                if time.monotonic() - last_error_print > 8:
                    print(f'[P63 RFID] PLC read failure: {exc}')
                    last_error_print = time.monotonic()
                self.stop.wait(0.8)

# 23 | Map temporary camera tracks to persistent physical pallet IDs
class TopRFIDAssociation:
    """Persistent PHYSICAL pallet identity independent of YOLO track lifetime.

    - Never changes Phase40 detections, tracker state, boxes, or decisions.
    - Tracks RFID1..6 in a persistent in-memory ledger, created from reads.
    - A missing vision box does not erase the known physical identity.
    - A new YOLO tracker ID can inherit physical ID by a Phase40 bridge,
      a strictly unique short-gap spatial match, or a verified 6-slot fill.
    - The RFID2 read at the TOP zone is authoritative: any conflicting
      tracker-to-RFID link is corrected there (and logged).
    - No hardcoded physical-number offset or assumed starting order.
    """

    def __init__(self, reader=None, results_dir=None, zone_file=None):
        self.reader = reader
        self.results_dir = results_dir or TOP_RFID_OUTPUT_DIR
        self.zone_file = zone_file or TOP_RFID_ZONE_FILE
        self.zone = TOP_RFID_DEFAULT_ZONE
        self.pending = deque()
        self.inside_since = {}
        self.track_to_physical = {}
        self.physical_to_track = {}
        self.physical_records = {}
        self.live_tracks = {}
        self.reconnect_probe = None
        self.read_sequence = deque(maxlen=6)
        self.cycle_order = None
        self.last_read_id = None
        self.editing = False
        self.drag_start = None
        self.drag_preview = None
        self.frame_shape = (1080, 1920)
        self.last_message = 'Learning real pallet numbers from TOP RFID2'
        self._prepare_logs()
        self._load_zone()

    def _prepare_logs(self):
        self.results_dir.mkdir(parents=True, exist_ok=True)
        self.event_log = self.results_dir / ('top_rfid_persistent_' + time.strftime('%Y%m%d_%H%M%S') + '.csv')
        self.log = self.event_log.open('w', newline='', encoding='utf-8')
        self.csv_writer = csv.writer(self.log)
        self.csv_writer.writerow(['time', 'type', 'rfid_pallet', 'track_id', 'detail', 'zone'])
        self.log.flush()
        print(f'[P65 RFID] Log: {self.event_log}')

    def close(self):
        self.log.close()

    def note(self, kind, physical='', track_id='', detail=''):
        self.last_message = f"{kind}: RFID={physical or '-'} P{(track_id if track_id != '' else '?')} {detail}"
        print('[P65 RFID] ' + self.last_message)
        self.csv_writer.writerow([time.strftime('%Y-%m-%d %H:%M:%S'), kind, physical, track_id, detail, self.zone])
        self.log.flush()

    def _load_zone(self):
        if self.zone_file.exists():
            try:
                saved = json.loads(self.zone_file.read_text(encoding='utf-8'))
                candidate = top_rfid_validate_zone(saved.get('box'))
                if candidate is not None:
                    self.zone = candidate
                    print(f'[P65 RFID] Loaded previous TOP RFID zone: {self.zone}')
                    return
            except (OSError, ValueError, TypeError):
                pass
        print(f'[P65 RFID] Top RFID zone unverified: {self.zone}. Press Z and drag to set.')

    def save_zone(self, zone):
        candidate = top_rfid_validate_zone(zone, self.frame_shape[1], self.frame_shape[0])
        if candidate is None:
            self.note('ZONE_INVALID', detail='Rectangle too small or outside frame')
            return
        self.zone = candidate
        self.zone_file.parent.mkdir(parents=True, exist_ok=True)
        self.zone_file.write_text(json.dumps({'box': list(candidate), 'reader': 'RFID2', 'words': [128, 129, 130, 131], 'direction': 'RIGHT_TO_LEFT'}, indent=2),
            encoding='utf-8')
        self.pending.clear()
        self.inside_since.clear()
        self.note('ZONE_SAVED', detail=str(self.zone))

    def begin_edit(self):
        self.editing = not self.editing
        self.drag_start = None
        self.drag_preview = None
        self.note('ZONE_EDIT_ON' if self.editing else 'ZONE_EDIT_OFF')

    def on_mouse(self, event, x, y, flags, userdata):
        if not self.editing:
            return
        if event == cv2.EVENT_LBUTTONDOWN:
            self.drag_start = (x, y)
        elif event == cv2.EVENT_MOUSEMOVE and self.drag_start is not None:
            self.drag_preview = (self.drag_start[0], self.drag_start[1], x, y)
        elif event == cv2.EVENT_LBUTTONUP and self.drag_start is not None:
            x0, y0 = self.drag_start
            self.drag_start = None
            self.drag_preview = None
            self.editing = False
            self.save_zone((min(x0, x), min(y0, y), max(x0, x), max(y0, y)))

    def _ensure_record(self, physical):
        if physical not in self.physical_records:
            self.physical_records[physical] = {'track_id': None,
                'last_track': None,
                'box': None,
                'center': None,
                'velocity_per_sec': (0.0, 0.0),
                't_seen': None,
                'times_read': 0,
                'last_read': None,
                'verified': False}
        return self.physical_records[physical]

    def _learn_physical_order(self, physical):
        if physical == self.last_read_id:
            return
        self.last_read_id = physical
        if self.cycle_order is not None:
            order = self.cycle_order
            if self.read_sequence and physical != order[(order.index(self.read_sequence[-1]) + 1) % 6]:
                self.note('ORDER_CHANGED_OR_MISSED_SCAN', physical, detail='Verify if pallets were manually rearranged')
            self.read_sequence.append(physical)
            return
        if physical in self.read_sequence:
            self.read_sequence.clear()
        self.read_sequence.append(physical)
        if len(self.read_sequence) == 6 and len(set(self.read_sequence)) == 6:
            self.cycle_order = tuple(self.read_sequence)
            self.note('SIX_PALLET_ORDER_LEARNED', detail=str(self.cycle_order))

    def receive_events(self, now):
        if self.reader is not None:
            while True:
                try:
                    event = self.reader.events.get_nowait()
                except queue.Empty:
                    break
                physical = int(event['id'])
                record = self._ensure_record(physical)
                record['times_read'] += 1
                record['last_read'] = event['monotonic']
                self._learn_physical_order(physical)
                self.pending.append(event)
                self.note('READ_TOP_RFID2', physical, detail='raw=' + str(event['raw']))
        while self.pending and now - self.pending[0]['monotonic'] > TOP_RFID_EVENT_MAX_AGE_S:
            event = self.pending.popleft()
            self.note('RFID_EXPIRED_KEEP_MEMORY',
                event['id'],
                detail='No unique vision match. Existing identity saved.')

    def _unlink_track(self, track_id):
        physical = self.track_to_physical.pop(track_id, None)
        if physical is None:
            return
        if self.physical_to_track.get(physical) == track_id:
            self.physical_to_track.pop(physical, None)
        record = self.physical_records.get(physical)
        if record is not None and record['track_id'] == track_id:
            record['track_id'] = None

    def _record_observation(self, physical, track, now):
        record = self._ensure_record(physical)
        box = tuple(track['box'])
        cx = (box[0] + box[2]) / 2.0
        cy = (box[1] + box[3]) / 2.0
        prev_center = record['center']
        prev_time = record['t_seen']
        if prev_center is not None and prev_time is not None:
            dt = now - prev_time
            if 0.03 <= dt <= 1.0:
                inst_vx = (cx - prev_center[0]) / dt
                inst_vy = (cy - prev_center[1]) / dt
                old_vx, old_vy = record['velocity_per_sec']
                record['velocity_per_sec'] = (0.6 * inst_vx + 0.4 * old_vx, 0.6 * inst_vy + 0.4 * old_vy)
        record['track_id'] = track['track_id']
        record['last_track'] = track['track_id']
        record['box'] = box
        record['center'] = (cx, cy)
        record['t_seen'] = now

    # Maintain a one-to-one mapping between physical identity and temporary track ID.
    def _assign(self, physical, track, now, reason, authoritative=False):
        """Exactly one current physical ID per track; RFID beats old associations."""
        physical = int(physical)
        tid = track['track_id']
        previous_for_track = self.track_to_physical.get(tid)
        previous_track_for_physical = self.physical_to_track.get(physical)
        if previous_for_track == physical:
            self._record_observation(physical, track, now)
            if authoritative:
                self.physical_records[physical]['verified'] = True
                self.note('RFID_VERIFIED', physical, tid, 'Same identity as before')
            return
        if previous_for_track is not None:
            if not authoritative:
                return
            self._unlink_track(tid)
            old_record = self._ensure_record(previous_for_track)
            old_record['box'] = None
            old_record['center'] = None
            old_record['t_seen'] = None
            old_record['velocity_per_sec'] = (0.0, 0.0)
        if previous_track_for_physical is not None and previous_track_for_physical != tid:
            self._unlink_track(previous_track_for_physical)
        self.track_to_physical[tid] = physical
        self.physical_to_track[physical] = tid
        self._record_observation(physical, track, now)
        if authoritative:
            self.physical_records[physical]['verified'] = True
        if previous_for_track is not None and previous_for_track != physical:
            self.note('RFID_CORRECTED', physical, tid, f'Old RFID{previous_for_track} detached. {reason}')
        else:
            self.note(reason, physical, tid, 'Prior physical record retained across tracker loss')

    def bridge(self, old_id, new_id):
        """Official Phase40 state-bridge callback; preserve physical RFID ID."""
        physical = self.track_to_physical.get(old_id)
        if physical is None:
            return
        other = self.track_to_physical.get(new_id)
        if other is not None and other != physical:
            self.note('BRIDGE_CONFLICT',
                physical,
                new_id,
                f'P{new_id} already linked to RFID{other}; waiting for reader')
            return
        self._unlink_track(old_id)
        self.track_to_physical[new_id] = physical
        self.physical_to_track[physical] = new_id
        self._ensure_record(physical)['track_id'] = new_id
        self.note('BRIDGE', physical, new_id, f'from P{old_id}')

    def forget_expired(self, existing_track_ids):
        for tid in list(self.track_to_physical):
            if tid not in existing_track_ids:
                physical = self.track_to_physical.get(tid)
                self._unlink_track(tid)
                self.note('TRACK_EXPIRED_ID_SAVED',
                    physical,
                    tid,
                    'RFID pallet remains in memory, awaiting unique rejoin')

    def _reconnect_candidates(self, tracks, now):
        """Find mutually unique, plausible reconnections to a recently lost ID."""
        current_ids = {t['track_id'] for t in tracks}
        unknown_tracks = [t for t in tracks if t['track_id'] not in self.track_to_physical]
        pairs = []
        for physical, record in self.physical_records.items():
            if record['box'] is None or record['center'] is None:
                continue
            if record['track_id'] in current_ids:
                continue
            if record['t_seen'] is None:
                continue
            elapsed = now - record['t_seen']
            if elapsed < 0 or elapsed > RFID_RECOVER_MAX_MISSING_SECONDS:
                continue
            last_box = record['box']
            diagonal = max(1.0, float(np.hypot(last_box[2] - last_box[0], last_box[3] - last_box[1])))
            vx, vy = record['velocity_per_sec']
            cx, cy = record['center']
            forecast_dt = min(elapsed, 0.85)
            pred_x = cx + vx * forecast_dt
            pred_y = cy + vy * forecast_dt
            max_score = 0.6 if elapsed <= 1.5 else 0.4
            for track in unknown_tracks:
                box = track['box']
                if box_size_ratio(last_box, box) < RFID_RECOVER_MIN_SIZE_RATIO:
                    continue
                nx = (box[0] + box[2]) / 2.0
                ny = (box[1] + box[3]) / 2.0
                distance = float(np.hypot(nx - pred_x, ny - pred_y)) / diagonal
                score = distance + (1.0 - box_size_ratio(last_box, box)) * 0.2
                if score <= max_score:
                    pairs.append((score, physical, track))
        return pairs

    def _reconnect_from_geometry(self, tracks, now):
        pairs = self._reconnect_candidates(tracks, now)
        if not pairs:
            return
        pairs.sort(key=lambda item: item[0])
        for score, physical, track in pairs:
            tid = track['track_id']
            if tid in self.track_to_physical:
                continue
            old_tid = self.physical_to_track.get(physical)
            if old_tid is not None and old_tid in self.live_tracks:
                continue
            rivals = [p[0] for p in pairs if (p[1] == physical or p[2]['track_id'] == tid) and (not (p[1] == physical and p[2]['track_id'] == tid))]
            if rivals and min(rivals) - score < RFID_RECOVER_UNIQUE_SCORE_MARGIN:
                continue
            self._assign(physical, track, now, 'REJOIN_UNIQUE_GEOMETRY')

    def _six_pallet_recovery(self, tracks, now):
        """When 6 real RFID IDs are known and 5 are anchored, fill 1 missing ID.

        Uses no fixed RFID number offset. Waits for four consecutive frames
        with exactly six nonduplicate confirmed tracks, five linked numbers,
        and exactly one unlinked track / one missing identity.
        """
        if self.cycle_order is None or len(tracks) != 6:
            self.reconnect_probe = None
            return
        confirmed = {t['track_id'] for t in tracks}
        matched = {tid: physical for tid, physical in self.track_to_physical.items() if tid in confirmed}
        if len(matched) != 5 or len(set(matched.values())) != 5:
            self.reconnect_probe = None
            return
        missing_ids = set(self.cycle_order) - set(matched.values())
        unknown = [t for t in tracks if t['track_id'] not in matched]
        if len(missing_ids) != 1 or len(unknown) != 1:
            self.reconnect_probe = None
            return
        physical = next(iter(missing_ids))
        track = unknown[0]
        probe = (physical, track['track_id'])
        if self.reconnect_probe is None or self.reconnect_probe[:2] != probe:
            self.reconnect_probe = (physical, track['track_id'], 1)
            return
        count = self.reconnect_probe[2] + 1
        if count < RFID_SIX_VISIBLE_CONFIRM_FRAMES:
            self.reconnect_probe = (physical, track['track_id'], count)
            return
        self.reconnect_probe = None
        self._assign(physical, track, now, 'SIX_OF_SIX_RECOVERY_UNVERIFIED')

    def update(self, tracks, now):
        """Accepts original Phase40 confirmed tracks; never changes them."""
        current_ids = {t['track_id'] for t in tracks}
        self.live_tracks = {t['track_id']: t for t in tracks}
        self.receive_events(now)
        for track in tracks:
            physical = self.track_to_physical.get(track['track_id'])
            if physical is not None:
                self._record_observation(physical, track, now)
        self._reconnect_from_geometry(tracks, now)
        in_zone = []
        for track in tracks:
            tid = track['track_id']
            x1, y1, x2, y2 = track['box']
            cx, cy = ((x1 + x2) / 2.0, (y1 + y2) / 2.0)
            if self.zone[0] <= cx <= self.zone[2] and self.zone[1] <= cy <= self.zone[3] and (float(track.get('velocity_x',
                0)) <= TOP_RFID_DIRECTION_EPS):
                in_zone.append(track)
                self.inside_since.setdefault(tid, now)
        active_in_zone = {t['track_id'] for t in in_zone}
        for tid in list(self.inside_since):
            if tid not in active_in_zone:
                self.inside_since.pop(tid, None)
        if len(self.pending) == 1 and len(in_zone) == 1:
            event = self.pending[0]
            candidate = in_zone[0]
            tid = candidate['track_id']
            center_enter = self.inside_since.get(tid, now)
            event_time = event['monotonic']
            if center_enter >= event_time - TOP_RFID_CENTER_PRE_EVENT_S and center_enter <= event_time + TOP_RFID_EVENT_MAX_AGE_S:
                self.pending.popleft()
                self._assign(event['id'], candidate, now, 'RFID_TOP_REASSIGN_OR_MAP', authoritative=True)
        if not self.pending:
            self._six_pallet_recovery(tracks, now)
        else:
            self.reconnect_probe = None

    def reset_identity(self):
        """Manual arrangement changed? M clears ONLY RFID memory; not Phase40."""
        self.pending.clear()
        self.inside_since.clear()
        self.track_to_physical.clear()
        self.physical_to_track.clear()
        self.physical_records.clear()
        self.read_sequence.clear()
        self.last_read_id = None
        self.cycle_order = None
        self.reconnect_probe = None
        self.note('RFID_MANUAL_RESET', detail='RFID memory reset. Phase40 untouched.')

    def draw_zone(self, image):
        self.frame_shape = image.shape[:2]
        box = self.drag_preview if self.drag_preview is not None else self.zone
        x1, y1, x2, y2 = [int(v) for v in box]
        cv2.rectangle(image, (min(x1, x2), min(y1, y2)), (max(x1, x2), max(y1, y2)), TOP_RFID_COLOR, 2)
        caption = 'DRAG TO SET TOP RFID2 ZONE' if self.editing else 'TOP RFID2 ZONE | Z=calibrate | M=reset RFID only'
        cv2.putText(image,
            caption,
            (max(0, min(x1, x2)), max(20, min(y1, y2) - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.54,
            TOP_RFID_COLOR,
            2)

    def draw_identity(self, image, track_id, box):
        physical = self.track_to_physical.get(track_id)
        if physical is None:
            return
        x1, y1, x2, y2 = [int(v) for v in box]
        cv2.putText(image,
            f'RFID PALLET {physical}',
            (x1, min(image.shape[0] - 10, y2 + 24)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.66,
            TOP_RFID_COLOR,
            2)

    def draw_status(self, image):
        status = self.reader.status if self.reader is not None else 'SIMULATED'
        saved = sorted(self.physical_records)
        confirmed = sorted(set(self.track_to_physical.values()))
        missing = [i for i in saved if i not in confirmed]
        cv2.putText(image,
            f'TOP RFID2: {status} | SAVED {saved} | LINKED {confirmed}',
            (24, image.shape[0] - 70),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            TOP_RFID_COLOR,
            2)
        cv2.putText(image,
            f'IDENTITY KEPT WHEN BOX VANISHES | UNLINKED {missing}',
            (24, image.shape[0] - 43),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            TOP_RFID_COLOR,
            2)
        cv2.putText(image,
            self.last_message[:104],
            (24, image.shape[0] - 17),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            TOP_RFID_COLOR,
            2)

# Offline tests for RFID identity persistence.
def phase65_self_test():
    """Synthetic identity persistence tests (no camera/PLC/motor required)."""
    import tempfile
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        fusion = TopRFIDAssociation(results_dir=root / 'logs', zone_file=root / 'zone.json')
        now = time.monotonic()

        def track(tid, cx=1150, cy=620, vx=-2.0):
            return {'track_id': tid,
                'box': (cx - 50, cy - 40, cx + 50, cy + 40),
                'velocity_x': vx,
                'velocity_y': 0.0,
                'confidence': 0.9}

        def event(pid, t):
            return {'id': pid, 'monotonic': t, 'wall': 'now', 'raw': tuple()}
        fusion.pending.append(event(3, now))
        fusion.update([track(7), track(8, 1170)], now + 0.05)
        assert not fusion.track_to_physical
        fusion.update([track(7)], now + 0.1)
        assert fusion.track_to_physical[7] == 3
        fusion.update([], now + 3.0)
        fusion.forget_expired(set())
        assert fusion.physical_records[3]['track_id'] is None
        assert 3 in fusion.physical_records
        fusion.update([track(25, 1149)], now + 3.1)
        assert fusion.track_to_physical.get(25) == 3
        fusion_early = TopRFIDAssociation(results_dir=root / 'logs_early', zone_file=root / 'zone_early.json')
        fusion_early._assign(2, track(70, 1150), now, 'TEST')
        fusion_early.update([], now + 0.25)
        fusion_early.update([track(71, 1152)], now + 0.5)
        assert fusion_early.track_to_physical.get(71) == 2
        assert 70 not in fusion_early.track_to_physical
        fusion_early.close()
        fusion.pending.append(event(4, now + 3.2))
        fusion.update([track(25, 1150)], now + 3.25)
        assert fusion.track_to_physical[25] == 4
        assert fusion.physical_records[3]['track_id'] is None
        assert fusion.physical_records[3]['box'] is None
        assert 3 in fusion.physical_records
        fusion.bridge(25, 26)
        assert fusion.track_to_physical.get(26) == 4
        assert 25 not in fusion.track_to_physical
        fusion2 = TopRFIDAssociation(results_dir=root / 'logs2', zone_file=root / 'zone2.json')
        for pid in [2, 3, 4, 1, 5, 6]:
            fusion2._learn_physical_order(pid)
        assert fusion2.cycle_order == (2, 3, 4, 1, 5, 6)
        for pid in range(1, 7):
            fusion2._ensure_record(pid)
        tracks = [track(i, 100 + i * 150) for i in range(1, 7)]
        for i, pid in enumerate([2, 3, 4, 1, 5], start=1):
            fusion2._assign(pid, tracks[i - 1], now, 'TEST')
        for i in range(RFID_SIX_VISIBLE_CONFIRM_FRAMES):
            fusion2._six_pallet_recovery(tracks, now + 0.1 * i)
        assert fusion2.track_to_physical.get(6) == 6
        fusion2.close()
        fusion.close()
    print('PHASE 65 SELF TEST PASSED: persistence, rejoin, correction, order')
# 24 | Second RFID reader: independent zone and timing
BOTTOM_RFID_WORDS = [f'IO_Link_Master_ST1_to_ST4:I1.Data[{i}]' for i in range(96, 100)]
BOTTOM_RFID_ZONE_FILE = SYSTEM_ROOT / 'CONFIG' / '70_bottom_rfid1_zone.json'
BOTTOM_RFID_EVENT_MAX_AGE_S = 3.0
BOTTOM_RFID_CENTER_PRE_EVENT_S = 0.75
BOTTOM_RFID_START_ZONE = (745, 770, 985, 1030)
BOTTOM_RFID_COLOR = (255, 0, 255)
BOTTOM_RFID_MATCH_FRESH_S = 2.5
BOTTOM_RFID_ENTER_BEFORE_EVENT_S = 4.0
BOTTOM_RFID_ENTER_AFTER_EVENT_S = 1.5
BOTTOM_RFID_MIN_PALLET_OVERLAP = 0.25

# 25 | Poll both RFID readers on one background read-only PLC connection
class DualRFIDReadOnly:
    """Poll the two stations through ONE read-only PLC connection.

    A known tag is emitted only when its reader changes to that tag. It must
    leave the field (all four words zero) before the same tag is emitted again.
    A mapped tuple that stays in the field never causes repeated events.
    Each reader has its own previous-ID state and event queue.
    """

    def __init__(self):
        self.events = queue.Queue(maxsize=64)
        self.bottom_events = queue.Queue(maxsize=64)
        self.stop = threading.Event()
        self.thread = None
        self.status = 'STARTING'
        self.top_status = 'STARTING'
        self.bottom_status = 'STARTING'
        self.read_mode = 'TWO_BATCH4'
        self.previous = {'TOP_RFID2': None, 'BOTTOM_RFID1': None}
        self.unknown_seen = {'TOP_RFID2': None, 'BOTTOM_RFID1': None}
        self.last_raw = {'TOP_RFID2': None, 'BOTTOM_RFID1': None}
        self.last_tag = {'TOP_RFID2': None, 'BOTTOM_RFID1': None}
        self.last_sample = {}
        self.last_scan = {}
        self.read_counts = {'TOP_RFID2': 0, 'BOTTOM_RFID1': 0}
        self.last_read_error_time = {}
        self.bottom_seen_pallets = set()
        self.bottom_cycle_index = 0

    def start(self):
        if self.thread is not None:
            return
        self.thread = threading.Thread(target=self._poll, daemon=True)
        self.thread.start()

    def close(self):
        self.stop.set()
        if self.thread is not None:
            self.thread.join(timeout=2.5)

    @staticmethod
    def _decode(replies, size):
        if not isinstance(replies, (list, tuple)) or len(replies) != size:
            raise ValueError('PLC batch response length is not correct')
        values = []
        for reply in replies:
            if getattr(reply, 'Status', None) != 'Success':
                raise ValueError('PLC tag read failed: ' + str(getattr(reply, 'Status', None)))
            if getattr(reply, 'Value', None) is None:
                raise ValueError('PLC tag read returned None')
            values.append(int(reply.Value))
        return values

    # Read four data words per reader and decode the PLC response.
    def _read_both(self, comm):
        results = {}
        stations = (('TOP_RFID2', TOP_RFID_WORDS), ('BOTTOM_RFID1', BOTTOM_RFID_WORDS))
        for station, tags in stations:
            try:
                results[station] = tuple(self._decode(comm.Read(tags), 4))
                if station == 'TOP_RFID2':
                    self.top_status = 'ONLINE'
                else:
                    self.bottom_status = 'ONLINE'
            except Exception as exc:
                results[station] = None
                if station == 'TOP_RFID2':
                    self.top_status = 'READ ERROR'
                else:
                    self.bottom_status = 'READ ERROR'
                now = time.monotonic()
                if now - self.last_read_error_time.get(station, 0.0) > 5.0:
                    print(f'[PHASE69 RFID] {station} read error: {exc}')
                    self.last_read_error_time[station] = now
        if all((value is None for value in results.values())):
            raise RuntimeError('Both RFID reader input groups failed')
        return results

    # Recognize arrivals and suppress repeated readings while a tag remains in the field.
    def _accept_raw(self, station, raw, started, ended):
        if raw is None:
            return
        original_raw = raw
        if station == 'BOTTOM_RFID1':
            raw = tuple((value - 65536 if 32768 <= value <= 65535 else value for value in raw))
            if raw != original_raw:
                print(f'[BOTTOM RFID1] normalized PLC words {original_raw} -> {raw}')
        old_raw = self.last_raw[station]
        self.last_raw[station] = raw
        self.last_sample[station] = ended
        if raw != old_raw:
            detected_number = RFID_PHYSICAL_MAP.get(raw)
            label = 'NO_TAG' if raw == RFID_NONE else f'PALLET {detected_number}' if detected_number is not None else 'UNKNOWN RAW (NO MAP)'
            print(f'[PHASE69 RFID] {station}: {label}; raw={raw}')
        if raw == RFID_NONE:
            self.previous[station] = None
            self.unknown_seen[station] = None
            return
        physical = RFID_PHYSICAL_MAP.get(raw)
        if physical is None:
            if self.unknown_seen[station] != raw:
                print(f'[DUAL RFID] {station} UNKNOWN RAW {raw} - no mapping')
                self.unknown_seen[station] = raw
            return
        self.unknown_seen[station] = None
        if self.previous[station] == physical:
            return
        self.previous[station] = physical
        self.last_tag[station] = physical
        self.last_scan[station] = ended
        self.read_counts[station] += 1
        if station == 'BOTTOM_RFID1':
            if physical in self.bottom_seen_pallets:
                self.bottom_cycle_index += 1
                print('\n' + '-' * 78, flush=True)
                print(f'[BOTTOM RFID1 REPEAT #{self.bottom_cycle_index}] PALLET {physical} seen again: new pass / cycle boundary',
                    flush=True)
                print('-' * 78 + '\n', flush=True)
            else:
                self.bottom_seen_pallets.add(physical)
                print(f'[BOTTOM RFID1 FIRST PASS] PALLET {physical}', flush=True)
        target = self.events if station == 'TOP_RFID2' else self.bottom_events
        try:
            target.put_nowait({'id': physical,
                'monotonic': (started + ended) / 2.0,
                'wall': time.strftime('%Y-%m-%d %H:%M:%S'),
                'raw': raw,
                'station': station})
        except queue.Full:
            print(f'[DUAL RFID] {station} event queue full; event dropped')

    # Poll independently of the camera so a slow frame does not block RFID acquisition.
    def _poll(self):
        try:
            from pylogix import PLC
        except ImportError:
            self.status = 'PYLOGIX MISSING'
            self.top_status = self.bottom_status = self.status
            print('[DUAL RFID] Missing pylogix; vision may continue without RFID')
            return
        last_error_print = 0.0
        while not self.stop.is_set():
            try:
                with PLC() as comm:
                    comm.IPAddress = TOP_RFID_PLC_IP
                    comm.SocketTimeout = 2
                    while not self.stop.is_set():
                        t0 = time.monotonic()
                        raw_by_station = self._read_both(comm)
                        t1 = time.monotonic()
                        self.status = 'ONLINE' if any((x is not None for x in raw_by_station.values())) else 'READ ERROR'
                        for station, raw in raw_by_station.items():
                            self._accept_raw(station, raw, t0, t1)
                        self.stop.wait(TOP_RFID_POLL_DELAY_S)
            except Exception as exc:
                self.status = 'PLC READ ERROR'
                self.top_status = self.bottom_status = 'READ ERROR'
                if time.monotonic() - last_error_print > 8.0:
                    print('[DUAL RFID] PLC connection/read error:', exc)
                    last_error_print = time.monotonic()
                self.stop.wait(0.8)

# 26 | Fuse events from both calibrated RFID zones into one identity ledger
class DualRFIDAssociation(TopRFIDAssociation):
    """One shared physical-ID ledger, two independent authoritative readers.

    TOP remains the original Phase65 association. BOTTOM has its own separately
    calibrated camera zone and independently pending read events. Both call the
    SAME _assign method, so a second read verifies an existing physical ID
    instead of remapping it. A genuinely mismatched physical ID corrects it.
    """

    def __init__(self, reader=None, results_dir=None, zone_file=None, bottom_zone_file=None):
        super().__init__(reader=reader, results_dir=results_dir, zone_file=zone_file)
        self.bottom_zone_file = bottom_zone_file or BOTTOM_RFID_ZONE_FILE
        self.bottom_zone = BOTTOM_RFID_START_ZONE
        self.bottom_pending = deque()
        self.bottom_inside_since = {}
        self.bottom_editing = False
        self.bottom_drag_start = None
        self.bottom_drag_preview = None
        self.bottom_message = 'BOTTOM zone moved LOWER; press B to draw it precisely'
        self.bottom_candidate_count = 0
        self.bottom_match_reason = 'Awaiting BOTTOM RFID1 read and pallet overlap'
        self.bottom_last_diag = 0.0
        self.bottom_last_scan = None
        self._load_bottom_zone()

    def _load_bottom_zone(self):
        if self.bottom_zone_file.exists():
            try:
                data = json.loads(self.bottom_zone_file.read_text(encoding='utf-8'))
                candidate = top_rfid_validate_zone(data.get('box'))
                if candidate is not None and (not self._overlap_zones(candidate, self.zone)):
                    self.bottom_zone = candidate
                    self.bottom_message = 'BOTTOM RFID1 saved zone loaded'
                    print('[PHASE69 RFID] Loaded BOTTOM zone:', self.bottom_zone)
                    return
            except (OSError, ValueError, TypeError):
                pass
        if self._overlap_zones(self.bottom_zone, self.zone):
            self.bottom_zone = None
            print('[PHASE69 RFID] Bottom zone overlaps TOP. Press B and draw bottom zone.')
        else:
            print('[PHASE69 RFID] Provisional BOTTOM RFID1 box:', self.bottom_zone)
            print('[PHASE69 RFID] Press B and drag the BOTTOM zone around the reader.')

    @staticmethod
    def _overlap_zones(a, b):
        if a is None or b is None:
            return False
        return max(a[0], b[0]) < min(a[2], b[2]) and max(a[1], b[1]) < min(a[3], b[3])

    def save_zone(self, zone):
        candidate = top_rfid_validate_zone(zone, self.frame_shape[1], self.frame_shape[0])
        if candidate is not None and self.bottom_zone is not None:
            if self._overlap_zones(candidate, self.bottom_zone):
                self.note('TOP_ZONE_OVERLAPS_BOTTOM', detail='Use two separate regions')
                return
        super().save_zone(zone)

    def save_bottom_zone(self, zone):
        candidate = top_rfid_validate_zone(zone, self.frame_shape[1], self.frame_shape[0])
        if candidate is None or self._overlap_zones(candidate, self.zone):
            self.note('BOTTOM_ZONE_INVALID', detail='Invalid or overlaps TOP region')
            return
        self.bottom_zone = candidate
        self.bottom_zone_file.parent.mkdir(parents=True, exist_ok=True)
        self.bottom_zone_file.write_text(json.dumps({'box': list(candidate), 'reader': 'RFID1', 'location': 'BOTTOM', 'words': [96, 97, 98, 99], 'direction': 'ANY (RFID2 mapping does not enforce bottom vx)'}, indent=2),
            encoding='utf-8')
        self.bottom_pending.clear()
        self.bottom_inside_since.clear()
        self.bottom_candidate_count = 0
        self.bottom_match_reason = 'Zone saved. Await new physical RFID scan.'
        self.bottom_message = 'BOTTOM RFID1 zone calibrated'
        self.note('BOTTOM_ZONE_SAVED', detail=str(candidate))

    def begin_edit(self):
        self.bottom_editing = False
        self.bottom_drag_start = None
        self.bottom_drag_preview = None
        super().begin_edit()

    def begin_bottom_edit(self):
        self.editing = False
        self.drag_start = None
        self.drag_preview = None
        self.bottom_editing = not self.bottom_editing
        self.bottom_drag_start = None
        self.bottom_drag_preview = None
        self.note('BOTTOM_ZONE_EDIT_ON' if self.bottom_editing else 'BOTTOM_ZONE_EDIT_OFF')

    def on_mouse_dual(self, event, x, y, flags, userdata):
        if self.bottom_editing:
            if event == cv2.EVENT_LBUTTONDOWN:
                self.bottom_drag_start = (x, y)
            elif event == cv2.EVENT_MOUSEMOVE and self.bottom_drag_start is not None:
                self.bottom_drag_preview = (self.bottom_drag_start[0], self.bottom_drag_start[1], x, y)
            elif event == cv2.EVENT_LBUTTONUP and self.bottom_drag_start is not None:
                x0, y0 = self.bottom_drag_start
                self.bottom_drag_start = None
                self.bottom_drag_preview = None
                self.bottom_editing = False
                self.save_bottom_zone((min(x0, x), min(y0, y), max(x0, x), max(y0, y)))
            return
        super().on_mouse(event, x, y, flags, userdata)

    def _assign(self, physical, track, now, reason, authoritative=False):
        tid = track['track_id']
        if self.track_to_physical.get(tid) == int(physical):
            self._record_observation(int(physical), track, now)
            if authoritative:
                self._ensure_record(int(physical))['verified'] = True
            return
        super()._assign(physical, track, now, reason, authoritative=authoritative)

    def _receive_bottom_events(self, now):
        if self.reader is not None:
            while True:
                try:
                    event = self.reader.bottom_events.get_nowait()
                except queue.Empty:
                    break
                physical = int(event['id'])
                record = self._ensure_record(physical)
                record['times_read'] += 1
                record['last_read'] = event['monotonic']
                self.bottom_pending.append(event)
                self.note('READ_BOTTOM_RFID1', physical, detail='raw=' + str(event['raw']))
        while self.bottom_pending and now - self.bottom_pending[0]['monotonic'] > BOTTOM_RFID_EVENT_MAX_AGE_S:
            old = self.bottom_pending.popleft()
            self.note('BOTTOM_READ_EXPIRED', old['id'], detail='No unique in-zone visual track; identity retained')

    def _bottom_box_overlap(self, box):
        """How much of a pallet bbox touches the bottom mapping zone (0..1)."""
        if self.bottom_zone is None:
            return 0.0
        x1, y1, x2, y2 = map(float, box)
        zx1, zy1, zx2, zy2 = map(float, self.bottom_zone)
        area = max(1.0, (x2 - x1) * (y2 - y1))
        ix = max(0.0, min(x2, zx2) - max(x1, zx1))
        iy = max(0.0, min(y2, zy2) - max(y1, zy1))
        return ix * iy / area

    # Resolve bottom-reader arrivals against its separately calibrated camera zone.
    def update_bottom(self, tracks, now):
        """Associate ONLY a fresh RFID1 tag with exactly one overlapping pallet.

        The old rule demanded that the pallet CENTER be inside the rectangle.
        With a physically short or too-high ROI, that prevented association
        even when the actual pallet was partly inside the purple zone.
        """
        self._receive_bottom_events(now)
        if self.bottom_zone is None:
            self.bottom_candidate_count = 0
            self.bottom_match_reason = 'NO BOTTOM ZONE: press B and drag'
            return
        candidates = []
        for track in tracks:
            tid = track['track_id']
            x1, y1, x2, y2 = track['box']
            cx, cy = ((x1 + x2) / 2.0, (y1 + y2) / 2.0)
            zx1, zy1, zx2, zy2 = self.bottom_zone
            center_inside = zx1 <= cx <= zx2 and zy1 <= cy <= zy2
            overlap = self._bottom_box_overlap(track['box'])
            if center_inside or overlap >= BOTTOM_RFID_MIN_PALLET_OVERLAP:
                candidates.append(track)
                self.bottom_inside_since.setdefault(tid, now)
        active = {track['track_id'] for track in candidates}
        for tid in list(self.bottom_inside_since):
            if tid not in active:
                self.bottom_inside_since.pop(tid, None)
        self.bottom_candidate_count = len(candidates)
        if not self.bottom_pending:
            self.bottom_match_reason = f'ROI PALLETS={len(candidates)}; WAITING FOR RFID1 TAG'
            return
        event = self.bottom_pending[0]
        event_time = event['monotonic']
        event_age = now - event_time
        self.bottom_last_scan = event['id']
        if len(self.bottom_pending) != 1:
            self.bottom_match_reason = f'{len(self.bottom_pending)} RFID1 EVENTS; WAIT FOR UNAMBIGUOUS SCAN'
            return
        if len(candidates) != 1:
            self.bottom_match_reason = f"TAG {event['id']} NOT MAPPED: ROI PALLETS={len(candidates)} (needs exactly 1)"
        elif not 0 <= event_age <= BOTTOM_RFID_MATCH_FRESH_S:
            self.bottom_match_reason = f"TAG {event['id']} STALE ({event_age:.1f}s)"
        else:
            candidate = candidates[0]
            tid = candidate['track_id']
            entered = self.bottom_inside_since.get(tid, now)
            if entered > event_time + BOTTOM_RFID_ENTER_AFTER_EVENT_S:
                self.bottom_match_reason = f"TAG {event['id']} NOT MAPPED: P{tid} ARRIVED TOO LATE"
            else:
                before = self.track_to_physical.get(tid)
                self.bottom_pending.popleft()
                self._assign(event['id'], candidate, now, 'RFID_BOTTOM_MAP_OR_CORRECT', authoritative=True)
                self.bottom_match_reason = f"BOTTOM MAPPED TAG {event['id']} -> P{tid} ({('SAME' if before == event['id'] else 'NEW/CORRECTED')})"
                print('[BOTTOM RFID1]',
                    self.bottom_match_reason,
                    'zone=',
                    self.bottom_zone,
                    'overlap=',
                    round(self._bottom_box_overlap(candidate['box']), 2))
                return
        if now - self.bottom_last_diag > 2.0:
            print('[BOTTOM RFID1]', self.bottom_match_reason, 'zone=', self.bottom_zone)
            self.bottom_last_diag = now

    def reset_identity(self):
        super().reset_identity()
        self.bottom_pending.clear()
        self.bottom_inside_since.clear()
        self.bottom_message = 'Identity memory reset for both readers'
        self.bottom_match_reason = 'RFID IDs reset; waiting for next scan'

    def draw_bottom_zone(self, image):
        self.frame_shape = image.shape[:2]
        zone = self.bottom_drag_preview or self.bottom_zone
        if zone is None:
            cv2.putText(image,
                'BOTTOM RFID1 ZONE NOT SET: B=calibrate',
                (24, max(28, image.shape[0] - 110)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.58,
                BOTTOM_RFID_COLOR,
                2)
            return
        x1, y1, x2, y2 = map(int, zone)
        cv2.rectangle(image, (min(x1, x2), min(y1, y2)), (max(x1, x2), max(y1, y2)), BOTTOM_RFID_COLOR, 3)
        label = 'DRAG BOTTOM RFID1 ZONE' if self.bottom_editing else f'BOTTOM RFID1 | B=calibrate | ROI={self.bottom_candidate_count}'
        cv2.putText(image,
            label,
            (max(0, min(x1, x2)), max(20, min(y1, y2) - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.54,
            BOTTOM_RFID_COLOR,
            2)

    def draw_identity(self, image, track_id, box):
        return

    def draw_status(self, image):
        reader = self.reader
        if reader is None:
            top_status, bottom_status = ('NO READER', 'NO READER')
        else:
            top_status = reader.top_status
            bottom_status = reader.bottom_status

        def tag_name(station):
            if reader is None:
                return '?'
            raw = reader.last_raw[station]
            if raw is None:
                return 'NO PLC DATA'
            if raw == RFID_NONE:
                return 'NO TAG'
            number = RFID_PHYSICAL_MAP.get(raw)
            if number is None:
                return 'UNKNOWN TAG'
            return f'PALLET {number}'
        lines = [f"TOP RFID2 [128-131] {top_status}: {tag_name('TOP_RFID2')}",
            f"BOTTOM RFID1 [96-99] {bottom_status}: {tag_name('BOTTOM_RFID1')} raw={(str(reader.last_raw.get('BOTTOM_RFID1')) if reader else '-')}",
            f'BOTTOM MATCH: {self.bottom_match_reason[:110]} | queued={len(self.bottom_pending)} | Z=top B=bottom M=reset Q=quit']
        for n, line in enumerate(lines):
            cv2.putText(image,
                line,
                (24, image.shape[0] - 83 + 27 * n),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                BOTTOM_RFID_COLOR,
                2)

# 27 | RFID diagnostics and offline regression tests
def dual_rfid_reader_check():
    """Read-only, camera-free field verification. Ctrl+C to stop."""
    print('PHASE70 STANDALONE DUAL RFID READER CHECK - PLC READ ONLY')
    print('Latest observed physical layout: TOP=RFID2[128..131], BOTTOM=RFID1[96..99]')
    print('Historical scripts sometimes reversed station labels.')
    print('Pass a known numbered pallet at EACH reader to verify physical positions.')
    print('Ctrl+C to stop. No PLC writes, no camera, no piston control.')
    reader = DualRFIDReadOnly()
    reader.start()
    seen = {'TOP_RFID2': set(), 'BOTTOM_RFID1': set()}
    try:
        while True:
            for station, q in (('TOP_RFID2', reader.events), ('BOTTOM_RFID1', reader.bottom_events)):
                while True:
                    try:
                        event = q.get_nowait()
                    except queue.Empty:
                        break
                    seen[station].add(event['id'])
                    print(f"{station}: PALLET {event['id']} | raw={event['raw']}")
            time.sleep(0.06)
    except KeyboardInterrupt:
        pass
    finally:
        reader.close()
        print('READ-ONLY CHECK SUMMARY')
        for station in seen:
            print(station, 'seen:', sorted(seen[station]), 'missing:', sorted(set(range(1, 7)) - seen[station]))

def dual_rfid_self_test():
    """Offline unit tests. No camera, no PLC, no motor or piston calls."""
    import tempfile
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        fusion = DualRFIDAssociation(results_dir=root / 'logs',
            zone_file=root / 'top.json',
            bottom_zone_file=root / 'bottom.json')
        fusion.bottom_zone = (200, 500, 400, 800)
        now = time.monotonic()

        def track(tid, cx=300, cy=620, vx=2.0):
            return {'track_id': tid,
                'box': (cx - 40, cy - 40, cx + 40, cy + 40),
                'velocity_x': vx,
                'velocity_y': 0.0,
                'confidence': 0.9}

        def event(pid, when):
            return {'id': pid, 'monotonic': when, 'wall': 'test', 'raw': tuple(), 'station': 'BOTTOM_RFID1'}
        fusion.bottom_pending.append(event(1, now))
        fusion.update([track(7)], now + 0.05)
        fusion.update_bottom([track(7)], now + 0.05)
        assert fusion.track_to_physical.get(7) == 1
        saved_links = dict(fusion.track_to_physical)
        before_msg = fusion.last_message
        fusion.bottom_pending.append(event(1, now + 0.15))
        fusion.update_bottom([track(7)], now + 0.17)
        assert fusion.track_to_physical == saved_links
        assert fusion.last_message == before_msg
        fusion.bottom_pending.append(event(2, now + 0.3))
        fusion.update_bottom([track(7)], now + 0.32)
        assert fusion.track_to_physical.get(7) == 2
        assert fusion.physical_records[1]['track_id'] is None
        fusion.bottom_pending.append(event(3, now + 0.4))
        fusion.update_bottom([track(7), track(8, 320)], now + 0.45)
        assert fusion.track_to_physical.get(7) == 2
        assert 8 not in fusion.track_to_physical
        assert len(fusion.bottom_pending) == 1
        top_track = track(30, 1150, 620, -2.0)
        fusion._assign(4, top_track, now + 0.6, 'TOP_TEST', authoritative=True)
        original_links = dict(fusion.track_to_physical)
        fusion._assign(4, top_track, now + 0.65, 'TOP_TEST', authoritative=True)
        assert original_links == fusion.track_to_physical
        reader = DualRFIDReadOnly()
        reader._accept_raw('TOP_RFID2', RFID_NONE, now, now + 0.01)
        reader._accept_raw('BOTTOM_RFID1', RFID_NONE, now, now + 0.01)
        known = next(iter(RFID_PHYSICAL_MAP))
        reader._accept_raw('BOTTOM_RFID1', known, now + 0.1, now + 0.11)
        reader._accept_raw('BOTTOM_RFID1', known, now + 0.2, now + 0.21)
        assert reader.bottom_events.qsize() == 1
        reader._accept_raw('BOTTOM_RFID1', RFID_NONE, now + 0.3, now + 0.31)
        reader._accept_raw('BOTTOM_RFID1', known, now + 0.4, now + 0.41)
        assert reader.bottom_events.qsize() == 2
        assert reader.events.empty()
        fusion.close()
    print('DUAL RFID SELF TEST PASSED: mapping, verification, correction, ambiguity, TOP/BOTTOM independence, event deduplication')

def phase69_self_test():
    """Bottom start box, negative velocity, dual read and redraw smoke checks."""
    import tempfile
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        fusion = DualRFIDAssociation(results_dir=root / 'logs',
            zone_file=root / 'top.json',
            bottom_zone_file=root / 'bottom.json')
        try:
            assert fusion.bottom_zone == BOTTOM_RFID_START_ZONE
            assert not fusion._overlap_zones(fusion.bottom_zone, fusion.zone)
            now = time.monotonic()

            def track(tid, cx, cy, vx):
                return {'track_id': tid,
                    'box': (cx - 35, cy - 30, cx + 35, cy + 30),
                    'velocity_x': vx,
                    'velocity_y': 0.0,
                    'confidence': 0.9}

            def event(pid, timestamp):
                return {'id': pid,
                    'monotonic': timestamp,
                    'wall': 'test',
                    'raw': (1, 2, 3, 4),
                    'station': 'BOTTOM_RFID1'}
            bottom = track(901, 850, 760, -3.0)
            fusion.bottom_pending.append(event(3, now))
            fusion.update_bottom([bottom], now + 0.05)
            assert fusion.track_to_physical[901] == 3
            fusion.bottom_pending.append(event(3, now + 0.1))
            fusion.update_bottom([bottom], now + 0.12)
            assert fusion.track_to_physical[901] == 3
            fusion.bottom_pending.append(event(5, now + 0.2))
            fusion.update_bottom([bottom], now + 0.22)
            assert fusion.track_to_physical[901] == 5
            fusion.bottom_pending.append(event(4, now + 0.3))
            fusion.update_bottom([bottom, track(902, 870, 760, -2.0)], now + 0.35)
            assert fusion.track_to_physical[901] == 5
            assert 902 not in fusion.track_to_physical
            top = track(990, 1150, 630, -1.5)
            fusion._assign(2, top, now + 0.4, 'TOP_TEST', authoritative=True)
            assert fusion.track_to_physical[990] == 2
            fusion.save_bottom_zone((760, 690, 950, 855))
            assert (root / 'bottom.json').exists()
            assert not (root / 'top.json').exists()

            class Result:

                def __init__(self, value):
                    self.Status, self.Value = ('Success', value)

            class FakePLC:

                def __init__(self):
                    self.calls = []

                def Read(self, tags):
                    self.calls.append(list(tags))
                    return [Result(0) for _ in tags]
            fake = FakePLC()
            reader = DualRFIDReadOnly()
            got = reader._read_both(fake)
            assert fake.calls == [TOP_RFID_WORDS, BOTTOM_RFID_WORDS]
            assert got['TOP_RFID2'] == RFID_NONE
            assert got['BOTTOM_RFID1'] == RFID_NONE
            import numpy as np
            frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
            fusion.draw_zone(frame)
            fusion.draw_bottom_zone(frame)
            assert tuple(frame[535, 1050]) == TOP_RFID_COLOR
            assert tuple(frame[690, 760]) == BOTTOM_RFID_COLOR
        finally:
            fusion.close()
    print('PHASE 69 SELF TEST PASSED: two boxes, leftward bottom pallet, verify/correct, separate PLC reads, safe ambiguity')

def phase70_self_test():
    """BOTTOM ROI / read normalization / no guessing. No real PLC or camera."""
    import tempfile
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        fusion = DualRFIDAssociation(results_dir=root / 'log',
            zone_file=root / 'top.json',
            bottom_zone_file=root / 'bottom.json')
        try:
            assert fusion.bottom_zone == (745, 770, 985, 1030)
            assert not fusion._overlap_zones(fusion.bottom_zone, fusion.zone)
            now = time.monotonic()

            def track(tid, box):
                return {'track_id': tid, 'box': box, 'velocity_x': -2.0, 'velocity_y': 0.0, 'confidence': 0.9}
            part = track(100, (810, 715, 910, 815))
            assert not 770 <= (715 + 815) / 2 <= 1030
            assert fusion._bottom_box_overlap(part['box']) == 0.45
            fusion.bottom_pending.append({'id': 4, 'monotonic': now, 'raw': (), 'station': 'BOTTOM_RFID1'})
            fusion.update_bottom([part], now + 0.1)
            assert fusion.track_to_physical[100] == 4
            fusion.bottom_pending.append({'id': 4, 'monotonic': now + 0.2, 'raw': (), 'station': 'BOTTOM_RFID1'})
            fusion.update_bottom([part], now + 0.21)
            assert fusion.track_to_physical[100] == 4
            fusion.bottom_pending.append({'id': 2, 'monotonic': now + 0.3, 'raw': (), 'station': 'BOTTOM_RFID1'})
            fusion.update_bottom([part], now + 0.31)
            assert fusion.track_to_physical[100] == 2
            fusion.bottom_pending.append({'id': 3, 'monotonic': now + 0.4, 'raw': (), 'station': 'BOTTOM_RFID1'})
            fusion.update_bottom([part, track(101, (820, 800, 920, 875))], now + 0.41)
            assert fusion.track_to_physical[100] == 2
            assert 101 not in fusion.track_to_physical
            top = track(102, (1120, 590, 1190, 650))
            fusion._assign(6, top, now + 0.6, 'TOP', authoritative=True)
            assert fusion.track_to_physical[102] == 6
            reader = DualRFIDReadOnly()
            signed = next((k for k, v in RFID_PHYSICAL_MAP.items() if v == 1))
            unsigned = tuple((x + 65536 if x < 0 else x for x in signed))
            reader._accept_raw('BOTTOM_RFID1', unsigned, now, now + 0.01)
            assert reader.bottom_events.get_nowait()['id'] == 1
            reader._accept_raw('TOP_RFID2', signed, now, now + 0.01)
            assert reader.events.get_nowait()['id'] == 1
            assert fusion.bottom_zone_file.name == 'bottom.json'
            assert fusion.bottom_candidate_count == 2
        finally:
            fusion.close()
    print('PHASE 70 SELF TEST PASSED: lower box, half-box overlap, bottom mapping, read normalization, ambiguity, top unchanged')
import argparse as _p92_argparse
import atexit as _p92_atexit
import tempfile as _p92_tempfile
# 28 | Station routing configuration: bottom rejects, top accepts
P92_STOP_SECONDS = 2.0
P92_WAIT_FOR_CLASS_SECONDS = 0.5
P92_TOP_RFID = 'TOP_RFID2'
P92_BOTTOM_RFID = 'BOTTOM_RFID1'
P92_TAGS = {P92_TOP_RFID: 'Piston_ST2', P92_BOTTOM_RFID: 'Piston_ST1'}

# 29 | PLC tag access and read-only preflight
def p92_checked_write(comm, tag, value):
    reply = comm.Write(tag, bool(value))
    status = getattr(reply, 'Status', None)
    if status != 'Success':
        raise RuntimeError(f'PLC write {tag}={bool(value)} returned {status!r}')

def p92_check_tags_off():
    """Read-only preflight. The tags have been verified in the user's demo."""
    from pylogix import PLC
    print('[P92] Checking both piston tags (READ ONLY)...', flush=True)
    with PLC() as comm:
        comm.IPAddress = TOP_RFID_PLC_IP
        comm.SocketTimeout = 5
        for station, tag in P92_TAGS.items():
            response = comm.Read(tag)
            if getattr(response, 'Status', None) != 'Success':
                raise RuntimeError(f'Cannot read {tag}: {response.Status}')
            if type(response.Value) is not bool:
                raise RuntimeError(f'{tag} is not BOOL: {response.Value!r}')
            if response.Value:
                raise RuntimeError(f'{tag} is already ON; stop and inspect the PLC first')
            print(f'[P92] {station}: {tag}=False, readable', flush=True)

def p92_release_both():
    """Separate operator-commanded normal OFF action (NOT an E-stop)."""
    from pylogix import PLC
    failures = []
    with PLC() as comm:
        comm.IPAddress = TOP_RFID_PLC_IP
        comm.SocketTimeout = 5
        for tag in P92_TAGS.values():
            try:
                p92_checked_write(comm, tag, False)
                readback = comm.Read(tag)
                if getattr(readback, 'Status', None) != 'Success' or readback.Value is not False:
                    raise RuntimeError(f'OFF readback not confirmed: {readback}')
                print(f'[P92] OFF CONFIRMED: {tag}', flush=True)
            except Exception as exc:
                failures.append((tag, str(exc)))
                print(f'[P92] CRITICAL: OFF UNVERIFIED for {tag}: {exc}', flush=True)
    if failures:
        raise RuntimeError('Cannot confirm both outputs OFF. Use approved physical machine stop procedure and inspect the PLC.')

# 30 | Single output worker: station timers and PLC write verification
class P92PLCOutputWorker:
    """Single PLC writer, independent station deadlines, no camera blocking."""

    def __init__(self, live, emit, duration=P92_STOP_SECONDS, guard=None):
        self.live = bool(live)
        self.emit = emit
        self.duration = float(duration)
        self.guard = guard
        self.tasks = queue.Queue()
        self.active = {}
        self.reserved = set()
        self.lock = threading.Lock()
        self.stop_requested = threading.Event()
        self.failed = False
        self.thread = threading.Thread(target=self._loop, daemon=True, name='P92-single-PLC-writer')
        self.thread.start()

    def request(self, station, physical):
        with self.lock:
            if self.failed or self.stop_requested.is_set() or station in self.reserved or (station in self.active):
                return False
            self.reserved.add(station)
            self.tasks.put((station, int(physical)))
        return True

    def _loop(self):
        comm = None
        try:
            if self.live:
                from pylogix import PLC
                comm = PLC()
                comm.IPAddress = TOP_RFID_PLC_IP
                comm.SocketTimeout = 5
            while not self.stop_requested.is_set():
                now = time.monotonic()
                for station, (physical, deadline) in list(self.active.items()):
                    if now >= deadline:
                        self._release(comm, station, physical)
                try:
                    station, physical = self.tasks.get(timeout=0.03)
                except queue.Empty:
                    continue
                with self.lock:
                    self.reserved.discard(station)
                    if station in self.active:
                        continue
                tag = P92_TAGS[station]
                try:
                    if self.guard is not None and (not self.guard(station, physical)):
                        self.emit(station, 'STALE_SCAN_SKIP', physical, 'RFID no longer current')
                        continue
                    if self.live:
                        p92_checked_write(comm, tag, True)
                    with self.lock:
                        self.active[station] = (physical, time.monotonic() + self.duration)
                    self.emit(station,
                        'PISTON_ON',
                        physical,
                        f'{tag}=True duration={self.duration:.2f}s live={self.live}')
                except Exception as exc:
                    self.emit(station, 'PISTON_WRITE_ERROR', physical, str(exc))
                    self.failed = True
                    self.stop_requested.set()
                    break
        except Exception as exc:
            self.failed = True
            self.emit('BOTH', 'PLC_CONNECTION_ERROR', '', str(exc))
        finally:
            for station, (physical, _) in list(self.active.items()):
                self._release(comm, station, physical)
            if self.live and comm is not None:
                for station, tag in P92_TAGS.items():
                    try:
                        p92_checked_write(comm, tag, False)
                    except Exception as exc:
                        self.emit(station, 'CRITICAL_OFF_UNVERIFIED', '', str(exc))
            if comm is not None:
                try:
                    comm.Close()
                except Exception:
                    pass
            self.emit('BOTH', 'OUTPUT_THREAD_EXIT', '', 'Use the PLC safety circuit if output OFF is unverified')

    def _release(self, comm, station, physical):
        tag = P92_TAGS[station]
        try:
            if self.live:
                p92_checked_write(comm, tag, False)
            self.emit(station, 'PISTON_OFF', physical, f'{tag}=False live={self.live}')
        except Exception as exc:
            self.failed = True
            self.stop_requested.set()
            self.emit(station, 'CRITICAL_OFF_UNVERIFIED', physical, f'{exc}; STOP MACHINE via physical safety circuit')
        finally:
            with self.lock:
                self.active.pop(station, None)

    def close(self):
        self.stop_requested.set()
        if self.thread.is_alive():
            self.thread.join(timeout=12.0)
        if self.thread.is_alive():
            print('[P92] CRITICAL: PLC writer did not exit. Use physical stop and check outputs.', flush=True)

# 31 | Route only a fresh RFID scan with current, uniquely matched visual evidence
class P92StationController:
    """Build physical RFID decision tables, act on each fresh station scan."""

    def __init__(self, reader, fusion, output_dir, live=False, duration=P92_STOP_SECONDS):
        self.reader = reader
        self.fusion = fusion
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.csv_path = self.output_dir / ('phase92_station_events_' + time.strftime('%Y%m%d_%H%M%S') + '.csv')
        self.log_fh = self.csv_path.open('w', newline='', encoding='utf-8')
        self.csv = csv.writer(self.log_fh)
        self.csv.writerow(['time', 'station', 'event', 'pallet_id', 'details'])
        self.log_fh.flush()
        self.log_lock = threading.Lock()
        self._closed = False
        self.seen_counts = dict(reader.read_counts)
        self.class_by_id = {}
        self.accepted_table = set()
        self.rejected_table = set()
        self.empty_table = set()
        self.pending = {}
        self.wait_reported = set()
        self.outputs = P92PLCOutputWorker(live=live, emit=self.emit, duration=duration, guard=self._fresh_scan)
        print('[P92] BOTTOM RFID1 is cycle reference; repeated RFID IDs show dashed line (existing Phase91 behavior).',
            flush=True)
        print('[P92] TOP RFID2: check ACCEPTED table only -> Piston_ST2', flush=True)
        print('[P92] BOTTOM RFID1: check REJECTED table only -> Piston_ST1', flush=True)
        print(f"[P92] {('LIVE OUTPUT ENABLED' if live else 'DRY-RUN, NO PLC WRITES')}", flush=True)
        print(f'[P92] Log: {self.csv_path}', flush=True)

    def emit(self, station, event, physical, detail=''):
        row = [time.strftime('%Y-%m-%d %H:%M:%S'), station, event, physical, detail]
        with self.log_lock:
            if not self._closed:
                self.csv.writerow(row)
                self.log_fh.flush()
        print('[P92] ' + ' | '.join((str(i) for i in row[1:])), flush=True)

    def _set_class(self, physical, result):
        if not isinstance(physical, int) or physical not in range(1, 7):
            return
        old = self.class_by_id.get(physical)
        if old == result:
            return
        self.class_by_id[physical] = result
        self.accepted_table.discard(physical)
        self.rejected_table.discard(physical)
        self.empty_table.discard(physical)
        if result == 'ACCEPTED':
            self.accepted_table.add(physical)
        elif result == 'REJECTED':
            self.rejected_table.add(physical)
        elif result == 'EMPTY':
            self.empty_table.add(physical)
        self.emit('VISION',
            'TABLE_UPDATED',
            physical,
            f'{old}->{result} | ACCEPTED={sorted(self.accepted_table)} REJECTED={sorted(self.rejected_table)} EMPTY={sorted(self.empty_table)}')

    # Keep class membership indexed by verified physical RFID identity.
    def _refresh_tables(self, object_decision, symbol_decision):
        for track_id, physical in list(self.fusion.track_to_physical.items()):
            record = self.fusion.physical_records.get(physical, {})
            if not record.get('verified', False):
                continue
            obj = object_decision.get(track_id)
            if obj == 'EMPTY':
                self._set_class(int(physical), 'EMPTY')
            elif obj == 'OBJECT_PRESENT':
                symbol = symbol_decision.get(track_id)
                if symbol in ('ACCEPTED', 'REJECTED'):
                    self._set_class(int(physical), symbol)

    # Reject stale/offline/mismatched reader samples before making a stop decision.
    def _fresh_scan(self, station, physical):
        now = time.monotonic()
        reader = self.reader
        status = reader.top_status if station == P92_TOP_RFID else reader.bottom_status
        return status == 'ONLINE' and RFID_PHYSICAL_MAP.get(reader.last_raw.get(station)) == physical and (0 <= now - reader.last_sample.get(station,
            -1000000000.0) <= 0.35) and (0 <= now - reader.last_scan.get(station,
            -1000000000.0) <= P92_WAIT_FOR_CLASS_SECONDS)

    # Require one currently observed, verified pallet in the station zone.
    def _station_class(self, station, physical, tracks, object_decision, symbol_decision):
        zone = self.fusion.zone if station == P92_TOP_RFID else self.fusion.bottom_zone
        if zone is None:
            return None
        candidates = []
        for track in tracks:
            if not track.get('matched', True):
                continue
            x1, y1, x2, y2 = track['box']
            cx, cy = ((x1 + x2) / 2, (y1 + y2) / 2)
            overlap = max(0,
                min(x2, zone[2]) - max(x1, zone[0])) * max(0,
                min(y2, zone[3]) - max(y1, zone[1])) / max(1,
                (x2 - x1) * (y2 - y1))
            if zone[0] <= cx <= zone[2] and zone[1] <= cy <= zone[3] or overlap >= 0.25:
                candidates.append(track)
        if len(candidates) != 1:
            return None
        track = candidates[0]
        tid = track['track_id']
        if self.fusion.track_to_physical.get(tid) != physical or not self.fusion.physical_records.get(physical,
            {}).get('verified',
            False):
            return None
        obj = object_decision.get(tid)
        if obj == 'EMPTY':
            return 'EMPTY'
        symbol = symbol_decision.get(tid)
        if obj == 'OBJECT_PRESENT' and symbol in ('ACCEPTED', 'REJECTED'):
            return symbol
        return None

    # Consume RFID events, validate current state and request only the matching station output.
    def update(self, tracks, object_decision, symbol_decision):
        self._refresh_tables(object_decision, symbol_decision)
        for station in (P92_TOP_RFID, P92_BOTTOM_RFID):
            serial = int(self.reader.read_counts.get(station, 0))
            if serial > self.seen_counts.get(station, 0):
                physical = self.reader.last_tag.get(station)
                if physical in range(1, 7):
                    self.pending[station] = (physical, self.reader.last_scan.get(station, 0))
                    self.emit(station, 'RFID_SCAN', physical, f'scan_serial={serial}')
            self.seen_counts[station] = serial
            if station not in self.pending:
                continue
            physical, timestamp = self.pending[station]
            if not self._fresh_scan(station, physical):
                self.pending.pop(station, None)
                self.emit(station, 'STALE_SCAN_SKIP', physical, 'No fresh matching RFID; no stop')
                continue
            known = self._station_class(station, physical, tracks, object_decision, symbol_decision)
            expected = 'ACCEPTED' if station == P92_TOP_RFID else 'REJECTED'
            if known is None:
                continue
            self.pending.pop(station, None)
            if known != expected:
                self.emit(station, 'PASS_NO_STOP', physical, f'classified={known}, station needs {expected}')
            elif self.outputs.request(station, physical):
                self.emit(station, 'STOP_REQUEST', physical, f'current RFID and {known} agree -> 2 seconds')
            else:
                self.emit(station, 'STOP_SKIPPED_BUSY', physical, 'Output busy or PLC fault')

    def reset_associations(self):
        self.pending.clear()
        self.wait_reported.clear()
        self.class_by_id.clear()
        self.accepted_table.clear()
        self.rejected_table.clear()
        self.empty_table.clear()
        self.seen_counts = dict(self.reader.read_counts)
        self.emit('BOTH', 'TABLE_RESET', '', 'Manual identity reset')

    def clear_decisions(self):
        self.reset_associations()
        self.emit('BOTH', 'CLASS_RESET', '', 'Manual vision recheck')

    def close(self):
        if self._closed:
            return
        self.outputs.close()
        self.emit('BOTH', 'CLOSED', '', 'Output worker closed')
        with self.log_lock:
            self._closed = True
            self.log_fh.close()

# Offline station-routing checks. Do not connect to physical hardware.
def p92_self_test():
    from types import SimpleNamespace
    keys = (P92_TOP_RFID, P92_BOTTOM_RFID)
    raw_by_id = {v: k for k, v in RFID_PHYSICAL_MAP.items()}
    with _p92_tempfile.TemporaryDirectory() as tmp:
        reader = SimpleNamespace(read_counts=dict.fromkeys(keys, 0),
            last_tag={},
            last_raw={},
            last_sample={},
            last_scan={},
            top_status='ONLINE',
            bottom_status='ONLINE')
        fusion = SimpleNamespace(track_to_physical={11: 5, 12: 2, 13: 4},
            physical_records={i: {'verified': True} for i in (5, 2, 4)},
            zone=(0, 0, 100, 100),
            bottom_zone=(0, 200, 100, 300))
        ctl = P92StationController(reader, fusion, tmp, live=False, duration=0.1)
        requests = []
        ctl.outputs.request = lambda st, pid: requests.append((st, pid)) or True
        obj = {11: 'OBJECT_PRESENT', 12: 'OBJECT_PRESENT', 13: 'EMPTY'}
        sym = {11: 'ACCEPTED', 12: 'REJECTED'}

        def scan(st, pid, tid, box, age=0):
            now = time.monotonic() - age
            reader.read_counts[st] += 1
            reader.last_tag[st] = pid
            reader.last_raw[st] = raw_by_id[pid]
            reader.last_scan[st] = now
            reader.last_sample[st] = now
            ctl.update([dict(track_id=tid, box=box, matched=True)], obj, sym)
        try:
            scan(keys[0], 5, 11, (10, 10, 70, 70))
            scan(keys[1], 2, 12, (10, 210, 70, 270))
            scan(keys[0], 2, 12, (10, 10, 70, 70))
            scan(keys[1], 5, 11, (10, 210, 70, 270))
            scan(keys[0], 4, 13, (10, 10, 70, 70))
            scan(keys[0], 5, 11, (10, 10, 70, 70), age=1)
            scan(keys[0], 5, 12, (10, 10, 70, 70))
            assert requests == [(keys[0], 5), (keys[1], 2)], requests
        finally:
            ctl.close()
    print('[P97] ROUTING SELF TEST PASSED: both destinations, opposite class, empty, stale and mismatched RFID')
# 32 | Calibrated conveyor centerline and path-based tracking
P96_ROUTE_FILE = SYSTEM_ROOT / 'CONFIG' / '96_pallet_centerline.json'
P96_HOLD_S = 2.5

# Represent the closed conveyor as connected line segments and project observed centers onto it.
class P96Route:

    def __init__(self, points):
        self.p = np.asarray(points, dtype=float)
        self.v = np.roll(self.p, -1, axis=0) - self.p
        self.lengths = np.linalg.norm(self.v, axis=1)
        if len(self.p) < 8 or np.any(self.lengths < 4):
            raise ValueError('Need at least 8 distinct centerline points')
        self.starts = np.r_[0.0, np.cumsum(self.lengths)]
        self.total = float(self.starts[-1])

    # Find the closest segment and return distance along the closed route and lateral offset.
    def project(self, point):
        q = np.asarray(point, dtype=float)
        t = np.clip(np.sum((q - self.p) * self.v, axis=1) / self.lengths ** 2, 0, 1)
        near = self.p + t[:, None] * self.v
        dist = np.linalg.norm(near - q, axis=1)
        i = int(np.argmin(dist))
        return (float((self.starts[i] + t[i] * self.lengths[i]) % self.total), float(dist[i]))

    # Convert route distance back into image coordinates.
    def at(self, s):
        s = s % self.total
        i = min(len(self.p) - 1, int(np.searchsorted(self.starts, s, side='right') - 1))
        return self.p[i] + self.v[i] * (s - self.starts[i]) / self.lengths[i]

    def delta(self, a, b):
        return (a - b + self.total / 2) % self.total - self.total / 2

# Load saved calibration or let the operator mark the pallet travel path.
def p96_load_route(frame):
    h, w = frame.shape[:2]
    if P96_ROUTE_FILE.exists():
        try:
            saved = json.loads(P96_ROUTE_FILE.read_text(encoding='utf-8'))
            if saved['size'] == [w, h]:
                return P96Route(saved['points'])
        except (ValueError, KeyError, OSError, TypeError):
            pass
    name = 'P96 - click pallet CENTER path in order (12-20 points), S save, R reset, Q cancel'
    scale = min(1.0, 1400.0 / w, 820.0 / h)
    preview = cv2.resize(frame, (round(w * scale), round(h * scale)))
    points = []

    def mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            pt = (round(x / scale), round(y / scale))
            if not points or np.linalg.norm(np.asarray(pt) - points[-1]) >= 8:
                points.append(pt)
    cv2.namedWindow(name, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(name, mouse)
    print('[P96] Click the center of the PALLET travel path around the entire loop. Add several points on each curved end. S saves, R resets, Q cancels.',
        flush=True)
    while True:
        img = preview.copy()
        p = np.asarray([(round(x * scale), round(y * scale)) for x, y in points], dtype=np.int32)
        if len(p) > 1:
            cv2.polylines(img, [p], len(p) >= 8, (0, 255, 255), 2)
        for i, (x, y) in enumerate(p):
            cv2.circle(img, (x, y), 4, (0, 255, 255), -1)
            cv2.putText(img, str(i + 1), (x + 5, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        cv2.imshow(name, img)
        k = cv2.waitKey(30) & 255
        if k in (ord('q'), 27):
            cv2.destroyWindow(name)
            return None
        if k == ord('r'):
            points.clear()
        if k == ord('s'):
            try:
                route = P96Route(points)
            except ValueError as exc:
                print('[P96]', exc, flush=True)
                continue
            P96_ROUTE_FILE.parent.mkdir(parents=True, exist_ok=True)
            P96_ROUTE_FILE.write_text(json.dumps({'size': [w, h], 'points': points}, indent=2), encoding='utf-8')
            cv2.destroyWindow(name)
            return route

# Associate current detections with existing tracks along the conveyor. Estimate brief occlusions without
# classifying predicted boxes.
class P96PathTracker:

    def __init__(self, route):
        self.route = route
        self.tracks = {}
        self.next_id = 1
        self.t = None
        self.speed = 0.0
        self.motion_time = None

    # Predict motion along the calibrated path, match only unambiguous observations, then confirm and
    # update tracks.
    def update(self, detections, now=None):
        now = time.monotonic() if now is None else now
        dt = 0.0 if self.t is None else min(0.5, max(0.0, now - self.t))
        self.t = now
        if self.motion_time is None or now - self.motion_time > 0.6:
            self.speed = 0.0
        for tid in list(self.tracks):
            t = self.tracks[tid]
            if now - t['seen'] > P96_HOLD_S:
                del self.tracks[tid]
                continue
            t['pred'] = (t['pred'] + self.speed * dt) % self.route.total
            t['matched'] = False
        obs = []
        for d in detections:
            b = d['box']
            c = np.asarray(((b[0] + b[2]) / 2, (b[1] + b[3]) / 2))
            s, off = self.route.project(c)
            diag = max(1.0, float(np.hypot(b[2] - b[0], b[3] - b[1])))
            if off <= 0.4 * diag:
                obs.append((d, s, off, diag))
        pairs = {}
        for tid, t in self.tracks.items():
            b = t['box']
            diag = max(1.0, float(np.hypot(b[2] - b[0], b[3] - b[1])))
            age = now - t['seen']
            for j, (d, s, off, dd) in enumerate(obs):
                ratio = box_size_ratio(b, d['box'])
                delta = abs(self.route.delta(s, t['pred']))
                gate = min(0.55 * diag, 0.28 * diag + min(age, 0.8) * abs(self.speed) * 0.28)
                if ratio >= 0.48 and delta <= gate:
                    pairs[tid, j] = delta / diag + 0.18 * (1 - ratio) + 0.12 * off / dd
        matches = []
        # Index only candidates that share a track or observation; unrelated pairs cannot be rivals.
        by_track = {}
        by_observation = {}
        for (tid, j), cost in pairs.items():
            by_track.setdefault(tid, []).append((j, cost))
            by_observation.setdefault(j, []).append((tid, cost))
        for (tid, j), cost in pairs.items():
            rivals = [v for k, v in by_track[tid] if k != j]
            rivals.extend((v for i, v in by_observation[j] if i != tid))
            if not rivals or min(rivals) - cost >= 0.08:
                matches.append((tid, j))
        used = set()
        speeds = []
        for tid, j in matches:
            t = self.tracks[tid]
            d, s, _, _ = obs[j]
            b = d['box']
            old = t['box']
            age = now - t['seen']
            step = self.route.delta(s, t['s'])
            recovered = t['misses'] > 0
            if 0.025 <= age <= 0.45 and t['hits'] >= 3 and (not recovered):
                speeds.append(step / age)
            vx = (b[0] + b[2] - (old[0] + old[2])) / 2
            vy = (b[1] + b[3] - (old[1] + old[3])) / 2
            t.update(box=b,
                confidence=d['confidence'],
                overlap=d['overlap'],
                s=s,
                pred=s,
                seen=now,
                matched=True,
                misses=0,
                hits=t['hits'] + 1,
                velocity_x=0.65 * t['velocity_x'] + 0.35 * vx / max(1, round(age / max(dt, 0.025))),
                velocity_y=0.65 * t['velocity_y'] + 0.35 * vy / max(1, round(age / max(dt, 0.025))))
            if recovered:
                t['recover_until'] = now + 0.35
            used.add(j)
        if speeds:
            self.speed = float(np.clip(np.median(speeds), -800, 800)) * 0.65 + 0.35 * self.speed
            if abs(self.speed) < 8:
                self.speed = 0.0
            self.motion_time = now
        for j, (d, s, _, diag) in enumerate(obs):
            if j in used:
                continue
            if any((k == j for _, k in pairs)):
                continue
            if any((abs(self.route.delta(s, t['pred'])) < 0.48 * diag for t in self.tracks.values())):
                continue
            tid = self.next_id
            self.next_id += 1
            self.tracks[tid] = dict(box=d['box'],
                confidence=d['confidence'],
                overlap=d['overlap'],
                s=s,
                pred=s,
                seen=now,
                matched=True,
                misses=0,
                hits=1,
                velocity_x=0.0,
                velocity_y=0.0,
                recover_until=0.0)
        for t in self.tracks.values():
            if not t['matched']:
                t['misses'] += 1
        return [dict(track_id=tid, **t) for tid,
            t in self.tracks.items() if t['matched'] and t['hits'] >= PALLET_CONFIRM_FRAMES]

    # Return an estimated box only for a previously confirmed track during a bounded gap.
    def held_box(self, tid, now):
        t = self.tracks.get(tid)
        if t is None or t['matched'] or t['hits'] < PALLET_CONFIRM_FRAMES or (now - t['seen'] > P96_HOLD_S):
            return None
        b = t['box']
        center = self.route.at(t['pred'])
        w = b[2] - b[0]
        h = b[3] - b[1]
        return tuple((int(round(v)) for v in (center[0] - w / 2,
            center[1] - h / 2,
            center[0] + w / 2,
            center[1] + h / 2)))

# 33 | Cache the fixed conveyor mask for the current frame dimensions
class P98RingCache:

    def __init__(self, stage, boundary):
        self.stage = stage
        self.boundary = boundary
        self.shape = None
        self.geometry = None

    def get(self, shape):
        shape = tuple(shape)
        if self.shape != shape:
            self.geometry = self.stage.create_ring_mask(shape, self.boundary)
            self.shape = shape
        return self.geometry

# 34 | Same-frame processing: overlap CPU symbol enhancement with detector work
class P98FramePipeline:
    """One frame in flight. CPU symbol work overlaps the existing detector.

    YOLO, tracking, RFID, voting and PLC remain on their original threads.
    The submitted image is read-only until both branches have joined.
    """

    def __init__(self, stage, boundary, parallel=True):
        self.stage = stage
        self.ring = P98RingCache(stage, boundary)
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='crest-symbol') if parallel else None

    # Submit symbol preprocessing for this frame only; join before the frame is classified or drawn.
    def process(self, frame, pallet_model):
        future = self.pool.submit(make_symbol_frame, frame) if self.pool else None
        try:
            pallet_frame = make_pallet_frame(frame)
            if future is None:
                symbol_frame = make_symbol_frame(frame)
            geometry = self.ring.get(pallet_frame.shape)
            raw = self.stage.get_yolo_detections(pallet_model, frame)
            bright = self.stage.get_yolo_detections(pallet_model, pallet_frame)
            if future is not None:
                symbol_frame = future.result()
            return (pallet_frame, symbol_frame, geometry, raw, bright)
        except BaseException:
            if future is not None:
                future.cancel()
            raise

    def close(self):
        if self.pool is not None:
            self.pool.shutdown(wait=True)

# 35 | Main application: initialize hardware, process frames, combine evidence and render results
def main():
    # Check every runtime dependency before starting the camera or PLC threads.
    required_files = [STAGE08_FILE, PALLET_MODEL_PATH, OBJECT_MODEL_PATH, SYMBOL_MODEL_PATH, BOUNDARY_FILE]
    for file_path in required_files:
        if not file_path.exists():
            raise FileNotFoundError(f'Required file not found:\n{file_path}')
    # A GitHub source ZIP can contain LFS pointers rather than model weights.
    # Stop with a clear explanation instead of passing a text pointer to YOLO.
    for model_path in (PALLET_MODEL_PATH, OBJECT_MODEL_PATH, SYMBOL_MODEL_PATH):
        with model_path.open('rb') as handle:
            if handle.read(42).startswith(b'version https://git-lfs.github.com/spec/v1'):
                raise RuntimeError(f'Model is a Git LFS pointer, not weights: {model_path}. Retrieve the original LFS object with git lfs pull or use the matching lab checkpoint.')
    # Load the shared detector helper and the three trained models.
    pallet_stage = load_stage08()
    print('Loading pallet detector...')
    pallet_model = YOLO(str(PALLET_MODEL_PATH))
    print('Loading EMPTY / OBJECT_PRESENT classifier...')
    object_classifier = YOLO(str(OBJECT_MODEL_PATH))
    print('Loading frozen medium-focus X / NO_X classifier...')
    symbol_verifier = YOLO(str(SYMBOL_MODEL_PATH))
    print('All models loaded.')
    boundary = pallet_stage.load_boundary()
    if boundary is None:
        raise RuntimeError('Could not load conveyor boundary.')
    tracker = None
    # Keep object evidence, marking evidence and final decisions separate for every temporary track.
    object_history = {}
    object_decision = {}
    object_sample_state = {}
    symbol_history = {}
    symbol_decision = {}
    symbol_sample_state = {}
    symbol_quality_state = {}
    fast_symbol_start_after = {}
    fast_symbol_until = {}
    track_cache = {}
    global TOP_RFID_FUSION
    # Start read-only RFID acquisition and create the shared identity ledger.
    TOP_RFID_FUSION = DualRFIDAssociation()
    top_rfid_reader = DualRFIDReadOnly()
    TOP_RFID_FUSION.reader = top_rfid_reader
    top_rfid_reader.start()
    # Create station control. Physical output is disabled unless live mode was explicitly selected.
    piston_controller = P92StationController(top_rfid_reader,
        TOP_RFID_FUSION,
        SAVE_DIR / 'Piston_Control',
        live=P92_LIVE)
    _p92_atexit.register(piston_controller.close)
    manual_recheck_until = 0.0
    # Open the RGB camera and allow the exposure to settle.
    cap, camera_index = open_camera()
    print(f'Live camera index: {camera_index}')
    for _ in range(15):
        cap.read()
    window_name = 'CREST - PHASE98 | OPTIMIZED PIPELINE + RFID ROUTING'
    ok, calibration_frame = cap.read()
    if not ok:
        cap.release()
        piston_controller.close()
        top_rfid_reader.close()
        TOP_RFID_FUSION.close()
        return
    # Load the calibrated centerline; do not use unrestricted straight-line extrapolation.
    route = p96_load_route(calibration_frame)
    if route is None:
        cap.release()
        piston_controller.close()
        top_rfid_reader.close()
        TOP_RFID_FUSION.close()
        return
    tracker = P96PathTracker(route)
    print('[P96] Route loaded. Held boxes are estimated, never classified.', flush=True)
    cv2.namedWindow(window_name, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(window_name, TOP_RFID_FUSION.on_mouse_dual)
    # Create a single-frame pipeline. A worker handles CPU-only marking enhancement.
    pipeline = P98FramePipeline(pallet_stage, boundary, parallel='--serial-preprocess' not in sys.argv)
    profile = '--profile-pipeline' in sys.argv
    timings = deque(maxlen=60)
    print(f'[P98] Same-frame pipeline; no frame dropping. Parallel preprocessing={pipeline.pool is not None}',
        flush=True)
    try:
        # Process one camera frame at a time so tracking, votes and RFID association stay ordered.
        while True:
            frame_started = time.perf_counter()
            success, frame = cap.read()
            if not success:
                print('Camera frame failed.')
                break
            capture_done = time.perf_counter()
            pallet_frame, symbol_frame, geometry, raw_view_detections, bright_view_detections = pipeline.process(frame,
                pallet_model)
            ring_mask, outer_polygon, inner_polygon = geometry
            detection_done = time.perf_counter()
            # Merge the raw and enhanced detector outputs before filtering to the conveyor ring.
            raw_detections = merge_pallet_detections(raw_view_detections, bright_view_detections)
            valid_detections, rejected_detections = pallet_stage.filter_by_ring(raw_detections, ring_mask)
            # Update the path tracker from actual detections; held estimates are not observations.
            confirmed_tracks = tracker.update(p94_deduplicate_detections(valid_detections))
            confirmed_tracks, suppressed_track_ids = filter_current_duplicate_tracks(confirmed_tracks,
                symbol_history,
                track_cache,
                object_decision,
                symbol_decision)
            # Retire duplicate IDs and their private decision histories so they cannot compete for a
            # pallet.
            for suppressed_id in suppressed_track_ids:
                tracker.tracks.pop(suppressed_id, None)
                log_event(f'P94 DUPLICATE RETIRED P{suppressed_id}')
                track_cache.pop(suppressed_id, None)
                clear_symbol_state(suppressed_id, symbol_history, symbol_decision, symbol_sample_state)
                symbol_quality_state.pop(suppressed_id, None)
                fast_symbol_start_after.pop(suppressed_id, None)
                fast_symbol_until.pop(suppressed_id, None)
                object_history.pop(suppressed_id, None)
                object_decision.pop(suppressed_id, None)
                object_sample_state.pop(suppressed_id, None)
            current_track_ids = {track['track_id'] for track in confirmed_tracks}
            # Use monotonic time for occlusion and state-memory intervals.
            frame_now = time.monotonic()
            # Update remembered tracks and expire state after its allowed memory interval.
            for track_id in list(track_cache.keys()):
                track_cache[track_id]['missed'] += 1
                if track_id not in current_track_ids:
                    held_data = track_cache[track_id]
                    predicted = tracker.held_box(track_id, frame_now)
                    if predicted is not None:
                        held_data['box'] = predicted
            # Associate RFID events with the current real tracks at each reader.
            TOP_RFID_FUSION.update(confirmed_tracks, time.monotonic())
            TOP_RFID_FUSION.update_bottom(confirmed_tracks, time.monotonic())
            audit_note_tracks(confirmed_tracks)
            # Draw overlays on a separate image so inference crops remain unmodified.
            output = symbol_frame.copy()
            cv2.polylines(output, [outer_polygon], True, (0, 255, 0), 3)
            cv2.polylines(output, [inner_polygon], True, (0, 255, 255), 3)
            TOP_RFID_FUSION.draw_zone(output)
            TOP_RFID_FUSION.draw_bottom_zone(output)
            # Classify each observed pallet. Keep the established state through short recovery intervals.
            for track in confirmed_tracks:
                track_id = track['track_id']
                box = track['box']
                if track.get('recover_until',
                    0.0) > frame_now and track_id in track_cache and p94_committed(track_id,
                    object_decision,
                    symbol_decision):
                    cached = track_cache[track_id]
                    cached.update(box=box,
                        last_real_box=box,
                        missed=0,
                        t_seen=frame_now,
                        vx=float(track.get('velocity_x', 0)),
                        vy=float(track.get('velocity_y', 0)))
                    symbol_quality_state.pop(track_id, None)
                    object_history[track_id] = deque(maxlen=OBJECT_HISTORY_FRAMES)
                    symbol_history.pop(track_id, None)
                    symbol_sample_state.pop(track_id, None)
                    continue
                # Extract the current pallet and classify object presence before considering its marking.
                object_crop = crop_pallet(pallet_frame, box)
                if object_crop is None:
                    continue
                observed_object_state, observed_object_confidence = classify_empty_object(object_classifier,
                    object_crop)
                manual_recheck = time.time() < manual_recheck_until
                # Check whether the pallet geometry and motion make this view reliable for decision updates.
                clean_view_ready, gate_reason = update_dynamic_symbol_gate(track_id,
                    track,
                    symbol_quality_state,
                    manual_recheck=manual_recheck)
                audit_note_frame(track_id, track, clean_view_ready, gate_reason, symbol_quality_state)
                previous_object_state = object_decision.get(track_id)
                object_state, object_confidence, empty_votes, object_votes = update_object_decision(track_id,
                    observed_object_state,
                    observed_object_confidence,
                    object_history,
                    object_decision,
                    object_sample_state,
                    allow_state_change=clean_view_ready or manual_recheck)
                # A confirmed new object starts a short marking window after the hand-clear delay.
                if object_state == 'OBJECT_PRESENT' and previous_object_state != 'OBJECT_PRESENT':
                    clear_symbol_state(track_id, symbol_history, symbol_decision, symbol_sample_state)
                    symbol_quality_state.pop(track_id, None)
                    event_time = time.time()
                    fast_symbol_start_after[track_id] = event_time + FAST_SYMBOL_START_DELAY_SECONDS
                    fast_symbol_until[track_id] = event_time + FAST_SYMBOL_WINDOW_SECONDS
                    log_event(f'P{track_id} FAST NEW-OBJECT VERIFY STARTED | wait={FAST_SYMBOL_START_DELAY_SECONDS:.2f}s | window={FAST_SYMBOL_WINDOW_SECONDS:.2f}s')
                # An empty pallet needs no marking inference. Clear marking evidence from the previous object.
                if object_state == 'EMPTY':
                    clear_symbol_state(track_id, symbol_history, symbol_decision, symbol_sample_state)
                    symbol_quality_state.pop(track_id, None)
                    fast_symbol_start_after.pop(track_id, None)
                    fast_symbol_until.pop(track_id, None)
                    color = COLOR_EMPTY
                    label = f'P{track_id} EMPTY {object_confidence:.2f}'
                # Only pallets with an object proceed to the marking classifier.
                elif object_state == 'OBJECT_PRESENT':
                    if track_id not in symbol_history:
                        symbol_history[track_id] = deque(maxlen=SYMBOL_REQUIRED_OBSERVATIONS)
                    current_decision = symbol_decision.get(track_id)
                    now_for_symbol = time.time()
                    fast_start = fast_symbol_start_after.get(track_id, 0.0)
                    fast_until = fast_symbol_until.get(track_id, 0.0)
                    fast_pending = fast_until > 0.0 and now_for_symbol < fast_start
                    fast_mode = fast_until > 0.0 and fast_start <= now_for_symbol < fast_until
                    fast_detector_good = float(track.get('confidence',
                        0.0)) >= FAST_SYMBOL_MIN_DETECT_CONFIDENCE and float(track.get('overlap',
                        0.0)) >= FAST_SYMBOL_MIN_RING_OVERLAP
                    # Choose either fast new-object sampling or the standard clean-view sampling path.
                    if fast_mode and fast_detector_good:
                        allowed, sample_time, center_x, center_y, diagonal = should_take_symbol_sample(track_id,
                            box,
                            symbol_sample_state,
                            manual_recheck=False,
                            fast_mode=True)
                    elif clean_view_ready:
                        allowed, sample_time, center_x, center_y, diagonal = should_take_symbol_sample(track_id,
                            box,
                            symbol_sample_state,
                            manual_recheck=manual_recheck,
                            fast_mode=False)
                    else:
                        allowed = False
                        sample_time = time.time()
                        center_x, center_y, diagonal = box_center_and_diagonal(box)
                    # Only eligible observations contribute new marking evidence.
                    if allowed:
                        full_symbol_crop = crop_pallet(symbol_frame, box)
                        if full_symbol_crop is not None:
                            prepared_symbol_crop = prepare_medium_focus(full_symbol_crop)
                            if prepared_symbol_crop is not None:
                                symbol_state, symbol_confidence, p_x, p_no_x = classify_medium_focus_symbol(symbol_verifier,
                                    prepared_symbol_crop)
                                observation_number = len(symbol_history[track_id]) + 1
                                cv2.imwrite(str(DEBUG_DIR / f'P{track_id}_obs{observation_number}_latest.jpg'),
                                    prepared_symbol_crop)
                                if symbol_state in ('X', 'NO_X') and symbol_confidence >= SYMBOL_MIN_CONFIDENCE:
                                    # An obscured X may appear absent; defer NO_X evidence from an unreliable view.
                                    if should_store_symbol_sample(symbol_state, clean_view_ready or manual_recheck):
                                        symbol_history[track_id].append((symbol_state, symbol_confidence))
                                    else:
                                        note_deferred_no_x(track_id)
                                    audit_record_sample(track_id,
                                        symbol_state,
                                        symbol_confidence,
                                        p_x,
                                        p_no_x,
                                        sample_time,
                                        center_x,
                                        center_y,
                                        diagonal,
                                        box,
                                        'MANUAL' if manual_recheck else 'FAST' if fast_mode and fast_detector_good else 'CLEAN',
                                        should_store_symbol_sample(symbol_state, clean_view_ready or manual_recheck),
                                        prepared_symbol_crop,
                                        full_symbol_crop)
                                    commit_sample_position(track_id,
                                        sample_time,
                                        center_x,
                                        center_y,
                                        diagonal,
                                        symbol_sample_state)
                    # Combine eligible observations and require additional evidence to reverse an established state.
                    decision_before = symbol_decision.get(track_id)
                    current_decision, x_votes, no_x_votes, observations = update_three_view_decision(track_id,
                        symbol_history,
                        symbol_decision,
                        fast_mode=fast_mode)
                    if decision_before is None and current_decision in ('ACCEPTED', 'REJECTED'):
                        if current_decision == 'REJECTED' and fast_mode:
                            log_event(f'P{track_id} FAST X COMMIT | X={x_votes} NO_X={no_x_votes}')
                        else:
                            log_event(f'P{track_id} CLEAN {current_decision} | X={x_votes} NO_X={no_x_votes}')
                    # Save audit evidence when the marking decision changes.
                    if current_decision in ('ACCEPTED', 'REJECTED') and decision_before != current_decision:
                        audit_commit(track_id,
                            decision_before,
                            current_decision,
                            fast_mode,
                            clean_view_ready,
                            gate_reason,
                            x_votes,
                            no_x_votes,
                            observations,
                            object_state,
                            object_confidence,
                            track,
                            box,
                            frame)
                    if current_decision in ('ACCEPTED', 'REJECTED') and fast_until > 0.0:
                        fast_symbol_start_after.pop(track_id, None)
                        fast_symbol_until.pop(track_id, None)
                        fast_mode = False
                        fast_pending = False
                    if current_decision == 'REJECTED':
                        color = COLOR_REJECTED
                        label = f'P{track_id} REJECTED X:{x_votes}/{observations}' + (' HOLD' if not clean_view_ready else '')
                    elif current_decision == 'ACCEPTED':
                        color = COLOR_ACCEPTED
                        label = f'P{track_id} ACCEPTED NOX:{no_x_votes}/{observations}' + (' HOLD' if not clean_view_ready else '')
                    else:
                        color = COLOR_CHECKING
                        if fast_pending:
                            mode_text = 'FAST-WAIT'
                        elif fast_mode:
                            mode_text = 'FAST-CHECK'
                        else:
                            mode_text = gate_reason
                        label = f'P{track_id} CHECKING X:{x_votes} NOX:{no_x_votes} {observations}/3 {mode_text}'
                else:
                    color = COLOR_UNKNOWN
                    label = f'P{track_id} UNKNOWN {object_confidence:.2f}'
                if track_id not in track_cache:
                    log_event(f'P{track_id} NEW TRACK, no state carried | object={object_decision.get(track_id)} symbol={symbol_decision.get(track_id)} box={box}')
                track_cache[track_id] = {'box': box,
                    'missed': 0,
                    'label': label,
                    'color': color,
                    'vx': float(track.get('velocity_x', 0.0)),
                    'vy': float(track.get('velocity_y', 0.0)),
                    't_seen': frame_now,
                    'last_real_box': box}
            # Update remembered tracks and expire state after its allowed memory interval.
            for track_id in list(track_cache.keys()):
                if frame_now - track_cache[track_id].get('t_seen', frame_now) > TRACK_STATE_MEMORY_SECONDS:
                    log_event(f"P{track_id} STATE EXPIRED after {TRACK_STATE_MEMORY_SECONDS:.1f}s (last: {track_cache[track_id]['label']})")
                    del track_cache[track_id]
                    clear_symbol_state(track_id, symbol_history, symbol_decision, symbol_sample_state)
                    symbol_quality_state.pop(track_id, None)
                    fast_symbol_start_after.pop(track_id, None)
                    fast_symbol_until.pop(track_id, None)
                    object_history.pop(track_id, None)
                    object_decision.pop(track_id, None)
                    object_sample_state.pop(track_id, None)
            # Expire temporary associations without deleting the physical RFID ledger.
            TOP_RFID_FUSION.forget_expired(set(track_cache))
            # Evaluate fresh station arrivals after vision decisions and identity association are
            # updated.
            piston_controller.update(confirmed_tracks, object_decision, symbol_decision)
            # Display current observations plus bounded, clearly marked path estimates; estimates do not
            # drive pistons.
            visible_track_cache = build_visible_track_cache(track_cache, current_track_ids, frame_now)
            observed_boxes = [d['box'] for d in visible_track_cache.values()]
            for tid, d in track_cache.items():
                if tid in current_track_ids or not p94_committed(tid, object_decision, symbol_decision):
                    continue
                b = tracker.held_box(tid, frame_now)
                if b is None:
                    continue
                if any((smaller_box_overlap_ratio(b, o) >= 0.4 for o in observed_boxes)):
                    continue
                visible_track_cache[tid] = dict(d, box=b, estimated=True)
            # Count displayed states for the operator summary.
            empty_count = 0
            accepted_count = 0
            rejected_count = 0
            checking_count = 0
            unknown_count = 0
            for data in visible_track_cache.values():
                label = data['label']
                if 'EMPTY' in label:
                    empty_count += 1
                elif 'ACCEPTED' in label:
                    accepted_count += 1
                elif 'REJECTED' in label:
                    rejected_count += 1
                elif 'CHECKING' in label:
                    checking_count += 1
                else:
                    unknown_count += 1
            # Draw the permanent RFID number when known; otherwise display an unresolved identity.
            for track_id, data in visible_track_cache.items():
                original_label = data['label']
                components = original_label.split(maxsplit=2)
                if components and components[0].startswith('P') and components[0][1:].isdigit():
                    physical_id = TOP_RFID_FUSION.track_to_physical.get(track_id)
                    shown_id = str(physical_id) if physical_id in range(1, 7) else '?'
                    status_token = components[1] if len(components) > 1 else 'UNKNOWN'
                    shown_label = f'{shown_id} {status_token}'
                else:
                    shown_label = original_label
                if data.get('estimated'):
                    shown_label += ' HOLD'
                draw_pallet(output,
                    data['box'],
                    shown_label,
                    data['color'],
                    thickness=2 if data.get('missed', 0) > 0 else 4)
                TOP_RFID_FUSION.draw_identity(output, track_id, data['box'])
            cv2.rectangle(output, (10, 10), (830, 278), (0, 0, 0), -1)
            status_lines = [(f'PALLETS: {len(visible_track_cache)}', COLOR_UNKNOWN),
                (f'EMPTY: {empty_count}', COLOR_EMPTY),
                (f'ACCEPTED: {accepted_count}', COLOR_ACCEPTED),
                (f'REJECTED: {rejected_count}', COLOR_REJECTED),
                (f'CHECKING: {checking_count}', COLOR_CHECKING),
                (f'UNKNOWN: {unknown_count}', COLOR_UNKNOWN),
                ('PHASE 39: DECISION AUDIT | KEEP DECISION | R=RECHECK', COLOR_UNKNOWN)]
            y = 40
            for text, color in status_lines:
                cv2.putText(output, text, (25, y), cv2.FONT_HERSHEY_SIMPLEX, 0.62, color, 2)
                y += 34
            TOP_RFID_FUSION.draw_status(output)
            # Show the live output and handle calibration, reset, screenshot and exit keys.
            cv2.imshow(window_name, output)
            key = cv2.waitKey(1) & 255
            if key == ord('q') or key == 27:
                break
            if key == ord('z'):
                TOP_RFID_FUSION.begin_edit()
            if key == ord('b'):
                TOP_RFID_FUSION.begin_bottom_edit()
            if key == ord('m'):
                TOP_RFID_FUSION.reset_identity()
                piston_controller.reset_associations()
            if key == ord('r'):
                object_history.clear()
                object_decision.clear()
                object_sample_state.clear()
                symbol_history.clear()
                symbol_decision.clear()
                symbol_sample_state.clear()
                symbol_quality_state.clear()
                fast_symbol_start_after.clear()
                fast_symbol_until.clear()
                piston_controller.clear_decisions()
                manual_recheck_until = time.time() + 2.0
                for reset_track_id, reset_data in track_cache.items():
                    if time.monotonic() - reset_data.get('t_seen', 0.0) <= TRACK_DISPLAY_HOLD_SECONDS:
                        reset_data['label'] = f'P{reset_track_id} RECHECKING'
                        reset_data['color'] = COLOR_CHECKING
            if key == ord('s'):
                timestamp = time.strftime('%Y%m%d_%H%M%S')
                save_path = SAVE_DIR / f'medium_focus_live_{timestamp}.jpg'
                cv2.imwrite(str(save_path), output)
                print(f'Saved: {save_path}')
            # Report measured processing time periodically; do not treat it as full decision latency.
            if profile:
                finished = time.perf_counter()
                timings.append((capture_done - frame_started,
                    detection_done - capture_done,
                    finished - detection_done,
                    finished - frame_started))
                if len(timings) == 60:
                    a, b, c, total = np.mean(timings, axis=0)
                    print(f'[P98] 60-frame average: {1 / max(total, 1e-09):.2f} FPS | capture={a * 1000:.1f} ms | preprocess+detect={b * 1000:.1f} ms | tracking+classification+RFID+display={c * 1000:.1f} ms',
                        flush=True)
                    timings.clear()
    finally:
        try:
            piston_controller.close()
        finally:
            try:
                pipeline.close()
            finally:
                try:
                    top_rfid_reader.close()
                finally:
                    try:
                        TOP_RFID_FUSION.close()
                    finally:
                        cap.release()
                        cv2.destroyAllWindows()
if __name__ == '__main__':
    import sys
    if '--recalibrate-path' in sys.argv:
        P96_ROUTE_FILE.unlink(missing_ok=True)
    if '--piston-self-test' in sys.argv:
        p92_self_test()
        sys.exit(0)
    if '--piston-tag-check' in sys.argv:
        p92_check_tags_off()
        sys.exit(0)
    if '--release-both' in sys.argv:
        raise SystemExit('Use the approved PLC machine stop procedure, not this script.')
    P92_LIVE = '--live' in sys.argv
    if P92_LIVE:
        if '--confirm-piston-mapping' not in sys.argv:
            raise SystemExit('LIVE BLOCKED: independently verify station mapping, PLC-owned watchdog and physical safety stop before confirming.')
        p92_check_tags_off()
    if '--self-test' in sys.argv:
        phase65_self_test()
        dual_rfid_self_test()
        phase69_self_test()
        phase70_self_test()
    elif '--reader-check' in sys.argv:
        dual_rfid_reader_check()
    else:
        try:
            main()
        except KeyboardInterrupt:
            print('\n[P92] Ctrl+C: closing piston worker and requesting OFF.', flush=True)
