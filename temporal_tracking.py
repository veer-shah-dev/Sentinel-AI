from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def _normalize_box(box: List[Any]) -> Optional[List[int]]:
    if not isinstance(box, list) or len(box) != 4:
        return None

    x1, y1, x2, y2 = [int(v) for v in box]
    if x2 <= x1 or y2 <= y1:
        return None
    return [x1, y1, x2, y2]


def box_iou(a: List[int], b: List[int]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    inter_w = max(0, inter_x2 - inter_x1)
    inter_h = max(0, inter_y2 - inter_y1)
    if inter_w == 0 or inter_h == 0:
        return 0.0

    inter_area = inter_w * inter_h
    a_area = max(1, (ax2 - ax1) * (ay2 - ay1))
    b_area = max(1, (bx2 - bx1) * (by2 - by1))
    union = a_area + b_area - inter_area
    if union <= 0:
        return 0.0

    return float(inter_area / union)


@dataclass
class TemporalObjectTrack:
    track_id: int
    label: str
    start_frame: int
    start_ts: float
    end_frame: int
    end_ts: float
    best_bbox: List[int]
    last_bbox: List[int]
    best_confidence: float
    confidence_sum: float
    hit_count: int = 1
    observed_steps: int = 1
    missed_steps: int = 0
    confirmed: bool = False
    emitted_start: bool = False

    @property
    def avg_confidence(self) -> float:
        if self.hit_count <= 0:
            return 0.0
        return float(self.confidence_sum / self.hit_count)

    @property
    def presence_ratio(self) -> float:
        if self.observed_steps <= 0:
            return 0.0
        return float(self.hit_count / self.observed_steps)


class TemporalBoxTracker:
    def __init__(
        self,
        iou_threshold: float = 0.25,
        max_missed_steps: int = 3,
        confirm_hits: int = 2,
        high_confidence_confirm: float = 0.8,
    ):
        self.iou_threshold = _clamp(float(iou_threshold), 0.05, 0.95)
        self.max_missed_steps = max(1, int(max_missed_steps))
        self.confirm_hits = max(1, int(confirm_hits))
        self.high_confidence_confirm = _clamp(float(high_confidence_confirm), 0.0, 1.0)

        self._tracks: Dict[int, TemporalObjectTrack] = {}
        self._next_track_id = 1

    def has_active_tracks(self) -> bool:
        return bool(self._tracks)

    def active_track_count(self) -> int:
        return len(self._tracks)

    def _should_confirm(self, track: TemporalObjectTrack) -> bool:
        if track.hit_count >= self.confirm_hits:
            return True
        return track.best_confidence >= self.high_confidence_confirm

    def update(
        self,
        detections: List[Dict[str, Any]],
        frame_index: int,
        timestamp_sec: float,
    ) -> Dict[str, List[TemporalObjectTrack]]:
        normalized: List[Dict[str, Any]] = []
        for det in detections:
            bbox = _normalize_box(det.get("bounding_box", []))
            if not bbox:
                continue
            confidence = _clamp(float(det.get("confidence", 0.0)), 0.0, 1.0)
            label = str(det.get("label", "object"))
            normalized.append(
                {
                    "label": label,
                    "confidence": confidence,
                    "bounding_box": bbox,
                }
            )

        det_order = sorted(
            range(len(normalized)),
            key=lambda idx: normalized[idx]["confidence"],
            reverse=True,
        )

        matched_tracks: set[int] = set()
        matched_detections: set[int] = set()
        newly_confirmed: List[TemporalObjectTrack] = []

        for det_idx in det_order:
            det = normalized[det_idx]
            det_label = det["label"]
            det_bbox = det["bounding_box"]

            best_track_id: Optional[int] = None
            best_iou = 0.0

            for track_id, track in self._tracks.items():
                if track_id in matched_tracks:
                    continue
                if track.label != det_label:
                    continue
                iou_value = box_iou(det_bbox, track.last_bbox)
                if iou_value < self.iou_threshold or iou_value <= best_iou:
                    continue
                best_iou = iou_value
                best_track_id = track_id

            if best_track_id is None:
                continue

            track = self._tracks[best_track_id]
            matched_tracks.add(best_track_id)
            matched_detections.add(det_idx)

            track.observed_steps += 1
            track.missed_steps = 0
            track.end_frame = frame_index
            track.end_ts = timestamp_sec
            track.last_bbox = det_bbox
            track.hit_count += 1
            track.confidence_sum += det["confidence"]
            if det["confidence"] >= track.best_confidence:
                track.best_confidence = det["confidence"]
                track.best_bbox = det_bbox

            was_confirmed = track.confirmed
            track.confirmed = self._should_confirm(track)
            if track.confirmed and not was_confirmed:
                newly_confirmed.append(track)

        ended: List[TemporalObjectTrack] = []
        remove_ids: List[int] = []
        for track_id, track in self._tracks.items():
            if track_id in matched_tracks:
                continue

            track.observed_steps += 1
            track.missed_steps += 1
            if track.missed_steps <= self.max_missed_steps:
                track.end_frame = frame_index
                track.end_ts = timestamp_sec

            if track.missed_steps > self.max_missed_steps:
                if track.confirmed:
                    ended.append(track)
                remove_ids.append(track_id)

        for track_id in remove_ids:
            self._tracks.pop(track_id, None)

        for det_idx in det_order:
            if det_idx in matched_detections:
                continue
            det = normalized[det_idx]
            track = TemporalObjectTrack(
                track_id=self._next_track_id,
                label=det["label"],
                start_frame=frame_index,
                start_ts=timestamp_sec,
                end_frame=frame_index,
                end_ts=timestamp_sec,
                best_bbox=det["bounding_box"],
                last_bbox=det["bounding_box"],
                best_confidence=det["confidence"],
                confidence_sum=det["confidence"],
            )
            track.confirmed = self._should_confirm(track)
            self._tracks[self._next_track_id] = track
            self._next_track_id += 1
            if track.confirmed:
                newly_confirmed.append(track)

        return {
            "newly_confirmed": newly_confirmed,
            "ended": ended,
            "active": list(self._tracks.values()),
        }

    def flush_confirmed(self) -> List[TemporalObjectTrack]:
        ended: List[TemporalObjectTrack] = []
        for track in self._tracks.values():
            if track.confirmed:
                ended.append(track)
        self._tracks.clear()
        return ended

    def confidence(self, track: TemporalObjectTrack) -> float:
        avg_conf = track.avg_confidence
        best_conf = track.best_confidence
        presence = track.presence_ratio
        blended = (0.55 * avg_conf) + (0.25 * best_conf) + (0.20 * presence)
        return _clamp(blended, 0.0, 1.0)


class FrameDifferenceGate:
    def __init__(
        self,
        change_threshold: float = 0.012,
        max_skip_steps: int = 5,
        downscale_width: int = 160,
    ):
        self.change_threshold = _clamp(float(change_threshold), 0.0, 1.0)
        self.max_skip_steps = max(1, int(max_skip_steps))
        self.downscale_width = max(64, int(downscale_width))

        self._prev: Optional[np.ndarray] = None
        self._steps_since_run = 0

    def _downscale(self, frame) -> np.ndarray:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape[:2]
        target_w = min(self.downscale_width, max(1, w))
        target_h = max(1, int(round(h * (target_w / max(w, 1)))))
        return cv2.resize(gray, (target_w, target_h), interpolation=cv2.INTER_AREA)

    def evaluate(self, frame, force_run: bool = False) -> Tuple[float, bool]:
        current = self._downscale(frame)
        if self._prev is None or self._prev.shape != current.shape:
            self._prev = current
            self._steps_since_run = 0
            return 1.0, True

        diff = cv2.absdiff(self._prev, current)
        change_score = float(np.mean(diff) / 255.0)
        self._prev = current
        self._steps_since_run += 1

        should_run = (
            force_run
            or change_score >= self.change_threshold
            or self._steps_since_run >= self.max_skip_steps
        )
        if should_run:
            self._steps_since_run = 0

        return change_score, should_run
