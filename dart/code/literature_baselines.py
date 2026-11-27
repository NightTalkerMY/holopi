"""Mechanism-level adaptations of published segmentation methods.

The time-series gate retains the overlapping-window mean absolute difference
and separate start/end thresholds described by Wi-GC.  The Simão gate adapts
unsupervised motion-based separation of dynamic and static stream regions.  The
archived Machete classes are a NumPy port of the continuous dynamic-programming
core released by ISUE under the MIT license.  All methods consume the same
MediaPipe landmark representation as DART; none includes a gesture classifier.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class SegmentEvent:
    method: str
    label: str | None
    trigger_family: str | None
    start_index: int
    trigger_index: int
    end_index: int
    score: float
    status: str = "ACTIVATED"


def _resample_path(points: np.ndarray, count: int) -> np.ndarray:
    """Uniformly resample a multidimensional trajectory by path length."""
    points = np.asarray(points, dtype=np.float64)
    if len(points) < 2:
        return np.repeat(points[:1], count, axis=0)
    lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
    cumulative = np.r_[0.0, np.cumsum(lengths)]
    if cumulative[-1] <= np.finfo(float).eps:
        return np.repeat(points[:1], count, axis=0)
    targets = np.linspace(0.0, cumulative[-1], count)
    output = np.empty((count, points.shape[1]), dtype=np.float64)
    for index, target in enumerate(targets):
        right = min(np.searchsorted(cumulative, target, side="right"), len(points) - 1)
        left = max(0, right - 1)
        span = cumulative[right] - cumulative[left]
        ratio = 0.0 if span <= 0 else (target - cumulative[left]) / span
        output[index] = (1.0 - ratio) * points[left] + ratio * points[right]
    return output


def _template_features(points: np.ndarray, count: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    sampled = _resample_path(points, count)
    delta = np.diff(sampled, axis=0)
    norms = np.linalg.norm(delta, axis=1)
    directions = np.divide(delta, norms[:, None], out=np.zeros_like(delta), where=norms[:, None] > 0)
    absolute = np.sum(np.abs(delta), axis=0)
    absolute_norm = float(np.linalg.norm(absolute))
    if absolute_norm > 0:
        absolute /= absolute_norm
    widths = sampled.max(axis=0) - sampled.min(axis=0)
    width_norm = float(np.linalg.norm(widths))
    if width_norm > 0:
        widths /= width_norm
    return directions, absolute, widths


def _direction_dtw(first: np.ndarray, second: np.ndarray, radius: int) -> float:
    rows, columns = len(first), len(second)
    costs = np.full((rows + 1, columns + 1), np.inf, dtype=np.float64)
    costs[0, 0] = 0.0
    for row in range(1, rows + 1):
        for column in range(max(1, row - radius), min(columns, row + radius) + 1):
            local = 1.0 - float(np.clip(np.dot(first[row - 1], second[column - 1]), -1.0, 1.0))
            costs[row, column] = local + min(
                costs[row - 1, column], costs[row, column - 1], costs[row - 1, column - 1]
            )
    return float(costs[rows, columns])


def landmark_feature(landmarks: np.ndarray) -> np.ndarray:
    """Represent global wrist motion and wrist-relative hand articulation."""
    points = np.asarray(landmarks, dtype=np.float64)
    wrist = points[0]
    relative = (points[1:] - wrist).reshape(-1)
    return np.concatenate((wrist, relative))


def motion_feature(landmarks: np.ndarray) -> np.ndarray:
    """Preserve global and articulated motion for motion/static segmentation."""
    return np.asarray(landmarks, dtype=np.float64).reshape(-1)


class TimeSeriesDifferenceGate:
    """Landmark adaptation of Wi-GC's two-threshold difference segmenter."""

    def __init__(self, config: dict) -> None:
        self.config = dict(config)
        self.window_length = int(config["window_length"])
        self.reset()

    def reset(self) -> None:
        self.features: list[np.ndarray] = []
        self.active_start: int | None = None
        self.peak_score = 0.0
        self.below_end_count = 0

    def process(self, feature: np.ndarray, frame_index: int) -> SegmentEvent | None:
        self.features.append(np.asarray(feature, dtype=np.float64))
        if len(self.features) > self.window_length + 1:
            self.features.pop(0)
        if len(self.features) < self.window_length + 1:
            return None
        values = np.asarray(self.features)
        score = float(np.mean(np.abs(np.diff(values, axis=0))))

        if self.active_start is None:
            if score >= float(self.config["start_threshold"]):
                self.active_start = max(0, frame_index - self.window_length + 1)
                self.peak_score = score
                self.below_end_count = 0
            return None

        self.peak_score = max(self.peak_score, score)
        if score <= float(self.config["end_threshold"]):
            self.below_end_count += 1
        else:
            self.below_end_count = 0
        if self.below_end_count < int(self.config["required_end_windows"]):
            return None

        end_index = frame_index - self.below_end_count + 1
        event = SegmentEvent(
            method="adapted_time_series_difference",
            label=None,
            trigger_family="all",
            start_index=self.active_start,
            trigger_index=frame_index,
            end_index=max(self.active_start, end_index),
            score=self.peak_score,
        )
        self.active_start = None
        self.peak_score = 0.0
        self.below_end_count = 0
        return event

    def finish(self, frame_index: int) -> SegmentEvent | None:
        if self.active_start is None:
            return None
        event = SegmentEvent(
            method="adapted_time_series_difference",
            label=None,
            trigger_family="all",
            start_index=self.active_start,
            trigger_index=frame_index,
            end_index=frame_index,
            score=self.peak_score,
            status="INTERRUPTED_SESSION_END",
        )
        self.active_start = None
        return event


class SimaoMotionGate:
    """Landmark adaptation of Simão et al.'s unsupervised motion segmenter.

    Consecutive landmark displacement separates dynamic from static stream
    regions.  Dynamic persistence starts a candidate, while a tolerated static
    gap prevents a brief stop or direction inversion from splitting a gesture.
    """

    def __init__(self, config: dict) -> None:
        self.config = dict(config)
        self.reset()

    def reset(self) -> None:
        self.previous: np.ndarray | None = None
        self.dynamic_run = 0
        self.dynamic_start: int | None = None
        self.active_start: int | None = None
        self.static_run = 0
        self.peak_score = 0.0

    def process(self, feature: np.ndarray, frame_index: int) -> SegmentEvent | None:
        current = np.asarray(feature, dtype=np.float64)
        if self.previous is None:
            self.previous = current
            return None
        score = float(np.sqrt(np.mean(np.square(current - self.previous))))
        self.previous = current
        moving = score >= float(self.config["motion_threshold"])

        if self.active_start is None:
            if moving:
                if self.dynamic_run == 0:
                    self.dynamic_start = max(0, frame_index - 1)
                self.dynamic_run += 1
                self.peak_score = max(self.peak_score, score)
            else:
                self.dynamic_run = 0
                self.dynamic_start = None
                self.peak_score = 0.0
            if self.dynamic_run >= int(self.config["required_dynamic_frames"]):
                self.active_start = self.dynamic_start
                self.static_run = 0
            return None

        self.peak_score = max(self.peak_score, score)
        if moving:
            self.static_run = 0
            return None

        self.static_run += 1
        if self.static_run < int(self.config["maximum_static_gap_frames"]):
            return None

        end_index = frame_index - self.static_run
        event = SegmentEvent(
            method="adapted_simao_motion",
            label=None,
            trigger_family="all",
            start_index=int(self.active_start),
            trigger_index=frame_index,
            end_index=max(int(self.active_start), end_index),
            score=self.peak_score,
        )
        self.dynamic_run = 0
        self.dynamic_start = None
        self.active_start = None
        self.static_run = 0
        self.peak_score = 0.0
        return event

    def finish(self, frame_index: int) -> SegmentEvent | None:
        if self.active_start is None:
            return None
        event = SegmentEvent(
            method="adapted_simao_motion",
            label=None,
            trigger_family="all",
            start_index=self.active_start,
            trigger_index=frame_index,
            end_index=frame_index,
            score=self.peak_score,
            status="INTERRUPTED_SESSION_END",
        )
        self.active_start = None
        return event


@dataclass
class _Element:
    column: int
    score: float
    running: float = float("inf")
    total: float = np.finfo(float).eps
    start: int = 0
    end: int = 0

    @property
    def normalized(self) -> float:
        return self.score if self.column == 0 else self.running / self.total

    def extend(self, other: "_Element", frame: int, cost: float, length: float) -> None:
        self.start = other.start
        self.end = frame
        self.running = other.running + cost * length
        self.total = other.total + length


def _dp_simplify(points: np.ndarray, threshold: float) -> np.ndarray:
    """Angular-density Douglas-Peucker variant used by Machete."""
    keep = {0, len(points) - 1}

    def visit(start: int, end: int) -> None:
        if start + 1 >= end:
            return
        ab = points[end] - points[start]
        denom = float(np.dot(ab, ab))
        best_score, selected = -1.0, -1
        for index in range(start + 1, end):
            ac = points[index] - points[start]
            if denom == 0.0:
                distance2 = float(np.linalg.norm(ac))
            else:
                numer = float(np.dot(ac, ab))
                distance2 = max(0.0, float(np.dot(ac, ac)) - numer * numer / denom)
            v1 = points[index] - points[start]
            v2 = points[end] - points[index]
            divisor = float(np.linalg.norm(v1) * np.linalg.norm(v2))
            cosine = float(np.dot(v1, v2)) / divisor if divisor > 0 else 0.0
            angle = float(np.arccos(np.clip(cosine, -1.0, 1.0)))
            score = distance2 * angle / np.pi
            if score > best_score:
                best_score, selected = score, index
        density = np.sqrt(max(0.0, best_score))
        if selected < 0 or density < threshold:
            return
        keep.add(selected)
        visit(start, selected)
        visit(selected, end)

    visit(0, len(points) - 1)
    return points[sorted(keep)]


class _MacheteTemplate:
    def __init__(self, label: str, family: str, points: np.ndarray, config: dict) -> None:
        self.label = label
        self.family = family
        self.config = config
        points = np.asarray(points, dtype=np.float64)
        delta = np.linalg.norm(np.diff(points, axis=0), axis=1)
        points = points[np.r_[True, delta > np.finfo(float).eps]]
        if len(points) < 3:
            raise ValueError(f"Machete template {label!r} has fewer than three unique points")
        diagonal = float(np.linalg.norm(points.max(axis=0) - points.min(axis=0)))
        threshold = diagonal * float(config["dp_diagonal_fraction"])
        simplified = _dp_simplify(points, threshold)
        directions = np.diff(simplified, axis=0)
        lengths = np.linalg.norm(directions, axis=1)
        self.vectors = directions[lengths > 0] / lengths[lengths > 0, None]
        if len(self.vectors) == 0:
            raise ValueError(f"Machete template {label!r} has no direction vectors")
        self.minimum_frames = max(1, int(len(points) * float(config["minimum_duration_ratio"])))
        self.raw_points = points
        self.rejection_features = _template_features(
            points, int(config["rejection_resample_count"])
        )
        self.rows = [self._new_row(), self._new_row()]
        self.current = 0
        self.sum_score = 0.0
        self.score_count = 0
        self.state = "WAIT_FOR_START"
        self.minimum = float("inf")
        self.best_start = -1
        self.best_end = -1

    def _new_row(self) -> list[_Element]:
        start_angle = np.deg2rad(float(self.config["start_angle_degrees"]))
        first_score = float((1.0 - np.cos(start_angle)) ** 2)
        return [
            _Element(column=i, score=first_score if i == 0 else 0.0,
                     running=0.0 if i == 0 else float("inf"),
                     total=0.0 if i == 0 else np.finfo(float).eps)
            for i in range(len(self.vectors) + 1)
        ]

    def update(self, direction: np.ndarray, length: float, frame: int) -> SegmentEvent | None:
        previous = self.rows[self.current]
        self.current = (self.current + 1) % 2
        current = self.rows[self.current]
        current[0].start = frame
        for column in range(1, len(self.vectors) + 1):
            dot = float(np.clip(np.dot(direction, self.vectors[column - 1]), -1.0, 1.0))
            cost = (1.0 - dot) ** 2
            extend = min(
                (current[column - 1], previous[column - 1], previous[column]),
                key=lambda element: element.normalized,
            )
            current[column].extend(extend, frame, cost, length)
        final = current[-1]
        duration = final.end - final.start + 1
        score = final.normalized * (1000.0 if duration < self.minimum_frames else 1.0)
        self.sum_score += final.normalized
        self.score_count += 1
        threshold = (self.sum_score / self.score_count) / float(self.config["threshold_divisor"])

        if self.state == "WAIT_FOR_START":
            self.minimum = score
            if score < threshold:
                self.state = "LOOKING_FOR_MINIMUM"
        if self.state == "LOOKING_FOR_MINIMUM":
            if score <= self.minimum:
                self.minimum = score
                self.best_start = final.start
                self.best_end = final.end
            elif frame - self.best_end >= int(self.config["latency_frames"]):
                self.state = "WAIT_FOR_END"
                return SegmentEvent(
                    method="adapted_machete",
                    label=self.label,
                    trigger_family=self.family,
                    start_index=self.best_start,
                    trigger_index=frame,
                    end_index=self.best_end,
                    score=self.minimum,
                )
        elif self.state == "WAIT_FOR_END" and score > threshold:
            self.state = "WAIT_FOR_START"
            self.minimum = float("inf")
        return None


class MacheteSegmenter:
    """Template-based continuous segmenter adapted from ISUE/Machete."""

    def __init__(self, config: dict, template_path: Path) -> None:
        self.config = dict(config)
        archive = np.load(template_path, allow_pickle=True)
        self.templates = [
            _MacheteTemplate(str(label), str(family), points, self.config)
            for label, family, points in zip(
                archive["labels"], archive["families"], archive["features"]
            )
        ]
        self.previous: np.ndarray | None = None
        self.history: list[np.ndarray | None] = []

    def reset_stream(self) -> None:
        self.previous = None

    def _rejection_score(self, event: SegmentEvent, template: _MacheteTemplate) -> float:
        start = max(0, event.start_index)
        end = min(event.end_index, len(self.history) - 1)
        candidate = self.history[start : end + 1]
        if len(candidate) < 3 or any(item is None for item in candidate):
            return float("inf")
        candidate_array = np.asarray(candidate, dtype=np.float64)
        directions, absolute, widths = _template_features(
            candidate_array, int(self.config["rejection_resample_count"])
        )
        template_directions, template_absolute, template_widths = template.rejection_features
        correction = 1.0 / max(0.01, float(np.dot(absolute, template_absolute)))
        correction *= 1.0 / max(0.01, float(np.dot(widths, template_widths)))
        return correction * _direction_dtw(
            directions, template_directions, int(self.config["rejection_dtw_radius"])
        )

    def process(self, feature: np.ndarray, frame_index: int) -> list[SegmentEvent]:
        point = np.asarray(feature, dtype=np.float64)
        while len(self.history) <= frame_index:
            self.history.append(None)
        self.history[frame_index] = point
        if self.previous is None:
            self.previous = point
            return []
        vector = point - self.previous
        length = float(np.linalg.norm(vector))
        self.previous = point
        if length <= np.finfo(float).eps:
            return []
        direction = vector / length
        candidates: list[SegmentEvent] = []
        thresholds = self.config.get("rejection_thresholds", {})
        for template in self.templates:
            event = template.update(direction, length, frame_index)
            if event is None:
                continue
            rejection_score = self._rejection_score(event, template)
            threshold = thresholds.get(template.label)
            if threshold is not None and rejection_score > float(threshold):
                continue
            candidates.append(
                SegmentEvent(
                    method=event.method,
                    label=event.label,
                    trigger_family=event.trigger_family,
                    start_index=event.start_index,
                    trigger_index=event.trigger_index,
                    end_index=event.end_index,
                    score=rejection_score,
                )
            )
        return [min(candidates, key=lambda event: event.score)] if candidates else []
