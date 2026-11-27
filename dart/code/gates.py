"""Offline trigger implementations for the DART revision experiment.

The DART defaults reproduce the retained metric code, including one stable
frame to stop and a six-frame pre-buffer. Both values remain configurable
because the retained comments and manuscript describe different values.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class GateUpdate:
    state: str
    score: float = 0.0
    trigger_family: str | None = None


class DartGate:
    """Legacy-compatible DART state machine with optional anchor adaptation."""

    def __init__(self, config: dict, adaptive_anchors: bool = True) -> None:
        self.config = dict(config)
        self.adaptive_anchors = adaptive_anchors
        self.reset()

    def reset(self) -> None:
        self.is_recording = False
        self.anchor_pos: np.ndarray | None = None
        self.anchor_scale: float | None = None
        self.previous_pos: np.ndarray | None = None
        self.previous_scale: float | None = None
        self.frame_count = 0
        self.stable_count = 0
        self.warmup_remaining = int(self.config["warmup_frames"])
        self.trigger_family: str | None = None

    @staticmethod
    def _scale(landmarks: np.ndarray) -> float:
        wrist = landmarks[0]
        tips = landmarks[[4, 8, 12, 16, 20]]
        return float(np.mean(np.linalg.norm(tips - wrist, axis=1)))

    def process(self, landmarks: np.ndarray) -> GateUpdate:
        current_pos = np.asarray(landmarks[0], dtype=np.float32)
        current_scale = self._scale(landmarks)

        if self.warmup_remaining > 0:
            self.warmup_remaining -= 1
            self.anchor_pos = current_pos.copy()
            self.anchor_scale = current_scale
            self.previous_pos = current_pos.copy()
            self.previous_scale = current_scale
            return GateUpdate("WARMUP")

        if not self.is_recording:
            if self.anchor_pos is None or self.anchor_scale is None:
                self.anchor_pos = current_pos.copy()
                self.anchor_scale = current_scale

            wrist_distance = float(np.linalg.norm(current_pos - self.anchor_pos))
            scale_distance = abs(current_scale - self.anchor_scale)

            if wrist_distance > float(self.config["wrist_radius"]):
                self.is_recording = True
                self.frame_count = 1
                self.trigger_family = "wrist"
                update = GateUpdate("RECORDING", wrist_distance, "wrist")
            elif scale_distance > float(self.config["scale_threshold"]):
                self.is_recording = True
                self.frame_count = 1
                self.trigger_family = "scale"
                update = GateUpdate("RECORDING", scale_distance, "scale")
            else:
                if self.adaptive_anchors:
                    central = wrist_distance < (
                        float(self.config["wrist_radius"])
                        * float(self.config["central_zone_fraction"])
                    )
                    momentum = float(
                        self.config[
                            "central_anchor_momentum"
                            if central
                            else "edge_anchor_momentum"
                        ]
                    )
                    self.anchor_pos = momentum * self.anchor_pos + (1 - momentum) * current_pos
                    self.anchor_scale = (
                        momentum * self.anchor_scale + (1 - momentum) * current_scale
                    )
                update = GateUpdate("IDLE", wrist_distance)
        else:
            self.frame_count += 1
            wrist_step = (
                float(np.linalg.norm(current_pos - self.previous_pos))
                if self.previous_pos is not None
                else 0.0
            )
            scale_step = (
                abs(current_scale - self.previous_scale)
                if self.previous_scale is not None
                else 0.0
            )
            stable = (
                wrist_step < float(self.config["wrist_stability_threshold"])
                and scale_step < float(self.config["scale_stability_threshold"])
            )
            self.stable_count = self.stable_count + 1 if stable else 0

            if self.stable_count >= int(self.config["required_stable_frames"]):
                self.is_recording = False
                self.anchor_pos = current_pos.copy()
                self.anchor_scale = current_scale
                state = (
                    "FINISHED"
                    if self.frame_count >= int(self.config["minimum_segment_frames"])
                    else "REJECTED"
                )
                update = GateUpdate(state, wrist_step, self.trigger_family)
                self.trigger_family = None
                self.stable_count = 0
            else:
                update = GateUpdate("RECORDING", wrist_step, self.trigger_family)

        self.previous_pos = current_pos.copy()
        self.previous_scale = current_scale
        return update


