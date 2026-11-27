"""MediaPipe hand tracker compatible with legacy Solutions and Tasks APIs."""

from __future__ import annotations

import cv2 as cv
import mediapipe as mp
import numpy as np
import time
from pathlib import Path


class HandTracker:
    def __init__(
        self,
        max_hands: int = 1,
        min_detection_confidence: float = 0.85,
        min_tracking_confidence: float = 0.5,
        model_path: Path | str | None = None,
    ) -> None:
        self._legacy = hasattr(mp, "solutions")
        self._last_timestamp_ms = -1
        if self._legacy:
            self._hands_api = mp.solutions.hands
            self._hands = self._hands_api.Hands(
                static_image_mode=False,
                max_num_hands=max_hands,
                min_detection_confidence=min_detection_confidence,
                min_tracking_confidence=min_tracking_confidence,
            )
            self._draw = mp.solutions.drawing_utils
            self._styles = mp.solutions.drawing_styles
            self._landmarker = None
        else:
            if model_path is None:
                raise RuntimeError(
                    "MediaPipe Tasks requires hand_landmarker.task. Run "
                    "`python3 download_models.py` or pass model_path."
                )
            model_path = Path(model_path).resolve()
            if not model_path.exists():
                raise FileNotFoundError(
                    f"Missing MediaPipe model: {model_path}. "
                    "Run `python3 download_models.py`."
                )
            options = mp.tasks.vision.HandLandmarkerOptions(
                base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
                running_mode=mp.tasks.vision.RunningMode.VIDEO,
                num_hands=max_hands,
                min_hand_detection_confidence=min_detection_confidence,
                min_hand_presence_confidence=min_detection_confidence,
                min_tracking_confidence=min_tracking_confidence,
            )
            self._landmarker = mp.tasks.vision.HandLandmarker.create_from_options(options)
            self._hands = None

    def process(
        self,
        frame_bgr: np.ndarray,
        draw: bool = False,
        timestamp_ms: int | None = None,
    ) -> list[dict]:
        image_rgb = cv.cvtColor(frame_bgr, cv.COLOR_BGR2RGB)
        height, width = frame_bgr.shape[:2]
        hands: list[dict] = []

        if self._legacy:
            results = self._hands.process(image_rgb)
            detected = [item.landmark for item in results.multi_hand_landmarks or []]
            drawable = results.multi_hand_landmarks or []
        else:
            requested_timestamp = (
                time.monotonic_ns() // 1_000_000
                if timestamp_ms is None
                else int(timestamp_ms)
            )
            requested_timestamp = max(requested_timestamp, self._last_timestamp_ms + 1)
            self._last_timestamp_ms = requested_timestamp
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)
            results = self._landmarker.detect_for_video(mp_image, requested_timestamp)
            detected = results.hand_landmarks
            drawable = []

        for index, landmark_list in enumerate(detected):
            landmarks = np.asarray(
                [[lm.x, lm.y, lm.z] for lm in landmark_list], dtype=np.float32
            )
            pixel_x = np.asarray([int(lm.x * width) for lm in landmark_list])
            pixel_y = np.asarray([int(lm.y * height) for lm in landmark_list])
            xmin, xmax = int(pixel_x.min()), int(pixel_x.max())
            ymin, ymax = int(pixel_y.min()), int(pixel_y.max())
            hands.append(
                {
                    "landmarks": landmarks,
                    "bbox": np.asarray(
                        [xmin, ymin, xmax - xmin, ymax - ymin], dtype=np.int32
                    ),
                }
            )
            if draw and self._legacy:
                self._draw.draw_landmarks(
                    frame_bgr,
                    drawable[index],
                    self._hands_api.HAND_CONNECTIONS,
                    self._styles.get_default_hand_landmarks_style(),
                    self._styles.get_default_hand_connections_style(),
                )
            elif draw:
                for x, y in zip(pixel_x, pixel_y):
                    cv.circle(frame_bgr, (int(x), int(y)), 2, (0, 255, 0), -1)
        return hands

    def close(self) -> None:
        if self._legacy:
            self._hands.close()
        else:
            self._landmarker.close()

