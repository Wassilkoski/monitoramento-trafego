"""Entrada do monitor de tráfego. Execute a partir desta pasta."""

import argparse
import csv
import math
import os
import threading
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

import config

for thread_env in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[thread_env] = str(max(1, int(config.YOLO_CPU_THREADS)))

from calibrator import calibrate, load_calibration
from detector import VehicleDetector, YOLOVehicleDetector
from performance import set_current_thread_priority
from privacy import PrivacyRedactor, PrivacyWorker, apply_privacy_masks
from tracker import CentroidTracker
from passage_tracker import LanePassageTracker


def is_stream(source):
    return isinstance(source, str) and source.lower().startswith(("rtsp://", "http://", "https://"))


def set_windows_dpi_awareness():
    """Prevent Windows from scaling and clipping the OpenCV preview window."""
    if os.name != "nt":
        return
    try:
        import ctypes
        result = ctypes.windll.shcore.SetProcessDpiAwareness(2)
        if result == 0:
            return
    except (AttributeError, OSError):
        pass
    try:
        ctypes.windll.user32.SetProcessDPIAware()
    except (AttributeError, OSError, UnboundLocalError):
        pass


def webcam_index(source):
    """Retorna o índice de uma fonte webcam:<índice>, ou None para as demais."""
    if not isinstance(source, str) or not source.lower().startswith("webcam:"):
        return None
    try:
        index = int(source.split(":", 1)[1])
    except (ValueError, IndexError) as exc:
        raise ValueError(f"Índice de câmera USB inválido: {source}") from exc
    if index < 0:
        raise ValueError("O índice da câmera USB não pode ser negativo.")
    return index


class VideoSource:
    """Abstrai arquivo e stream; a lógica de análise não depende da origem."""
    def __init__(self, source):
        self.source = source
        self.webcam_index = webcam_index(source)
        self.webcam = self.webcam_index is not None
        self.live = is_stream(source) or self.webcam
        if isinstance(source, str) and source.lower().startswith("rtsp://"):
            # RTSP sobre TCP evita quadros H.264 corrompidos quando pacotes UDP
            # se perdem no Wi-Fi; timeouts curtos evitam travar ao desconectar.
            old_options = os.environ.get("OPENCV_FFMPEG_CAPTURE_OPTIONS")
            os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"
            try:
                self.capture = cv2.VideoCapture()
                self.capture.open(
                    source,
                    cv2.CAP_FFMPEG,
                    [
                        cv2.CAP_PROP_OPEN_TIMEOUT_MSEC,
                        int(config.RTSP_OPEN_TIMEOUT_MS),
                        cv2.CAP_PROP_READ_TIMEOUT_MSEC,
                        int(config.RTSP_READ_TIMEOUT_MS),
                    ],
                )
            finally:
                if old_options is None:
                    os.environ.pop("OPENCV_FFMPEG_CAPTURE_OPTIONS", None)
                else:
                    os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = old_options
        elif self.webcam:
            # Os números de câmera podem apontar para dispositivos diferentes
            # em cada backend. Mantemos o backend configurável e usamos MSMF
            # por padrão para abrir a câmera virtual do Camo no Windows.
            backend_name = str(getattr(config, "USB_CAMERA_BACKEND", "MSMF")).upper()
            backends = {
                "MSMF": cv2.CAP_MSMF,
                "DSHOW": cv2.CAP_DSHOW,
                "ANY": cv2.CAP_ANY,
            }
            if backend_name not in backends:
                raise ValueError(
                    "USB_CAMERA_BACKEND deve ser 'MSMF', 'DSHOW' ou 'ANY'."
                )
            self.capture = cv2.VideoCapture(
                self.webcam_index, backends[backend_name]
            )
            if not self.capture.isOpened():
                self.capture.release()
                raise RuntimeError(
                    f"Não foi possível abrir webcam:{self.webcam_index} "
                    f"com backend {backend_name}. Confira USB_CAMERA_INDEX e "
                    "USB_CAMERA_BACKEND em config.py."
                )
        else:
            decoder_threads = max(
                1, int(getattr(config, "VIDEO_DECODER_THREADS", 2))
            )
            if hasattr(cv2, "CAP_PROP_N_THREADS"):
                try:
                    self.capture = cv2.VideoCapture(
                        source,
                        cv2.CAP_FFMPEG,
                        [cv2.CAP_PROP_N_THREADS, decoder_threads],
                    )
                except (cv2.error, TypeError):
                    self.capture = cv2.VideoCapture(source)
                if not self.capture.isOpened():
                    self.capture.release()
                    self.capture = cv2.VideoCapture(source)
            else:
                self.capture = cv2.VideoCapture(source)
        if not self.capture.isOpened():
            raise RuntimeError(f"Não foi possível abrir a fonte de vídeo: {source}")
        if not self.live and hasattr(cv2, "CAP_PROP_ORIENTATION_AUTO"):
            try:
                self.capture.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
            except cv2.error:
                pass
        self.wall_start = time.time()
        fps = self.capture.get(cv2.CAP_PROP_FPS)
        self.frame_period = 1.0 / fps if math.isfinite(fps) and fps > 0 else 1.0 / 30.0
        self.last_timestamp = None
        self.last_display_timestamp = None
        self.display_frame_period = max(
            self.frame_period,
            1.0 / max(1, int(getattr(config, "MAX_DISPLAY_FPS", 30))),
        )
        self._latest_condition = None
        self._latest_frame = None
        self._latest_timestamp = None
        self._latest_sequence = 0
        self._delivered_sequence = 0
        self._reader_failed = False
        self._reader_error = None
        self._stop_reader = None
        self._reader_thread = None
        if self.live:
            # Keep OpenCV's internal queue short; the reader thread below drains
            # the stream continuously while inference consumes only the newest frame.
            self.capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            self._latest_condition = threading.Condition()
            self._stop_reader = threading.Event()
            self._reader_thread = threading.Thread(
                target=self._capture_live_frames,
                name="live-video-reader",
                daemon=True,
            )
            self._reader_thread.start()

    def _orient_live_frame(self, frame):
        rotation = int(getattr(config, "LIVE_ROTATION_DEGREES", 0)) % 360
        if rotation == 180:
            return cv2.rotate(frame, cv2.ROTATE_180)
        if rotation != 0:
            raise ValueError("LIVE_ROTATION_DEGREES aceita 0 ou 180 graus.")
        return frame

    def _capture_live_frames(self):
        while not self._stop_reader.is_set():
            ok, frame = self.capture.read()
            if not ok:
                with self._latest_condition:
                    self._reader_failed = True
                    self._latest_condition.notify_all()
                return

            # Record receive time before inference; frames skipped by the consumer
            # still leave accurate timestamps for line-crossing interpolation.
            timestamp = time.time() - self.wall_start
            frame = self._orient_live_frame(frame)
            with self._latest_condition:
                self._latest_frame = frame
                self._latest_timestamp = timestamp
                self._latest_sequence += 1
                self._latest_condition.notify_all()

    def start_reader(self):
        """Move file decoding off the GUI thread after the first frame is shown."""
        if self._reader_thread is not None:
            return
        self._latest_condition = threading.Condition()
        self._stop_reader = threading.Event()
        self._reader_failed = False
        self._reader_started_wall = time.perf_counter()
        self._reader_start_timestamp = self.last_timestamp or 0.0
        self._reader_thread = threading.Thread(
            target=self._capture_file_frames,
            name="file-video-reader",
            daemon=True,
        )
        self._reader_thread.start()

    def _capture_file_frames(self):
        """Decode at the preview rate while keeping the window thread unblocked."""
        try:
            while not self._stop_reader.is_set():
                if not self.capture.grab():
                    break
                timestamp = self.capture.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
                if (not math.isfinite(timestamp) or timestamp < 0 or
                        (self.last_timestamp is not None and timestamp <= self.last_timestamp)):
                    timestamp = (
                        0.0 if self.last_timestamp is None else
                        self.last_timestamp + self.frame_period
                    )
                self.last_timestamp = timestamp
                if (self.last_display_timestamp is not None and
                        timestamp - self.last_display_timestamp < self.display_frame_period * 0.90):
                    continue
                ok, frame = self.capture.retrieve()
                if not ok:
                    break
                self.last_display_timestamp = timestamp
                target_wall_time = self._reader_started_wall + max(
                    0.0, timestamp - self._reader_start_timestamp
                )
                delay = target_wall_time - time.perf_counter()
                if delay > 0 and self._stop_reader.wait(delay):
                    return
                with self._latest_condition:
                    self._latest_frame = frame
                    self._latest_timestamp = timestamp
                    self._latest_sequence += 1
                    self._latest_condition.notify_all()
        except Exception as exc:
            self._reader_error = exc
        finally:
            with self._latest_condition:
                self._reader_failed = True
                self._latest_condition.notify_all()

    def _read_file_frame_sync(self):
        while True:
            if not self.capture.grab():
                return None, None
            timestamp = self.capture.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
            if (not math.isfinite(timestamp) or timestamp < 0 or
                    (self.last_timestamp is not None and timestamp <= self.last_timestamp)):
                timestamp = (
                    0.0 if self.last_timestamp is None else
                    self.last_timestamp + self.frame_period
                )
            self.last_timestamp = timestamp
            if (self.last_display_timestamp is not None and
                    timestamp - self.last_display_timestamp < self.display_frame_period * 0.90):
                continue
            ok, frame = self.capture.retrieve()
            if not ok:
                return None, None
            self.last_display_timestamp = timestamp
            return frame, timestamp

    def read(self, timeout=None):
        if self.live or self._reader_thread is not None:
            if self.live and timeout is None:
                timeout = max(1.0, config.RTSP_READ_TIMEOUT_MS / 1000.0 + 0.5)
            elif timeout is None:
                timeout = 10.0
            with self._latest_condition:
                self._latest_condition.wait_for(
                    lambda: (
                        self._latest_sequence > self._delivered_sequence or
                        self._reader_failed or self._stop_reader.is_set()
                    ),
                    timeout=max(0.0, float(timeout)),
                )
                if self._latest_sequence <= self._delivered_sequence:
                    return None, None
                self._delivered_sequence = self._latest_sequence
                return self._latest_frame, self._latest_timestamp
        return self._read_file_frame_sync()

    @property
    def finished(self):
        return self._reader_failed

    def release(self):
        if self._reader_thread is not None:
            self._stop_reader.set()
            with self._latest_condition:
                self._latest_condition.notify_all()
            join_timeout = (
                config.RTSP_READ_TIMEOUT_MS / 1000.0 + 1.0
                if self.live else 3.0
            )
            self._reader_thread.join(timeout=join_timeout)
        self.capture.release()
        if self._reader_thread is not None and self._reader_thread.is_alive():
            self._reader_thread.join(timeout=1.0)


def signed_distance(point, line):
    """Distância orientada do ponto à reta que contém o segmento."""
    (x1, y1), (x2, y2) = line
    return (x2 - x1) * (point[1] - y1) - (y2 - y1) * (point[0] - x1)


def distance_to_line(point, line):
    (x1, y1), (x2, y2) = line
    length = math.hypot(x2 - x1, y2 - y1)
    return abs(signed_distance(point, line)) / length if length else float("inf")


def crossing_time(previous_point, point, previous_time, timestamp, line,
                  endpoint_tolerance_pixels=None):
    before = signed_distance(previous_point, line)
    after = signed_distance(point, line)
    if before == 0 and after == 0:
        return None
    if before * after > 0:
        return None
    line_length = math.hypot(line[1][0] - line[0][0], line[1][1] - line[0][1])
    if line_length == 0:
        return None
    # Exige que o objeto tenha saído da zona de incerteza da linha. Isso evita
    # contar oscilações de 1–2 pixels de uma caixa praticamente parada.
    tolerance = 3.0 * line_length
    if before == 0:
        if abs(after) < tolerance:
            return None
    elif after == 0:
        if abs(before) < tolerance:
            return None
    elif min(abs(before), abs(after)) < tolerance:
        return None
    if before == 0:
        fraction = 0.0
    elif after == 0:
        fraction = 1.0
    else:
        fraction = abs(before) / (abs(before) + abs(after))
    cross_x = previous_point[0] + fraction * (point[0] - previous_point[0])
    cross_y = previous_point[1] + fraction * (point[1] - previous_point[1])
    (x1, y1), (x2, y2) = line
    segment_length_sq = (x2 - x1) ** 2 + (y2 - y1) ** 2
    if segment_length_sq == 0:
        return None
    projection = ((cross_x - x1) * (x2 - x1) + (cross_y - y1) * (y2 - y1)) / segment_length_sq
    if endpoint_tolerance_pixels is None:
        endpoint_tolerance_pixels = float(getattr(
            config, "GATE_ENDPOINT_TOLERANCE_PIXELS", 0.0
        ))
    endpoint_margin = max(0.0, float(endpoint_tolerance_pixels)) / math.sqrt(segment_length_sq)
    if not -endpoint_margin <= projection <= 1.0 + endpoint_margin:
        return None
    # Interpola entre frames para estimar o instante em que o centróide cruzou a reta.
    crossed_at = previous_time + fraction * (timestamp - previous_time)
    crossing_point = (int(round(cross_x)), int(round(cross_y)))
    return crossed_at, crossing_point


def stable_gate_sample_pairs(samples, line, deadband_pixels=3.0):
    """Skip samples in the line deadband so the replay keeps a full crossing."""
    stable = None
    for sample in samples:
        if distance_to_line(sample[1], line) < deadband_pixels:
            continue
        if stable is not None:
            yield stable, sample
        stable = sample


def last_stable_gate_sample(samples, line, deadband_pixels=3.0):
    """Return the latest sample far enough from a gate to establish its side."""
    return next((sample for sample in reversed(samples)
                 if distance_to_line(sample[1], line) >= deadband_pixels), None)


def as_line(points):
    return tuple(tuple(map(int, p)) for p in points)


def scale_line(points, frame_shape, reference_size):
    reference_width, reference_height = reference_size
    frame_height, frame_width = frame_shape[:2]
    return tuple(
        (round(x * frame_width / reference_width),
         round(y * frame_height / reference_height))
        for x, y in points
    )


def scale_rect(rect, frame_shape, reference_size):
    reference_width, reference_height = reference_size
    frame_height, frame_width = frame_shape[:2]
    x, y, width, height = rect
    return (
        round(x * frame_width / reference_width),
        round(y * frame_height / reference_height),
        round(width * frame_width / reference_width),
        round(height * frame_height / reference_height),
    )


def draw_rounded_rect(image, top_left, bottom_right, color, radius=10, thickness=-1):
    """Desenha um retângulo com cantos arredondados usando primitivas OpenCV."""
    x1, y1 = map(int, top_left)
    x2, y2 = map(int, bottom_right)
    x1 = max(0, min(image.shape[1] - 1, x1))
    x2 = max(x1, min(image.shape[1] - 1, x2))
    y1 = max(0, min(image.shape[0] - 1, y1))
    y2 = max(y1, min(image.shape[0] - 1, y2))
    radius = max(0, min(int(radius), (x2 - x1) // 2, (y2 - y1) // 2))

    if radius == 0:
        cv2.rectangle(image, (x1, y1), (x2, y2), color, thickness, cv2.LINE_AA)
        return

    if thickness < 0:
        cv2.rectangle(image, (x1 + radius, y1), (x2 - radius, y2), color, -1)
        cv2.rectangle(image, (x1, y1 + radius), (x2, y2 - radius), color, -1)
        for center in (
            (x1 + radius, y1 + radius), (x2 - radius, y1 + radius),
            (x1 + radius, y2 - radius), (x2 - radius, y2 - radius),
        ):
            cv2.circle(image, center, radius, color, -1, cv2.LINE_AA)
        return

    cv2.line(image, (x1 + radius, y1), (x2 - radius, y1), color, thickness, cv2.LINE_AA)
    cv2.line(image, (x1 + radius, y2), (x2 - radius, y2), color, thickness, cv2.LINE_AA)
    cv2.line(image, (x1, y1 + radius), (x1, y2 - radius), color, thickness, cv2.LINE_AA)
    cv2.line(image, (x2, y1 + radius), (x2, y2 - radius), color, thickness, cv2.LINE_AA)
    for center, start, end in (
        ((x1 + radius, y1 + radius), 180, 270),
        ((x2 - radius, y1 + radius), 270, 360),
        ((x2 - radius, y2 - radius), 0, 90),
        ((x1 + radius, y2 - radius), 90, 180),
    ):
        cv2.ellipse(image, center, (radius, radius), 0, start, end,
                    color, thickness, cv2.LINE_AA)


def draw_glass_panel(frame, rect, accent, alpha=0.90, radius=12):
    """Aplica fundo escuro, contorno discreto e acento consistente ao painel."""
    x, y, width, height = rect
    x0, y0 = max(0, int(x)), max(0, int(y))
    x1 = min(frame.shape[1], int(x + width))
    y1 = min(frame.shape[0], int(y + height))
    if x1 - x0 < 4 or y1 - y0 < 4:
        return None

    panel = frame[y0:y1, x0:x1]
    overlay = panel.copy()
    bottom_right = (panel.shape[1] - 2, panel.shape[0] - 2)
    draw_rounded_rect(overlay, (1, 1), bottom_right, (20, 27, 34), radius, -1)
    cv2.addWeighted(overlay, alpha, panel, 1.0 - alpha, 0, panel)
    draw_rounded_rect(panel, (1, 1), bottom_right, (84, 96, 105), radius, 1)
    cv2.line(panel, (5, radius + 3), (5, panel.shape[0] - radius - 3),
             accent, 4, cv2.LINE_AA)
    cv2.circle(panel, (5, radius + 3), 2, accent, -1, cv2.LINE_AA)
    cv2.circle(panel, (5, panel.shape[0] - radius - 3), 2, accent, -1, cv2.LINE_AA)
    return panel


def draw_speedometer(frame, rect, title, speed_kmh, vehicle_count,
                     measurement_count, motorcycle_count, motorcycle_speed_kmh,
                     accent):
    """Desenha um velocímetro digital independente para uma faixa."""
    x, y, width, height = rect
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(frame.shape[1], x + width), min(frame.shape[0], y + height)
    if x1 - x0 < 140 or y1 - y0 < 90:
        return

    draw_glass_panel(frame, (x0, y0, x1 - x0, y1 - y0), accent, alpha=0.88, radius=12)
    panel = frame[y0:y1, x0:x1]

    narrow = panel.shape[1] <= 300
    medium = panel.shape[1] <= 430
    compact = panel.shape[0] <= 115
    pad = 12 if narrow or compact else 20
    title_scale = 0.46 if narrow else (0.44 if compact else 0.60)
    title_y = 24 if narrow else (21 if compact else 28)
    value_scale = 1.0 if narrow else (1.0 if compact else 1.55)
    value_y = 68 if narrow else (63 if compact else 91)
    unit_scale = 0.48 if narrow or compact else 0.68
    unit_y = value_y - 2 if narrow or compact else 88
    count_scale = 0.36 if narrow else (0.34 if compact else 0.45)
    if compact:
        count_y = panel.shape[0] - 6
        motorcycle_y = max(80, count_y - 19)
    elif narrow:
        count_y = panel.shape[0] - 17
        motorcycle_y = panel.shape[0] - 41
    else:
        count_y = panel.shape[0] - (18 if medium else 12)
        motorcycle_y = count_y - 24
    cv2.putText(panel, title.upper(), (pad, title_y), cv2.FONT_HERSHEY_SIMPLEX,
                title_scale, (231, 237, 240), 1, cv2.LINE_AA)
    value = "--" if speed_kmh is None else f"{speed_kmh:.1f}".replace(".", ",")
    cv2.putText(panel, value, (pad, value_y), cv2.FONT_HERSHEY_SIMPLEX,
                value_scale, (250, 250, 250), 2 if compact else 3, cv2.LINE_AA)
    value_width = cv2.getTextSize(
        value, cv2.FONT_HERSHEY_SIMPLEX, value_scale,
        2 if compact else 3,
    )[0][0]
    cv2.putText(panel, "km/h", (pad + value_width + 10, unit_y),
                cv2.FONT_HERSHEY_SIMPLEX, unit_scale,
                (200, 210, 216), 1 if compact else 2, cv2.LINE_AA)
    motorcycle_speed = (
        "--" if motorcycle_speed_kmh is None
        else f"{motorcycle_speed_kmh:.1f}".replace(".", ",")
    )
    cv2.putText(
        panel, f"MOTOS {motorcycle_count:03d}  |  {motorcycle_speed} km/h",
        (pad, motorcycle_y), cv2.FONT_HERSHEY_SIMPLEX,
        count_scale, (235, 204, 142), 1, cv2.LINE_AA,
    )
    cv2.putText(panel, f"{vehicle_count} PASSAGENS  |  {measurement_count} MEDIDAS",
                (pad, count_y), cv2.FONT_HERSHEY_SIMPLEX,
                count_scale, (183, 195, 204), 1, cv2.LINE_AA)

    # Escala semicircular de 0–160 km/h com divisões de 20 km/h.
    cx = panel.shape[1] - (54 if narrow else (52 if compact else (84 if medium else 100)))
    cy = panel.shape[0] - (8 if narrow or medium else (8 if compact else 12))
    if narrow:
        radius = min(48, max(38, panel.shape[0] // 4))
    elif compact:
        radius = min(40, max(30, panel.shape[0] // 2 + 2))
    else:
        radius = min(76, max(44, panel.shape[0] // 2 + 4))
    value_ratio = None if speed_kmh is None else max(0.0, min(1.0, speed_kmh / 160.0))
    previous = None
    for degree in range(180, -1, -4):
        angle = math.radians(degree)
        point = (int(cx + radius * math.cos(angle)), int(cy - radius * math.sin(angle)))
        ratio_at_segment = (180 - degree) / 180.0
        color = accent if value_ratio is not None and ratio_at_segment <= value_ratio else (92, 102, 110)
        if previous is not None:
            cv2.line(panel, previous, point, color,
                     2 if narrow or compact else 4, cv2.LINE_AA)
        previous = point

    for tick in range(0, 161, 20):
        angle = math.pi * (1.0 - tick / 160.0)
        outer = (int(cx + radius * math.cos(angle)), int(cy - radius * math.sin(angle)))
        inner_radius = radius - (7 if narrow else (6 if compact else 10))
        inner = (int(cx + inner_radius * math.cos(angle)),
                 int(cy - inner_radius * math.sin(angle)))
        cv2.line(panel, inner, outer, (220, 226, 230), 1, cv2.LINE_AA)

    if value_ratio is not None:
        angle = math.pi * (1.0 - value_ratio)
        inset = 9 if narrow or compact else 15
        tip = (int(cx + (radius - inset) * math.cos(angle)),
               int(cy - (radius - inset) * math.sin(angle)))
        cv2.line(panel, (cx, cy), tip, accent,
                 2 if narrow or compact else 3, cv2.LINE_AA)
        cv2.circle(panel, (cx, cy), 3 if narrow or compact else 5,
                   (245, 245, 245), -1, cv2.LINE_AA)


def classify_lane(bbox, frame_shape):
    """Classifica uma vez por veículo usando os polígonos desenhados pelo usuário."""
    x, y, width, height = bbox
    lane_y = min(
        frame_shape[0] - 1,
        y + int(height * float(getattr(
            config, "LANE_CLASSIFICATION_POINT_FRACTION", 0.72
        ))),
    )
    lane_point = (x + width // 2, lane_y)
    frame_height, frame_width = frame_shape[:2]
    x0, y0, ref_width, ref_height = config.LANE_REFERENCE_REGION
    scores = {}
    for lane, screen_points in config.LANE_POLYGONS.items():
        points = np.asarray([
            (round((px - x0) * frame_width / ref_width),
             round((py - y0) * frame_height / ref_height))
            for px, py in screen_points
        ], dtype=np.int32).reshape((-1, 1, 2))
        scores[lane] = cv2.pointPolygonTest(points, lane_point, True)
    if not scores:
        return None
    ranked_lanes = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    best_lane, best_score = ranked_lanes[0]
    lane_margin = float(getattr(config, "LANE_MIN_INTERIOR_MARGIN_PIXELS", 0.0))
    if best_score < lane_margin:
        return None
    if (len(ranked_lanes) > 1 and ranked_lanes[1][1] >= lane_margin and
            best_score - ranked_lanes[1][1] < config.LANE_AMBIGUITY_MARGIN_PIXELS):
        return None
    return best_lane


def trajectory_motion(samples, timestamp):
    """Confirma movimento com deslocamento contínuo, não com jitter da caixa."""
    window = float(getattr(config, "MOTION_HISTORY_SECONDS", 1.4))
    recent = [sample for sample in samples if timestamp - sample[0] <= window]
    if len(recent) < 2:
        return False, 0.0
    duration = recent[-1][0] - recent[0][0]
    minimum_window = float(getattr(config, "MOTION_MIN_WINDOW_SECONDS", 0.65))
    if len(recent) == 2:
        minimum_window = min(minimum_window, 0.20)
    if duration < minimum_window:
        return False, 0.0

    times = np.asarray([sample[0] - recent[0][0] for sample in recent], dtype=np.float32)
    raw_points = np.asarray([sample[1] for sample in recent], dtype=np.float32)
    # A three-sample median removes single-frame detector/box jumps. This lets
    # us lower the movement threshold enough to retain distant vehicles while
    # still rejecting most parked-car jitter.
    if len(raw_points) >= 3:
        padded = np.vstack((raw_points[0], raw_points, raw_points[-1]))
        points = np.asarray([
            np.median(padded[index:index + 3], axis=0)
            for index in range(len(raw_points))
        ], dtype=np.float32)
    else:
        points = raw_points
    design = np.column_stack((times, np.ones_like(times)))
    coefficients, *_ = np.linalg.lstsq(design, points, rcond=None)
    velocity = coefficients[0]
    speed = float(np.linalg.norm(velocity))
    fitted = design @ coefficients
    fit_error = float(np.sqrt(np.mean(np.sum((points - fitted) ** 2, axis=1))))

    displacement = float(np.linalg.norm(points[-1] - points[0]))
    steps = np.diff(points, axis=0)
    step_lengths = np.linalg.norm(steps, axis=1)
    direction = velocity / max(speed, 1e-6)
    relevant = step_lengths >= 2.0
    if not np.any(relevant):
        return False, speed
    forward_steps = np.sum((steps[relevant] @ direction) >= 0.2 * step_lengths[relevant])
    directional_coherence = float(forward_steps / np.count_nonzero(relevant))
    path_length = float(step_lengths.sum())
    path_efficiency = displacement / max(path_length, 1e-6)

    moving = (
        displacement >= float(getattr(config, "MOTION_MIN_DISPLACEMENT_PIXELS", 32)) and
        speed >= float(getattr(config, "MOTION_MIN_SPEED_PIXELS_PER_SECOND", 30.0)) and
        directional_coherence >= float(getattr(config, "MOTION_MIN_DIRECTIONAL_COHERENCE", 0.72)) and
        path_efficiency >= float(getattr(config, "MOTION_MIN_PATH_EFFICIENCY", 0.58)) and
        fit_error <= float(getattr(config, "MOTION_MAX_FIT_ERROR_PIXELS", 18.0))
    )
    # If inference skips frames, two strong, directionally consistent samples
    # can still confirm a fast vehicle before it clears both speed gates.
    if len(recent) == 2:
        moving = moving and displacement >= 22.0 and speed >= 20.0
    return moving, speed


def save_traffic_event(source, session_started_at, timestamp, track_id,
                       vehicle_type, lane, event, gate="", speed_kmh=None):
    """Append a confirmed passage or speed result to the project CSV."""
    path = Path(config.TRAFFIC_DATA_FILE)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists() or path.stat().st_size == 0
    with path.open("a", newline="", encoding="utf-8-sig") as data_file:
        writer = csv.writer(data_file)
        if write_header:
            writer.writerow((
                "sessao", "fonte", "tempo_video_s", "id_rastreamento",
                "tipo", "faixa", "evento", "portao", "velocidade_km_h",
            ))
        writer.writerow((
            session_started_at, str(source), f"{timestamp:.3f}", track_id,
            vehicle_type, lane, event, gate,
            "" if speed_kmh is None else f"{speed_kmh:.1f}",
        ))


def show_startup_splash(reference_frame, message):
    """Keep the window responsive without exposing an unredacted frame."""
    height, width = reference_frame.shape[:2]
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    text_size = cv2.getTextSize(message, cv2.FONT_HERSHEY_SIMPLEX, 0.85, 2)[0]
    origin = (max(20, (width - text_size[0]) // 2), max(60, height // 2))
    cv2.putText(canvas, message, origin, cv2.FONT_HERSHEY_SIMPLEX,
                0.85, (235, 240, 245), 2, cv2.LINE_AA)
    if config.DISPLAY_SCALE != 1.0:
        canvas = cv2.resize(
            canvas, None, fx=config.DISPLAY_SCALE, fy=config.DISPLAY_SCALE
        )
    cv2.imshow(config.WINDOW_NAME, canvas)
    return cv2.waitKey(1) & 0xFF


def overlaps_neighboring_vehicle(track_id, objects, minimum_ratio):
    """Detect when this vehicle's box is materially occluded by another track.

    The overlap is normalized by the target box area so a parked vehicle can be
    protected from a passing vehicle whose detector box briefly shifts or grows.
    """
    target = objects.get(track_id)
    if target is None:
        return False
    x, y, width, height = target["bbox"]
    target_area = max(1, width * height)
    for other_id, other in objects.items():
        if other_id == track_id:
            continue
        ox, oy, other_width, other_height = other["bbox"]
        overlap_width = max(0, min(x + width, ox + other_width) - max(x, ox))
        overlap_height = max(0, min(y + height, oy + other_height) - max(y, oy))
        if overlap_width * overlap_height / target_area >= minimum_ratio:
            return True
    return False


def update_person_motion(person_objects, motion_by_id, timestamp):
    """Smooth person boxes and estimate motion for current-frame head masks."""
    for track_id, person in person_objects.items():
        bbox = np.asarray(person["bbox"], dtype=np.float32)
        previous = motion_by_id.get(track_id)
        if previous is None:
            velocity = np.zeros(4, dtype=np.float32)
        else:
            dt = timestamp - previous["timestamp"]
            if dt <= 1e-3 or dt > 1.0:
                velocity = np.zeros(4, dtype=np.float32)
            else:
                measured = (bbox - previous["bbox"]) / dt
                velocity = 0.35 * previous["velocity"] + 0.65 * measured
        motion_by_id[track_id] = {
            "bbox": bbox, "velocity": velocity, "timestamp": timestamp,
        }


def box_iou_xywh(first, second):
    """Intersection over union for two (x, y, width, height) boxes."""
    x1, y1, width1, height1 = first
    x2, y2, width2, height2 = second
    overlap_width = max(0, min(x1 + width1, x2 + width2) - max(x1, x2))
    overlap_height = max(0, min(y1 + height1, y2 + height2) - max(y1, y2))
    intersection = overlap_width * overlap_height
    union = width1 * height1 + width2 * height2 - intersection
    return intersection / max(1, union)


def assign_fallback_vehicle_ids(detections, tracker):
    """Keep vehicle detections usable when ByteTrack returns no ID yet."""
    tracked_boxes = [
        detection["bbox"] for detection in detections
        if detection.get("track_id") is not None and
        detection.get("label") != "PESSOA"
    ]
    untracked = []
    untracked_boxes = []
    for index, detection in enumerate(detections):
        if (detection.get("track_id") is not None or
                detection.get("label") == "PESSOA"):
            continue
        box = detection["bbox"]
        duplicate = any(
            box_iou_xywh(box, existing) >= 0.80
            for existing in tracked_boxes + untracked_boxes
        )
        if not duplicate:
            untracked.append((index, detection))
            untracked_boxes.append(box)

    active = tracker.update([
        {"centroid": detection["centroid"], "bbox": detection["bbox"]}
        for _, detection in untracked
    ])
    available = {
        object_id for object_id, obj in active.items()
        if obj["disappeared"] == 0
    }
    # CentroidTracker's current objects carry the exact bbox/centroid assigned
    # in update(), which gives us a one-to-one detection-to-ID mapping here.
    for detection_index, detection in untracked:
        match = next((
            object_id for object_id in available
            if active[object_id]["bbox"] == detection["bbox"] and
            active[object_id]["centroid"] == detection["centroid"]
        ), None)
        if match is not None:
            detection["track_id"] = 100_000_000 + match
            available.remove(match)


def privacy_vehicle_candidates(objects, motion_by_id, timestamp, frame_shape,
                               people=None, people_motion_by_id=None):
    """Return current vehicle boxes and person boxes for privacy masking."""
    if config.DETECTOR_BACKEND.lower() != "yolo":
        return []
    frame_height, frame_width = frame_shape[:2]
    candidates = []

    for track_id, obj in objects.items():
        if obj.get("disappeared", 0) > config.PRIVACY_TRACK_GRACE_FRAMES:
            continue
        motion = motion_by_id.get(track_id)
        if motion is not None:
            age = max(0.0, timestamp - motion["timestamp"])
            bbox = motion["bbox"].copy()
            if (motion["state"] == "MOVING" and
                    age <= float(getattr(
                        config, "DISPLAY_MOVING_TRACK_MAX_AGE_SECONDS", 1.0
                    ))):
                bbox += motion["velocity"] * min(
                    age, config.DISPLAY_BOX_PREDICTION_MAX_SECONDS
                )
        else:
            bbox = np.asarray(obj["bbox"], dtype=np.float32)
        x, y, width, height = np.rint(bbox).astype(int)
        x = max(0, min(frame_width - 1, x))
        y = max(0, min(frame_height - 1, y))
        width = max(1, min(frame_width - x, width))
        height = max(1, min(frame_height - y, height))
        candidates.append({
            "track_id": track_id,
            "bbox": (x, y, width, height),
            "kind": "vehicle",
        })

    for track_id, person in (people or {}).items():
        if track_id is None:
            continue
        person_motion = (people_motion_by_id or {}).get(track_id)
        if person_motion is None:
            bbox = np.asarray(person["bbox"], dtype=np.float32)
        else:
            age = max(0.0, timestamp - person_motion["timestamp"])
            bbox = person_motion["bbox"].copy()
            if age <= 0.6:
                bbox += person_motion["velocity"] * min(age, 0.45)
        x, y, width, height = np.rint(bbox).astype(int)
        x = max(0, min(frame_width - 1, x))
        y = max(0, min(frame_height - 1, y))
        width = max(1, min(frame_width - x, width))
        height = max(1, min(frame_height - y, height))
        candidates.append({
            "track_id": track_id,
            "bbox": (x, y, width, height),
            "kind": "person",
        })
    return candidates


class DetectionWorker:
    """Runs inference asynchronously so drawing the video never waits for YOLO."""

    def __init__(self, detector, min_interval_seconds=0.0):
        self.detector = detector
        self.min_interval_seconds = max(0.0, float(min_interval_seconds))
        self.post_inference_cooldown_seconds = (
            max(0.0, float(config.YOLO_POST_INFERENCE_COOLDOWN_SECONDS))
            if self.min_interval_seconds > 0 else 0.0
        )
        self._condition = threading.Condition()
        self._input_sequence = 0
        self._input = None
        self._result = None
        self._error = None
        self._stopping = False
        self._thread = threading.Thread(
            target=self._run, name="vehicle-inference", daemon=True
        )

    def start(self):
        self._thread.start()

    def submit(self, frame, timestamp):
        with self._condition:
            self._input_sequence += 1
            # Keep only the newest decoded frame to prevent inference lag from
            # building an unbounded queue behind real-time playback.
            self._input = (self._input_sequence, frame, float(timestamp))
            self._condition.notify()

    def latest_result(self):
        with self._condition:
            if self._error is not None:
                raise RuntimeError(f"Falha no detector: {self._error}") from self._error
            return self._result

    def _run(self):
        # Keep vehicle inference ahead of privacy scans on CPU-only machines;
        # privacy runs at low priority and cannot starve gate-crossing updates.
        set_current_thread_priority(0)
        processed_sequence = 0
        next_run_at = 0.0
        while True:
            with self._condition:
                self._condition.wait_for(
                    lambda: self._stopping or self._input_sequence > processed_sequence
                )
                if self._stopping:
                    return
                while self.min_interval_seconds and time.perf_counter() < next_run_at:
                    self._condition.wait(timeout=next_run_at - time.perf_counter())
                    if self._stopping:
                        return
                sequence, frame, timestamp = self._input
                processed_sequence = sequence
                next_run_at = time.perf_counter() + self.min_interval_seconds

            try:
                detections, _ = self.detector.detect(frame)
            except Exception as exc:
                with self._condition:
                    self._error = exc
                    self._condition.notify_all()
                return

            cooldown_until = (
                time.perf_counter() + self.post_inference_cooldown_seconds
            )
            next_run_at = max(next_run_at, cooldown_until)

            with self._condition:
                self._result = (sequence, detections, timestamp)
                self._condition.notify_all()

    def stop(self):
        with self._condition:
            self._stopping = True
            self._condition.notify_all()
        if self._thread.is_alive():
            self._thread.join(timeout=5.0)


def main():
    set_current_thread_priority(1)
    set_windows_dpi_awareness()
    parser = argparse.ArgumentParser(description="Contagem e estimativa de velocidade de veículos.")
    parser.add_argument("--source", default=config.VIDEO_SOURCE,
                        help="Caminho de arquivo ou URL RTSP/HTTP; substitui VIDEO_SOURCE.")
    parser.add_argument("--recalibrate", action="store_true", help="Força a calibração antes de iniciar.")
    args = parser.parse_args()

    video = VideoSource(args.source)
    inference_worker = None
    privacy_worker = None
    try:
        first_frame, first_timestamp = video.read()
        if first_frame is None:
            raise RuntimeError("A fonte abriu, mas não forneceu um primeiro frame.")

        # Create and size the OpenCV window once to avoid visible automatic
        # resizing while the video and privacy workers are starting.
        display_width = max(320, round(first_frame.shape[1] * config.DISPLAY_SCALE))
        display_height = max(240, round(first_frame.shape[0] * config.DISPLAY_SCALE))
        cv2.namedWindow(config.WINDOW_NAME, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(config.WINDOW_NAME, display_width, display_height)

        calibration_path = Path(config.CALIBRATION_FILE)
        needs_calibration = config.FORCE_RECALIBRATE or args.recalibrate or not calibration_path.exists()
        if needs_calibration:
            calibration = calibrate(first_frame, calibration_path)
        else:
            calibration = load_calibration(calibration_path)
        line_a, line_b = as_line(calibration["line_a"]), as_line(calibration["line_b"])
        distance_m = float(calibration["distance_m"])

        if config.DETECTOR_BACKEND.lower() == "yolo":
            detector = YOLOVehicleDetector(
                model_path=config.YOLO_MODEL,
                tracker=config.YOLO_TRACKER,
                confidence=config.YOLO_CONFIDENCE,
                image_size=config.YOLO_IMAGE_SIZE,
                classes=config.YOLO_DETECTION_CLASSES,
                roi_points=config.ROAD_ROI_POINTS,
                roi_reference_size=config.ROAD_ROI_REFERENCE_SIZE,
                lane_polygons=config.LANE_POLYGONS,
                lane_reference_region=config.LANE_REFERENCE_REGION,
                cpu_threads=config.YOLO_CPU_THREADS,
            )
            fallback_vehicle_tracker = CentroidTracker(
                config.TRACKER_MAX_DISTANCE,
                max(config.TRACKER_MAX_DISAPPEARED, 30),
            )
            tracker = None  # Os IDs são mantidos pelo ByteTrack.
        else:
            detector = VehicleDetector(
                min_area=config.MIN_CONTOUR_AREA,
                history=config.MOG2_HISTORY,
                var_threshold=config.MOG2_VAR_THRESHOLD,
                detect_shadows=config.MOG2_DETECT_SHADOWS,
                kernel_size=config.MORPH_KERNEL_SIZE,
                roi_points=config.ROAD_ROI_POINTS,
                roi_reference_size=config.ROAD_ROI_REFERENCE_SIZE,
            )
            tracker = CentroidTracker(config.TRACKER_MAX_DISTANCE, config.TRACKER_MAX_DISAPPEARED)
            fallback_vehicle_tracker = None

        passage_tracker = LanePassageTracker(
            max_gate_travel_seconds=config.MAX_GATE_TRAVEL_SECONDS,
            min_speed_kmh=config.MIN_MEASURABLE_SPEED_KMH,
            max_speed_kmh=config.MAX_MEASURABLE_SPEED_KMH,
            same_track_duplicate_window_seconds=(
                config.GATE_SAME_TRACK_DUPLICATE_SECONDS
            ),
        )
        lane_by_id = {}
        lane_votes_by_id = {}
        lane_counts = {"DIREITA": 0, "ESQUERDA": 0}
        lane_speed_counts = {"DIREITA": 0, "ESQUERDA": 0}
        lane_last_speed = {"DIREITA": None, "ESQUERDA": None}
        lane_motorcycle_counts = {"DIREITA": 0, "ESQUERDA": 0}
        lane_motorcycle_last_speed = {"DIREITA": None, "ESQUERDA": None}
        all_motorcycles = 0

        def update_lane_for_track(object_id, obj):
            lane = lane_by_id.get(object_id)
            if lane is not None:
                return lane, False
            candidate = obj.get("lane")
            if candidate not in lane_counts:
                candidate = classify_lane(obj["bbox"], frame.shape)
            if candidate not in lane_counts:
                return None, False
            votes = lane_votes_by_id.get(object_id)
            if votes is None:
                votes = deque(maxlen=max(
                    3, int(getattr(config, "LANE_CLASSIFICATION_WINDOW", 5))
                ))
                lane_votes_by_id[object_id] = votes
            votes.append(candidate)
            required_votes = max(
                2, int(getattr(config, "LANE_CLASSIFICATION_MIN_VOTES", 3))
            )
            counts = {name: votes.count(name) for name in lane_counts}
            winner = max(counts, key=counts.get)
            if counts[winner] < required_votes:
                return None, False
            lane_by_id[object_id] = winner
            return winner, True

        lane_gate_lines = {
            lane: {"A": line_a, "B": line_b} for lane in lane_counts
        }
        for lane, overrides in config.LANE_SPEED_LINE_OVERRIDES.items():
            if lane in lane_gate_lines:
                lane_gate_lines[lane] = {
                    gate: scale_line(
                        points, first_frame.shape, config.LANE_SPEED_LINE_REFERENCE_SIZE
                    )
                    for gate, points in overrides.items()
                }
        last_points = {
            lane: {gate: {} for gate in gates}
            for lane, gates in lane_gate_lines.items()
        }
        all_crossings = 0
        session_started_at = datetime.now().astimezone().isoformat(timespec="seconds")
        video_start = first_timestamp
        frame = first_frame
        timestamp = first_timestamp

        objects = {}
        person_objects = {}
        person_motion_by_id = {}
        motion_by_id = {}
        last_detection_sequence = 0
        last_inference_input_timestamp = None
        last_privacy_submission_key = None
        inference_interval = (
            config.YOLO_MIN_INFERENCE_INTERVAL_SECONDS
            if config.DETECTOR_BACKEND.lower() == "yolo" else 0.0
        )
        inference_worker = DetectionWorker(detector, inference_interval)

        def register_confirmed_crossing(object_id, lane, gate, old_point,
                                        old_timestamp, point, current_timestamp, obj):
            nonlocal all_crossings, all_motorcycles
            crossing = crossing_time(
                old_point, point, old_timestamp, current_timestamp,
                lane_gate_lines[lane][gate],
            )
            if crossing is None:
                return None
            crossed_at, crossing_point = crossing
            result = passage_tracker.register_crossing(
                track_id=object_id, lane=lane, gate=gate,
                timestamp=crossed_at, point=crossing_point,
                direction_x=point[0] - old_point[0],
                distance_m=distance_m,
                vehicle_type=obj.get("label", "VEICULO"),
            )
            print(
                f"[gate] lane={lane} gate={gate} id={object_id} "
                f"t={crossed_at:.3f}s point={crossing_point} "
                f"new={result['new_passage']}",
                flush=True,
            )
            if result["new_passage"]:
                all_crossings += 1
                lane_counts[lane] += 1
                vehicle_type = obj.get("label", "VEICULO")
                if vehicle_type == "MOTO":
                    all_motorcycles += 1
                    lane_motorcycle_counts[lane] += 1
                save_traffic_event(
                    video.source, session_started_at, crossed_at, object_id,
                    vehicle_type, lane, "passagem", gate,
                )
                print(
                    f"[vehicle] lane={lane} type={vehicle_type} "
                    f"id={object_id} t={crossed_at:.3f}s",
                    flush=True,
                )
            if result["speed_kmh"] is not None:
                print(
                    f"[speed] lane={lane} id={object_id} "
                    f"speed={result['speed_kmh']:.1f}km/h "
                    f"times={passage_tracker.status_for_track(object_id)}",
                    flush=True,
                )
                lane_last_speed[lane] = result["speed_kmh"]
                lane_speed_counts[lane] += 1
                if obj.get("label") == "MOTO":
                    lane_motorcycle_last_speed[lane] = result["speed_kmh"]
                save_traffic_event(
                    video.source, session_started_at, crossed_at, object_id,
                    obj.get("label", "VEICULO"), lane,
                    "velocidade_medida", gate, result["speed_kmh"],
                )
            return crossing

        def infer_lane_from_gate_crossings(samples):
            """Use a lane-specific gate when polygon classification is ambiguous."""
            crossed_lanes = set()
            for candidate_lane, gates in lane_gate_lines.items():
                for line in gates.values():
                    for old_sample, new_sample in stable_gate_sample_pairs(samples, line):
                        elapsed = new_sample[0] - old_sample[0]
                        displacement = math.hypot(
                            new_sample[1][0] - old_sample[1][0],
                            new_sample[1][1] - old_sample[1][1],
                        )
                        if elapsed <= 0:
                            continue
                        if displacement < config.GATE_EVIDENCE_MIN_DISPLACEMENT_PIXELS:
                            continue
                        if (displacement / elapsed <
                                config.GATE_EVIDENCE_MIN_SPEED_PIXELS_PER_SECOND):
                            continue
                        if crossing_time(
                            old_sample[1], new_sample[1],
                            old_sample[0], new_sample[0], line,
                            endpoint_tolerance_pixels=(
                                config.GATE_EVIDENCE_ENDPOINT_TOLERANCE_PIXELS
                            ),
                        ) is not None:
                            crossed_lanes.add(candidate_lane)
                            break
                    if candidate_lane in crossed_lanes:
                        break
            return next(iter(crossed_lanes)) if len(crossed_lanes) == 1 else None

        inference_worker.start()
        if config.PRIVACY_REDACTION_ENABLED:
            redactor = PrivacyRedactor(
                face_model_path=config.PRIVACY_FACE_MODEL,
                plate_model_path=config.PRIVACY_PLATE_MODEL,
                face_confidence=config.PRIVACY_FACE_CONFIDENCE,
                plate_confidence=config.PRIVACY_PLATE_CONFIDENCE,
                face_max_width=config.PRIVACY_FACE_MAX_WIDTH,
                plate_image_size=config.PRIVACY_PLATE_IMAGE_SIZE,
                max_plate_crops=config.PRIVACY_MAX_PLATE_CROPS,
                plate_scan_interval_seconds=(
                    config.PRIVACY_PLATE_SCAN_INTERVAL_SECONDS
                ),
                face_scan_interval_seconds=(
                    config.PRIVACY_FACE_SCAN_INTERVAL_SECONDS
                ),
            )
            privacy_worker = PrivacyWorker(
                redactor,
                config.PRIVACY_UPDATE_INTERVAL_SECONDS,
                config.PRIVACY_POST_INFERENCE_COOLDOWN_SECONDS,
            )
            privacy_worker.start()
        video.start_reader()

        while frame is not None:
            if timestamp != last_inference_input_timestamp:
                inference_worker.submit(frame, timestamp)
                last_inference_input_timestamp = timestamp
            inference_result = inference_worker.latest_result()
            if inference_result is None and last_detection_sequence == 0:
                if show_startup_splash(
                    frame, "CARREGANDO DETECTOR DE VEICULOS..."
                ) in (27, ord("q")):
                    break
                time.sleep(0.005)
                continue
            if inference_result is not None and inference_result[0] != last_detection_sequence:
                last_detection_sequence, detections, detection_timestamp = inference_result
                if fallback_vehicle_tracker is not None:
                    assign_fallback_vehicle_ids(
                        detections, fallback_vehicle_tracker
                    )
                if tracker is not None:
                    objects = tracker.update(detections)
                    person_objects = {}
                else:
                    tracked_objects = {
                        d["track_id"]: {
                            "centroid": d["centroid"], "bbox": d["bbox"],
                            "disappeared": 0, "label": d["label"],
                            "lane": d["lane"], "count_point": d["count_point"],
                        }
                        for d in detections if d["track_id"] is not None
                    }
                    person_objects = {
                        track_id: obj for track_id, obj in tracked_objects.items()
                        if obj.get("label") == "PESSOA"
                    }
                    update_person_motion(
                        person_objects, person_motion_by_id, detection_timestamp
                    )
                    objects = {
                        track_id: obj for track_id, obj in tracked_objects.items()
                        if obj.get("label") != "PESSOA"
                    }

                for object_id, obj in objects.items():
                    if obj["disappeared"] > 0:
                        continue
                    bbox_now = np.asarray(obj["bbox"], dtype=np.float32)
                    motion_point = obj.get("count_point") or obj.get("centroid")
                    if motion_point is None:
                        motion_point = (
                            bbox_now[0] + bbox_now[2] / 2,
                            bbox_now[1] + bbox_now[3] - 2,
                        )
                    # Use the wheel/road contact point for motion confirmation;
                    # box-height changes on parked cars then have less influence.
                    center = np.asarray(motion_point, dtype=np.float32)
                    previous = motion_by_id.get(object_id)
                    prior_motion_state = (
                        previous.get("state") if previous is not None else None
                    )
                    # When two vehicle boxes overlap, detector jitter on a parked
                    # car can look like motion. Keep that track's baseline current
                    # until the overlap clears; the other, already-moving car is
                    # still tracked and drawn normally.
                    if (
                        overlaps_neighboring_vehicle(
                            object_id, objects,
                            config.MOTION_OCCLUSION_OVERLAP_RATIO,
                        ) and (previous is None or previous["state"] != "MOVING")
                    ):
                        state = previous["state"] if previous else "CHECKING"
                        samples = list(previous.get("samples", [])) if previous else []
                        if samples and detection_timestamp - samples[-1][0] > config.MOTION_TRACK_RESET_SECONDS:
                            samples = []
                        samples.append((detection_timestamp, tuple(center)))
                        samples = [
                            sample for sample in samples
                            if detection_timestamp - sample[0] <= config.MOTION_HISTORY_SECONDS
                        ]
                        gate_samples = list(previous.get("gate_samples", [])) if previous else []
                        if gate_samples and detection_timestamp - gate_samples[-1][0] > config.MOTION_TRACK_RESET_SECONDS:
                            gate_samples = []
                        gate_samples.append((detection_timestamp, tuple(center)))
                        gate_samples = [
                            sample for sample in gate_samples
                            if detection_timestamp - sample[0] <= config.LANE_GATE_REPLAY_SECONDS
                        ]
                        confirmed_motion, _ = trajectory_motion(
                            samples, detection_timestamp
                        )
                        motion = {
                            "bbox": bbox_now, "center": center,
                            "timestamp": detection_timestamp,
                            "velocity": np.zeros(4, dtype=np.float32),
                            "state": "CHECKING" if confirmed_motion else state,
                            "samples": samples,
                            "gate_samples": gate_samples,
                            "label": obj.get("label", "VEICULO"),
                            "last_motion_evidence": (
                                previous.get("last_motion_evidence", detection_timestamp)
                                if previous else detection_timestamp
                            ),
                        }
                        motion_by_id[object_id] = motion
                        if not confirmed_motion:
                            for lane_gates in last_points.values():
                                for gate_points in lane_gates.values():
                                    gate_points.pop(object_id, None)
                            continue
                        # A coherent trajectory can still promote a moving car
                        # while it overlaps a parked or neighboring vehicle.
                        previous = motion

                    reset_motion = (
                        previous is None or
                        detection_timestamp - previous["timestamp"] > config.MOTION_TRACK_RESET_SECONDS
                    )
                    if reset_motion:
                        velocity = np.zeros(4, dtype=np.float32)
                        gate_samples = [(detection_timestamp, tuple(center))]
                        motion = {
                            "bbox": bbox_now, "center": center,
                            "timestamp": detection_timestamp, "velocity": velocity,
                            "state": "CHECKING",
                            "samples": [(detection_timestamp, tuple(center))],
                            "gate_samples": gate_samples,
                            "label": obj.get("label", "VEICULO"),
                            "last_motion_evidence": detection_timestamp,
                        }
                    else:
                        dt = detection_timestamp - previous["timestamp"]
                        measured = (
                            (bbox_now - previous["bbox"]) / dt
                            if dt > 1e-3 else previous["velocity"]
                        )
                        velocity = 0.55 * previous["velocity"] + 0.45 * measured
                        state = previous["state"]
                        samples = list(previous.get("samples", []))
                        if samples and detection_timestamp - samples[-1][0] > config.MOTION_TRACK_RESET_SECONDS:
                            samples = []
                            state = "CHECKING"
                        samples.append((detection_timestamp, tuple(center)))
                        samples = [
                            sample for sample in samples
                            if detection_timestamp - sample[0] <= config.MOTION_HISTORY_SECONDS
                        ]
                        gate_samples = list(previous.get("gate_samples", []))
                        if gate_samples and detection_timestamp - gate_samples[-1][0] > config.MOTION_TRACK_RESET_SECONDS:
                            gate_samples = []
                        gate_samples.append((detection_timestamp, tuple(center)))
                        gate_samples = [
                            sample for sample in gate_samples
                            if detection_timestamp - sample[0] <= config.LANE_GATE_REPLAY_SECONDS
                        ]
                        confirmed_motion, _ = trajectory_motion(samples, detection_timestamp)
                        last_motion_evidence = float(
                            previous.get("last_motion_evidence", detection_timestamp)
                        )
                        if confirmed_motion:
                            state = "MOVING"
                            last_motion_evidence = detection_timestamp
                        elif (
                            state == "MOVING" and
                            detection_timestamp - last_motion_evidence >=
                            config.MOTION_STOP_CONFIRMATION_SECONDS
                        ):
                            state = "ESTACIONADO"
                        elif (
                            state != "MOVING" and
                            detection_timestamp - samples[0][0] >=
                            config.STATIONARY_CONFIRMATION_SECONDS
                        ):
                            state = "ESTACIONADO"
                        motion = {
                            "bbox": bbox_now, "center": center,
                            "timestamp": detection_timestamp, "velocity": velocity,
                            "state": state,
                            "samples": samples,
                            "gate_samples": gate_samples,
                            "label": obj.get("label", "VEICULO"),
                            "last_motion_evidence": last_motion_evidence,
                        }
                    # Crossing a calibrated gate is direct evidence of travel.
                    # Promote sparse tracks here so a missed detector frame or
                    # short trajectory cannot hide an otherwise valid passage.
                    if motion["state"] != "MOVING":
                        gate_evidence_lane = infer_lane_from_gate_crossings(
                            motion.get("gate_samples", [])
                        )
                        if gate_evidence_lane is not None:
                            motion["state"] = "MOVING"
                            motion["last_motion_evidence"] = detection_timestamp
                            lane_by_id[object_id] = gate_evidence_lane

                    motion_by_id[object_id] = motion
                    just_confirmed_moving = (
                        motion["state"] == "MOVING" and
                        prior_motion_state != "MOVING"
                    )
                    if motion["state"] != "MOVING":
                        for lane_gates in last_points.values():
                            for gate_points in lane_gates.values():
                                gate_points.pop(object_id, None)
                        continue

                    # Only classify after confirmed movement so a parked car
                    # cannot lock an ID to a lane when a neighbor passes nearby.
                    lane, lane_just_confirmed = update_lane_for_track(object_id, obj)
                    point = obj.get("count_point")
                    if point is None:
                        x, y, width, height = obj["bbox"]
                        point = (x + width // 2, min(frame.shape[0] - 1, y + height - 2))

                    gate_samples = motion.get(
                        "gate_samples", motion.get("samples", [])
                    )
                    inferred_lane = infer_lane_from_gate_crossings(gate_samples)
                    # Once the road polygons have classified a track, keep it
                    # in that lane. A nearby gate from the other lane must not
                    # flip the same vehicle and split its A/B speed pairing.
                    # Gate evidence is a fallback only while the lane is unknown.
                    if lane is None and inferred_lane in lane_counts:
                        lane_by_id[object_id] = inferred_lane
                        lane = inferred_lane
                        lane_just_confirmed = True

                    if lane in lane_counts:
                        if just_confirmed_moving or lane_just_confirmed:
                            # Reavalia as amostras anteriores à confirmação para
                            # não perder um portal cruzado durante a janela de movimento.
                            samples = motion.get("gate_samples", motion.get("samples", []))
                            for gate, line in lane_gate_lines[lane].items():
                                for old_sample, new_sample in stable_gate_sample_pairs(
                                    samples, line
                                ):
                                    register_confirmed_crossing(
                                        object_id, lane, gate,
                                        old_sample[1], old_sample[0],
                                        new_sample[1], new_sample[0], obj,
                                    )
                                stable_sample = last_stable_gate_sample(samples, line)
                                if stable_sample is not None:
                                    last_points[lane][gate][object_id] = (
                                        tuple(stable_sample[1]), stable_sample[0]
                                    )
                        for gate, line in lane_gate_lines[lane].items():
                            old = last_points[lane][gate].get(object_id)
                            current_distance = distance_to_line(point, line)
                            if old is None:
                                if current_distance >= 3.0:
                                    last_points[lane][gate][object_id] = (point, detection_timestamp)
                                continue
                            crossing = crossing_time(old[0], point, old[1], detection_timestamp, line)
                            if crossing is not None:
                                register_confirmed_crossing(
                                    object_id, lane, gate, old[0], old[1],
                                    point, detection_timestamp, obj,
                                )
                                last_points[lane][gate][object_id] = (point, detection_timestamp)
                            elif current_distance >= 3.0:
                                last_points[lane][gate][object_id] = (point, detection_timestamp)

            display_objects = dict(objects)
            max_display_age = float(getattr(
                config, "DISPLAY_MOVING_TRACK_MAX_AGE_SECONDS", 1.0
            ))
            for object_id, motion in motion_by_id.items():
                if object_id in display_objects or motion.get("state") != "MOVING":
                    continue
                age = max(0.0, timestamp - motion["timestamp"])
                if age <= max_display_age:
                    display_objects[object_id] = {
                        "bbox": tuple(map(int, motion["bbox"])),
                        "disappeared": 1,
                        "label": motion.get("label", "VEICULO"),
                    }

            privacy_vehicles = privacy_vehicle_candidates(
                display_objects, motion_by_id, timestamp, frame.shape,
                people=person_objects,
                people_motion_by_id=person_motion_by_id,
            )
            if config.DETECTOR_BACKEND.lower() == "yolo":
                tracked_privacy_boxes = [
                    item["bbox"] for item in privacy_vehicles
                    if item.get("kind") != "person"
                ]
                for detection_index, detection in enumerate(detections):
                    if detection.get("track_id") is not None:
                        continue
                    temporary_id = 1_000_000 + last_detection_sequence * 100 + detection_index
                    if detection.get("label") == "PESSOA":
                        # A person without a ByteTrack ID still needs the
                        # head mask, especially when their face is turned away.
                        privacy_vehicles.append({
                            "track_id": temporary_id,
                            "bbox": detection["bbox"],
                            "kind": "person",
                        })
                        continue
                    x, y, box_width, box_height = detection["bbox"]
                    area = max(1, box_width * box_height)
                    duplicate = False
                    for tx, ty, tw, th in tracked_privacy_boxes:
                        overlap_width = max(0, min(x + box_width, tx + tw) - max(x, tx))
                        overlap_height = max(0, min(y + box_height, ty + th) - max(y, ty))
                        if overlap_width * overlap_height / area >= 0.60:
                            duplicate = True
                            break
                    if duplicate:
                        continue
                    # Temporary IDs let the privacy worker mask detections
                    # before ByteTrack has assigned a persistent vehicle ID.
                    privacy_vehicles.append({
                        "track_id": temporary_id,
                        "bbox": detection["bbox"],
                        "kind": "vehicle",
                    })
                    tracked_privacy_boxes.append(detection["bbox"])
            privacy_regions = None
            if privacy_worker is not None:
                privacy_key = (timestamp, last_detection_sequence)
                if privacy_key != last_privacy_submission_key:
                    privacy_worker.submit(frame, privacy_vehicles)
                    last_privacy_submission_key = privacy_key
                privacy_regions = privacy_worker.latest_regions()
                # Segura o primeiro frame até rostos e placas terem sido
                # analisados; não mostra uma imagem sem a proteção inicial.
                if privacy_regions is None:
                    if show_startup_splash(
                        frame, "PREPARANDO A PROTECAO DE PRIVACIDADE..."
                    ) in (27, ord("q")):
                        break
                    time.sleep(0.005)
                    continue
            # Draw on a copy so both inference threads always see the original.
            frame = frame.copy()
            if privacy_worker is not None:
                apply_privacy_masks(frame, privacy_regions, privacy_vehicles)
            for object_id, obj in display_objects.items():
                if obj.get("disappeared", 0) > 1:
                    continue
                motion = motion_by_id.get(object_id)
                age = max(0.0, timestamp - motion["timestamp"]) if motion else 0.0
                if motion and motion["state"] == "MOVING" and age <= max_display_age:
                    predicted_seconds = min(
                        age, config.DISPLAY_BOX_PREDICTION_MAX_SECONDS
                    )
                    box = np.rint(
                        motion["bbox"] + motion["velocity"] * predicted_seconds
                    ).astype(int)
                    x, y, width, height = map(int, box)
                else:
                    bbox = motion["bbox"] if motion else obj["bbox"]
                    x, y, width, height = map(int, bbox)
                x = max(0, min(frame.shape[1] - 1, x))
                y = max(0, min(frame.shape[0] - 1, y))
                width = max(1, min(frame.shape[1] - x, width))
                height = max(1, min(frame.shape[0] - y, height))
                if not motion or motion["state"] != "MOVING" or age > max_display_age:
                    continue

                marks = passage_tracker.status_for_track(object_id)
                vehicle_name = obj.get("label", "veículo").upper()
                lane_name = lane_by_id.get(object_id)
                box_color, label_fill = {
                    "DIREITA": ((95, 220, 145), (26, 54, 39)),
                    "ESQUERDA": ((80, 180, 245), (54, 43, 28)),
                }.get(lane_name, ((95, 220, 145), (26, 54, 39)))
                draw_rounded_rect(
                    frame, (x, y), (x + width, y + height),
                    (20, 27, 34), radius=9, thickness=4,
                )
                draw_rounded_rect(
                    frame, (x, y), (x + width, y + height),
                    box_color, radius=9, thickness=2,
                )
                speed_suffix = (
                    f"  |  {marks['speed_kmh']:.1f}".replace(".", ",") + " km/h"
                    if "speed_kmh" in marks else ""
                )
                label = f"{vehicle_name}  |  ID {object_id}{speed_suffix}"
                font = cv2.FONT_HERSHEY_SIMPLEX
                (label_width, label_height), baseline = cv2.getTextSize(label, font, 0.50, 1)
                label_x = max(5, min(x, frame.shape[1] - label_width - 20))
                label_top = max(6, y - label_height - 15)
                label_bottom = label_top + label_height + baseline + 8
                draw_rounded_rect(
                    frame,
                    (label_x, label_top),
                    (label_x + label_width + 16, label_bottom),
                    label_fill, radius=7, thickness=-1,
                )
                cv2.line(frame, (label_x + 4, label_top + 6),
                         (label_x + 4, label_bottom - 6), box_color, 2, cv2.LINE_AA)
                cv2.putText(frame, label, (label_x + 11, label_top + label_height + 4),
                            font, 0.50, (242, 247, 244), 1, cv2.LINE_AA)

            elapsed_video = max(0.0, timestamp - video_start)
            flow_per_min = all_crossings * 60.0 / elapsed_video if elapsed_video > 0 else 0.0
            panel_h, panel_w = 176, 720
            panel_roi = draw_glass_panel(
                frame, (12, 12, panel_w, panel_h), (64, 210, 180),
                alpha=0.91, radius=14,
            )
            if panel_roi is not None:
                cv2.putText(frame, "MONITORAMENTO DE TRÁFEGO", (32, 43),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.82, (245, 250, 250), 2, cv2.LINE_AA)
                cv2.line(frame, (32, 57), (698, 57), (71, 82, 90), 1, cv2.LINE_AA)
                status_label = "AO VIVO" if video.live else "ARQUIVO"
                status_color = (82, 222, 160) if video.live else (105, 190, 245)
                draw_rounded_rect(
                    panel_roi, (panel_w - 119, 17), (panel_w - 17, 47),
                    (36, 45, 48), radius=11, thickness=-1,
                )
                cv2.circle(panel_roi, (panel_w - 103, 32), 4, status_color, -1, cv2.LINE_AA)
                cv2.putText(panel_roi, status_label, (panel_w - 92, 37),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.43, (225, 233, 236), 1, cv2.LINE_AA)
                cv2.putText(
                    frame,
                    f"VEICULOS {all_crossings:03d}  |  MOTOS {all_motorcycles:03d}",
                    (32, 89), cv2.FONT_HERSHEY_SIMPLEX, 0.70,
                    (105, 230, 192), 2, cv2.LINE_AA,
                )
                cv2.putText(frame, f"FLUXO  {flow_per_min:.1f}/min   |   {flow_per_min * 60:.0f}/h",
                            (32, 121), cv2.FONT_HERSHEY_SIMPLEX, 0.61, (235, 240, 245), 1, cv2.LINE_AA)
                distance_label = f"{distance_m:.1f}".replace(".", ",")
                cv2.putText(frame,
                            f"DISTÂNCIA CALIBRADA  {distance_label} m   |   TEMPO {elapsed_video:.1f} s",
                            (32, 153), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (190, 202, 210), 1, cv2.LINE_AA)

            if config.DISPLAY_SCALE != 1.0:
                frame = cv2.resize(frame, None, fx=config.DISPLAY_SCALE, fy=config.DISPLAY_SCALE)
            for lane_name, title, accent in (
                ("DIREITA", "FAIXA DA DIREITA", (95, 225, 150)),
                ("ESQUERDA", "FAIXA DA ESQUERDA", (80, 190, 255)),
            ):
                box = scale_rect(
                    config.SPEEDOMETER_BOXES[lane_name], frame.shape,
                    config.SPEEDOMETER_REFERENCE_SIZE,
                )
                draw_speedometer(
                    frame, box, title, lane_last_speed[lane_name],
                    lane_counts[lane_name], lane_speed_counts[lane_name],
                    lane_motorcycle_counts[lane_name],
                    lane_motorcycle_last_speed[lane_name], accent,
                )

            cv2.imshow(config.WINDOW_NAME, frame)
            # File playback timing belongs to VideoSource's paced reader.
            # The display thread only pumps window events, avoiding a second
            # timestamp clock that can pause the preview and then skip ahead.
            if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                break

            read_timeout = (
                0.03 if video.live else max(0.02, video.display_frame_period * 1.5)
            )
            next_frame, next_timestamp = video.read(timeout=read_timeout)
            while next_frame is None and not video.finished:
                # A fonte pode atrasar um pouco. Mantenha a janela responsiva
                # enquanto espera, sem reprocessar/desenhar o mesmo quadro em loop.
                if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                    frame = None
                    break
                next_frame, next_timestamp = video.read(timeout=read_timeout)
            if frame is None:
                break
            if next_frame is None:
                frame = None
                continue
            frame, timestamp = next_frame, next_timestamp

    finally:
        if privacy_worker is not None:
            privacy_worker.stop()
        if inference_worker is not None:
            inference_worker.stop()
        video.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
