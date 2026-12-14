"""Detecção e ocultação local de rostos e placas, sem OCR ou gravação."""

from pathlib import Path
import threading
import time

import cv2
import numpy as np
from performance import set_current_thread_priority


class PrivacyRedactor:
    """Localiza rostos no frame e placas dentro dos veículos rastreados."""

    def __init__(self, face_model_path, plate_model_path, face_confidence=0.35,
                 plate_confidence=0.12, face_max_width=960,
                 plate_image_size=320, max_plate_crops=6,
                 plate_scan_interval_seconds=0.75,
                 face_scan_interval_seconds=0.55):
        face_model_path = Path(face_model_path)
        plate_model_path = Path(plate_model_path)
        missing = [str(path) for path in (face_model_path, plate_model_path)
                   if not path.is_file()]
        if missing:
            raise FileNotFoundError(
                "Os modelos locais de privacidade não foram encontrados: "
                + ", ".join(missing)
            )
        if not hasattr(cv2, "FaceDetectorYN_create"):
            raise RuntimeError(
                "A instalação do OpenCV não oferece FaceDetectorYN; "
                "atualize opencv-python para uma versão compatível."
            )

        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise RuntimeError(
                "A detecção de placas requer ultralytics, já listado em "
                "requirements.txt."
            ) from exc

        self.face_confidence = float(face_confidence)
        self.plate_confidence = float(plate_confidence)
        self.face_max_width = max(320, int(face_max_width))
        self.plate_image_size = max(256, int(plate_image_size))
        self.max_plate_crops = max(1, int(max_plate_crops))
        self.plate_scan_interval_seconds = max(
            0.1, float(plate_scan_interval_seconds)
        )
        self.face_scan_interval_seconds = max(
            0.1, float(face_scan_interval_seconds)
        )
        self._last_plate_scan_at = 0.0
        self._last_face_scan_at = 0.0
        self._face_cache = []
        self._plate_crop_cursor = 0
        self._plate_cache = {}
        self.face_detector = cv2.FaceDetectorYN_create(
            str(face_model_path), "", (640, 360), self.face_confidence,
            0.3, 5000,
        )
        self.plate_detector = YOLO(str(plate_model_path), task="detect")

    def detect(self, frame, vehicles):
        """Refresh face and plate masks at separate, paced intervals."""
        now = time.perf_counter()
        if now - self._last_face_scan_at >= self.face_scan_interval_seconds:
            self._face_cache = self._detect_faces(frame)
            self._last_face_scan_at = now
            for region in self._face_cache:
                region["observed_at"] = now
        regions = [dict(region) for region in self._face_cache]
        vehicle_boxes = [item for item in vehicles if item.get("kind") != "person"]
        candidates = self._vehicle_crops(frame, vehicle_boxes)
        active_ids = {item["track_id"] for item in candidates}
        self._plate_cache = {
            track_id: region for track_id, region in self._plate_cache.items()
            if track_id in active_ids
        }

        if (candidates and
                now - self._last_plate_scan_at >= self.plate_scan_interval_seconds):
            self._last_plate_scan_at = now
            batch_size = min(self.max_plate_crops, len(candidates))
            start_index = self._plate_crop_cursor % len(candidates)
            selected = [
                candidates[(start_index + offset) % len(candidates)]
                for offset in range(batch_size)
            ]
            self._plate_crop_cursor = (start_index + batch_size) % len(candidates)
            results = self.plate_detector.predict(
                source=[item["crop"] for item in selected],
                imgsz=self.plate_image_size,
                conf=self.plate_confidence,
                device="cpu",
                verbose=False,
                max_det=4,
            )
            for candidate, result in zip(selected, results):
                boxes = result.boxes
                if boxes is None or len(boxes) == 0:
                    continue
                coordinates = boxes.xyxy.cpu().numpy()
                confidences = boxes.conf.cpu().numpy()
                crop_height, crop_width = candidate["crop"].shape[:2]
                best_index = int(np.argmax(confidences))
                x1, y1, x2, y2 = coordinates[best_index]
                plate_width, plate_height = x2 - x1, y2 - y1
                aspect = plate_width / max(1.0, plate_height)
                if (plate_width < 4 or plate_height < 2 or
                        not 1.7 <= aspect <= 8.0 or
                        y1 / max(1, crop_height) < 0.50):
                    continue
                track_id = candidate["track_id"]
                self._plate_cache[track_id] = {
                    "kind": "plate",
                    "track_id": track_id,
                    "relative_bbox": (
                        max(0.0, x1 / crop_width),
                        max(0.0, y1 / crop_height),
                        min(1.0, x2 / crop_width),
                        min(1.0, y2 / crop_height),
                    ),
                }

        # Reuse vehicle-relative plate boxes between scans, so a lower plate
        # inference rate does not produce a flickering privacy mask.
        regions.extend(self._plate_cache.values())
        return regions

    def _detect_faces(self, frame):
        height, width = frame.shape[:2]
        scale = min(1.0, self.face_max_width / float(width))
        detect_width = max(32, int(round(width * scale)))
        detect_height = max(32, int(round(height * scale)))
        if (detect_width, detect_height) == (width, height):
            detect_frame = frame
        else:
            detect_frame = cv2.resize(
                frame, (detect_width, detect_height), interpolation=cv2.INTER_AREA
            )
        self.face_detector.setInputSize((detect_width, detect_height))
        _, faces = self.face_detector.detect(detect_frame)
        if faces is None:
            return []

        scale_x = width / float(detect_width)
        scale_y = height / float(detect_height)
        regions = []
        for face in faces:
            x, y, face_width, face_height = face[:4]
            regions.append({
                "kind": "face",
                "bbox": (
                    int(round(x * scale_x)), int(round(y * scale_y)),
                    int(round(face_width * scale_x)),
                    int(round(face_height * scale_y)),
                ),
            })
        return regions

    def _vehicle_crops(self, frame, vehicles):
        height, width = frame.shape[:2]
        candidates = []
        seen_track_ids = set()
        for vehicle in vehicles:
            track_id = vehicle.get("track_id")
            if track_id is None or track_id in seen_track_ids:
                continue
            seen_track_ids.add(track_id)
            x, y, box_width, box_height = map(int, vehicle["bbox"])
            x1, y1 = max(0, x), max(0, y)
            x2 = min(width, x + box_width)
            y2 = min(height, y + box_height)
            if x2 - x1 < 24 or y2 - y1 < 18:
                continue
            crop = frame[y1:y2, x1:x2]
            if crop.size:
                candidates.append({
                    "track_id": track_id,
                    "area": (x2 - x1) * (y2 - y1),
                    "crop": crop.copy(),
                })
        # Scan large and distant cars in rotating batches instead of dropping
        # every vehicle beyond the current batch limit.
        candidates.sort(key=lambda item: item["area"], reverse=True)
        return candidates


class PrivacyWorker:
    """Executa a privacidade em paralelo e sempre substitui frames antigos."""

    def __init__(self, redactor, min_interval_seconds=0.22,
                 post_inference_cooldown_seconds=0.05):
        self.redactor = redactor
        self.min_interval_seconds = max(0.05, float(min_interval_seconds))
        self.post_inference_cooldown_seconds = max(
            0.0, float(post_inference_cooldown_seconds)
        )
        self._condition = threading.Condition()
        self._sequence = 0
        self._processed_sequence = 0
        self._input = None
        self._regions = None
        self._error = None
        self._stopping = False
        self._last_submit_at = 0.0
        self._thread = threading.Thread(
            target=self._run, name="privacy-redaction", daemon=True
        )

    def start(self):
        self._thread.start()

    def submit(self, frame, vehicles):
        now = time.perf_counter()
        with self._condition:
            if now - self._last_submit_at < self.min_interval_seconds:
                return
            self._last_submit_at = now
            self._sequence += 1
            self._input = (self._sequence, frame.copy(), list(vehicles))
            self._condition.notify()

    def latest_regions(self):
        with self._condition:
            if self._error is not None:
                raise RuntimeError(
                    "A proteção de privacidade falhou; o vídeo foi interrompido "
                    "para não exibir imagens sem a censura configurada."
                ) from self._error
            return self._regions

    def _run(self):
        set_current_thread_priority(-2)
        while True:
            with self._condition:
                self._condition.wait_for(
                    lambda: self._stopping or self._sequence > self._processed_sequence
                )
                if self._stopping:
                    return
                sequence, frame, vehicles = self._input
                self._processed_sequence = sequence
            try:
                regions = self.redactor.detect(frame, vehicles)
            except Exception as exc:
                with self._condition:
                    self._error = exc
                    self._condition.notify_all()
                return
            if self.post_inference_cooldown_seconds:
                time.sleep(self.post_inference_cooldown_seconds)
            with self._condition:
                self._regions = regions
                self._condition.notify_all()

    def stop(self):
        with self._condition:
            self._stopping = True
            self._condition.notify_all()
        if self._thread.is_alive():
            self._thread.join(timeout=5.0)


def apply_privacy_masks(frame, regions, vehicles):
    """Pixeliza somente as regiões de face/placa detectadas."""
    regions = list(regions or ())
    regions.extend(
        {
            "kind": "head",
            "track_id": person["track_id"],
            "relative_bbox": (0.12, 0.0, 0.88, 0.34),
        }
        for person in vehicles
        if person.get("kind") == "person" and person.get("track_id") is not None
    )
    if not regions:
        return
    vehicles_by_id = {
        vehicle["track_id"]: vehicle["bbox"]
        for vehicle in vehicles if vehicle.get("track_id") is not None
    }
    frame_height, frame_width = frame.shape[:2]
    for region in regions:
        kind = region.get("kind")
        if kind == "face":
            observed_at = region.get("observed_at")
            if (observed_at is not None and
                    time.perf_counter() - observed_at > 0.85):
                continue
            x, y, width, height = region["bbox"]
            pad_x = max(5, int(width * 0.45))
            pad_y = max(5, int(height * 0.50))
            x1, y1 = x - pad_x, y - pad_y
            x2, y2 = x + width + pad_x, y + height + pad_y
        elif kind in {"plate", "head"}:
            vehicle_bbox = vehicles_by_id.get(region.get("track_id"))
            if vehicle_bbox is None:
                continue
            vx, vy, vehicle_width, vehicle_height = vehicle_bbox
            rx1, ry1, rx2, ry2 = region["relative_bbox"]
            x1 = int(vx + rx1 * vehicle_width)
            y1 = int(vy + ry1 * vehicle_height)
            x2 = int(vx + rx2 * vehicle_width)
            y2 = int(vy + ry2 * vehicle_height)
            # Margem pequena para cobrir a folga entre inferências sem invadir
            # a carroceria ao redor da placa.
            if kind == "plate":
                pad_x = max(2, int((x2 - x1) * 0.15))
                pad_y = max(2, int((y2 - y1) * 0.22))
            else:
                pad_x = max(2, int((x2 - x1) * 0.05))
                pad_y = max(2, int((y2 - y1) * 0.06))
            x1, y1 = x1 - pad_x, y1 - pad_y
            x2, y2 = x2 + pad_x, y2 + pad_y
        else:
            continue

        x1, y1 = max(0, int(x1)), max(0, int(y1))
        x2, y2 = min(frame_width, int(x2)), min(frame_height, int(y2))
        if x2 <= x1 or y2 <= y1:
            continue
        roi = frame[y1:y2, x1:x2]
        roi_height, roi_width = roi.shape[:2]
        tiny = cv2.resize(
            roi,
            (max(1, roi_width // 16), max(1, roi_height // 16)),
            interpolation=cv2.INTER_AREA,
        )
        pixelated = cv2.resize(
            tiny, (roi_width, roi_height), interpolation=cv2.INTER_NEAREST
        )
        frame[y1:y2, x1:x2] = pixelated
