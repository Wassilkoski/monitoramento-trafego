"""Detecção de veículos por subtração adaptativa de fundo MOG2."""

import cv2
import numpy as np

import config


class VehicleDetector:
    def __init__(self, min_area=900, history=500, var_threshold=32,
                 detect_shadows=True, kernel_size=5, roi_points=None,
                 roi_reference_size=(1920, 1080)):
        self.min_area = min_area
        self.subtractor = cv2.createBackgroundSubtractorMOG2(
            history=history, varThreshold=var_threshold,
            detectShadows=detect_shadows,
        )
        size = max(3, int(kernel_size) | 1)
        self.kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
        self.roi_points = roi_points
        self.roi_reference_size = roi_reference_size
        self._roi_shape = None
        self._roi_mask = None
        self._roi_contour = None

    def _prepare_roi(self, frame_shape):
        if self.roi_points is None:
            return None
        height, width = frame_shape[:2]
        if self._roi_shape != (height, width):
            reference_width, reference_height = self.roi_reference_size
            points = np.asarray([
                (round(x * width / reference_width), round(y * height / reference_height))
                for x, y in self.roi_points
            ], dtype=np.int32)
            self._roi_contour = points.reshape((-1, 1, 2))
            self._roi_mask = np.zeros((height, width), dtype=np.uint8)
            cv2.fillPoly(self._roi_mask, [self._roi_contour], 255)
            self._roi_shape = (height, width)
        return self._roi_mask

    @staticmethod
    def _overlap_area(first, second):
        ax, ay, aw, ah = first
        bx, by, bw, bh = second
        width = max(0, min(ax + aw, bx + bw) - max(ax, bx))
        height = max(0, min(ay + ah, by + bh) - max(ay, by))
        return width * height

    @classmethod
    def _merge_duplicate_boxes(cls, detections):
        """Remove nested fragments and join immediately adjacent vehicle parts."""
        merged = []
        for detection in sorted(detections, key=lambda item: item["area"], reverse=True):
            x, y, width, height = detection["bbox"]
            current = detection
            handled = False
            for index, existing in enumerate(merged):
                ex, ey, ew, eh = existing["bbox"]
                overlap = cls._overlap_area(current["bbox"], existing["bbox"])
                smaller_area = min(width * height, ew * eh)
                if smaller_area and overlap / smaller_area >= 0.62:
                    # The smaller contour is usually a fragment inside the vehicle box.
                    handled = True
                    break

                vertical_overlap = max(0, min(y + height, ey + eh) - max(y, ey))
                vertical_ratio = vertical_overlap / max(1, min(height, eh))
                horizontal_gap = max(0, max(x, ex) - min(x + width, ex + ew))
                similar_height = 0.62 <= height / max(1, eh) <= 1.62
                allowed_gap = max(8, int(0.025 * max(width, ew)))
                if vertical_ratio >= 0.72 and similar_height and horizontal_gap <= allowed_gap:
                    nx, ny = min(x, ex), min(y, ey)
                    right, bottom = max(x + width, ex + ew), max(y + height, ey + eh)
                    width, height = right - nx, bottom - ny
                    current = {
                        "bbox": (nx, ny, width, height),
                        "centroid": (nx + width // 2, ny + height // 2),
                        "area": max(current["area"], existing["area"]),
                    }
                    merged[index] = current
                    handled = True
                    break
            if not handled:
                merged.append(current)
        return merged

    def detect(self, frame):
        mask = self.subtractor.apply(frame)
        # No MOG2 com sombras, 127 representa sombra e 255 representa primeiro plano.
        _, mask = cv2.threshold(mask, 200, 255, cv2.THRESH_BINARY)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.kernel, iterations=1)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.kernel, iterations=2)
        roi_mask = self._prepare_roi(frame.shape)
        if roi_mask is not None:
            mask = cv2.bitwise_and(mask, roi_mask)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        detections = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if area < self.min_area:
                continue
            x, y, width, height = cv2.boundingRect(contour)
            centroid = (x + width // 2, y + height // 2)
            if self._roi_contour is not None and cv2.pointPolygonTest(
                    self._roi_contour, centroid, False) < 0:
                continue
            detections.append({
                "bbox": (x, y, width, height),
                "centroid": centroid,
                "area": float(area),
            })
        return self._merge_duplicate_boxes(detections), mask

    def detect_color(self, frame, bbox):
        """Ponto de extensão para Fase 3: cor HSV dentro do bounding box."""
        # TODO: Implementar na Fase 3: recortar bbox, converter para HSV e
        # estimar a cor dominante ignorando fundo e pixels pouco saturados.
        return None


class YOLOVehicleDetector:
    """Detector semântico de veículos com IDs persistentes do ByteTrack."""

    def __init__(self, model_path, tracker="bytetrack.yaml", confidence=0.28,
                 image_size=640, classes=(2, 3, 5, 7), roi_points=None,
                 roi_reference_size=(1920, 1080), lane_polygons=None,
                 lane_reference_region=(0, 29, 1800, 1012), cpu_threads=4):
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise RuntimeError(
                "O detector YOLO requer ultralytics. Instale com: "
                "python -m pip install -r requirements.txt"
            ) from exc

        try:
            import torch
            torch.set_num_threads(max(1, int(cpu_threads)))
            try:
                torch.set_num_interop_threads(1)
            except RuntimeError:
                # Another Torch component may have initialized inter-op threads.
                pass
        except ImportError:
            pass
        cv2.setNumThreads(1)
        self.model = YOLO(model_path)
        self.tracker = tracker
        self.confidence = float(confidence)
        self.image_size = int(image_size)
        self.classes = list(classes)
        self._public_track_ids = {}
        self._next_public_track_id = 1
        self.roi_points = roi_points
        self.roi_reference_size = roi_reference_size
        self.lane_polygons = lane_polygons or {}
        self.lane_reference_region = lane_reference_region
        self._roi_shape = None
        self._lane_contours = {}

    def _prepare_roi(self, frame_shape):
        if self.roi_points is None and not self.lane_polygons:
            return
        height, width = frame_shape[:2]
        if self._roi_shape != (height, width):
            self._lane_contours = {}
            self._roi_mask = np.zeros((height, width), dtype=np.uint8)
            x0, y0, ref_width, ref_height = self.lane_reference_region
            for lane_name, screen_points in self.lane_polygons.items():
                points = np.asarray([
                    (round((x - x0) * width / ref_width),
                     round((y - y0) * height / ref_height))
                    for x, y in screen_points
                ], dtype=np.int32)
                contour = points.reshape((-1, 1, 2))
                self._lane_contours[lane_name] = contour
                cv2.fillPoly(self._roi_mask, [contour], 255)
            self._roi_shape = (height, width)

    def detect(self, frame):
        self._prepare_roi(frame.shape)
        result = self.model.track(
            frame,
            persist=True,
            tracker=self.tracker,
            classes=self.classes,
            conf=self.confidence,
            # Preserve distinct boxes for close, partially overlapping cars.
            iou=0.82,
            max_det=100,
            imgsz=self.image_size,
            verbose=False,
        )[0]
        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            return [], None

        xyxy = boxes.xyxy.cpu().numpy().astype(int)
        class_ids = boxes.cls.cpu().numpy().astype(int)
        track_ids = boxes.id
        track_ids = track_ids.int().cpu().tolist() if track_ids is not None else [None] * len(xyxy)
        detections = []
        for coords, class_id, track_id in zip(xyxy, class_ids, track_ids):
            x1, y1, x2, y2 = map(int, coords)
            width, height = max(1, x2 - x1), max(1, y2 - y1)
            centroid = (x1 + width // 2, y1 + height // 2)
            # Para atribuição à faixa e cruzamento das linhas, o ponto inferior
            # central representa melhor o contato do veículo com o pavimento.
            footpoint = (centroid[0], min(frame.shape[0] - 1, y2 - 2))
            lane_y = min(
                frame.shape[0] - 1,
                y1 + int(height * float(getattr(
                    config, "LANE_CLASSIFICATION_POINT_FRACTION", 0.72
                ))),
            )
            lane_point = (centroid[0], lane_y)
            lane_scores = {
                lane: cv2.pointPolygonTest(contour, lane_point, True)
                for lane, contour in self._lane_contours.items()
            }
            ranked_lanes = sorted(lane_scores.items(), key=lambda item: item[1], reverse=True)
            lane = None
            lane_margin = float(getattr(config, "LANE_MIN_INTERIOR_MARGIN_PIXELS", 0.0))
            if ranked_lanes and ranked_lanes[0][1] >= lane_margin:
                best_name, best_score = ranked_lanes[0]
                ambiguous = (
                    len(ranked_lanes) > 1 and ranked_lanes[1][1] >= lane_margin and
                    best_score - ranked_lanes[1][1] < config.LANE_AMBIGUITY_MARGIN_PIXELS
                )
                if not ambiguous:
                    lane = best_name
            # Pequena tolerância nas bordas evita rejeitar rodas por diferenças
            # de poucos pixels entre a imagem de referência e o vídeo.
            name = result.names.get(int(class_id), "veículo")
            name = {
                "person": "PESSOA",
                "car": "CARRO",
                "motorcycle": "MOTO",
                "bus": "ÔNIBUS",
                "truck": "CAMINHÃO",
            }.get(name, str(name).upper())
            public_track_id = None
            if track_id is not None:
                # Keep a stable public ID per object class even if ByteTrack
                # momentarily associates overlapping people and vehicles.
                # A mesma viatura pode alternar entre CARRO e CAMINHÃO em
                # quadros vizinhos. Compartilhe o ID entre classes de veículo;
                # pessoas continuam em um grupo separado para evitar colisões.
                track_group = "PESSOA" if int(class_id) == 0 else "VEICULO"
                key = (track_group, int(track_id))
                public_track_id = self._public_track_ids.get(key)
                if public_track_id is None:
                    public_track_id = self._next_public_track_id
                    self._next_public_track_id += 1
                    self._public_track_ids[key] = public_track_id
            elif int(class_id) == 0:
                # A person without a ByteTrack ID still gets a one-frame mask.
                public_track_id = -self._next_public_track_id
                self._next_public_track_id += 1
            detections.append({
                "bbox": (x1, y1, width, height),
                "centroid": centroid,
                "area": float(width * height),
                "track_id": public_track_id,
                "label": name,
                "lane": lane,
                "lane_valid": lane is not None,
                "lane_point": lane_point,
                "count_point": footpoint,
            })
        return detections, None

    def detect_color(self, frame, bbox):
        """Ponto de extensão para Fase 3: cor HSV dentro do bounding box."""
        # TODO: Implementar na Fase 3: estimar a cor dominante em HSV.
        return None
