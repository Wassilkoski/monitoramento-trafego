"""Rastreador simples de centróides com associação por distância euclidiana."""

import math


class CentroidTracker:
    def __init__(self, max_distance=90, max_disappeared=24):
        self.max_distance = float(max_distance)
        self.max_disappeared = int(max_disappeared)
        self.next_object_id = 1
        self.objects = {}  # id -> {centroid, bbox, disappeared}

    def _register(self, detection):
        object_id = self.next_object_id
        self.next_object_id += 1
        self.objects[object_id] = {
            "centroid": detection["centroid"],
            "velocity": (0.0, 0.0),
            "bbox": detection["bbox"],
            "disappeared": 0,
        }

    def _deregister(self, object_id):
        del self.objects[object_id]

    def update(self, detections):
        if not detections:
            for object_id in list(self.objects):
                self.objects[object_id]["disappeared"] += 1
                if self.objects[object_id]["disappeared"] > self.max_disappeared:
                    self._deregister(object_id)
            return self.objects.copy()

        if not self.objects:
            for detection in detections:
                self._register(detection)
            return self.objects.copy()

        object_ids = list(self.objects)
        old_points = []
        for object_id in object_ids:
            obj = self.objects[object_id]
            steps = obj["disappeared"] + 1
            vx, vy = obj["velocity"]
            cx, cy = obj["centroid"]
            old_points.append((cx + vx * steps, cy + vy * steps))
        new_points = [d["centroid"] for d in detections]
        distances = [[math.hypot(a[0] - b[0], a[1] - b[1]) for b in new_points]
                     for a in old_points]

        # Ordenar por menor distância global e aceitar cada par uma única vez.
        pairs = sorted((distances[i][j], i, j)
                       for i in range(len(object_ids))
                       for j in range(len(detections)))
        used_rows, used_cols = set(), set()
        for distance, row, col in pairs:
            if row in used_rows or col in used_cols or distance > self.max_distance:
                continue
            obj = self.objects[object_ids[row]]
            old_x, old_y = obj["centroid"]
            new_x, new_y = detections[col]["centroid"]
            steps = obj["disappeared"] + 1
            measured_velocity = ((new_x - old_x) / steps, (new_y - old_y) / steps)
            old_vx, old_vy = obj["velocity"]
            velocity = (
                0.35 * old_vx + 0.65 * measured_velocity[0],
                0.35 * old_vy + 0.65 * measured_velocity[1],
            )
            obj.update(centroid=(new_x, new_y), velocity=velocity,
                       bbox=detections[col]["bbox"], disappeared=0)
            used_rows.add(row)
            used_cols.add(col)

        for row, object_id in enumerate(object_ids):
            if row not in used_rows:
                self.objects[object_id]["disappeared"] += 1
                if self.objects[object_id]["disappeared"] > self.max_disappeared:
                    self._deregister(object_id)
        for col, detection in enumerate(detections):
            if col not in used_cols:
                self._register(detection)
        return self.objects.copy()
