"""Associates lane-gate crossings when a detector track ID changes."""

from collections import defaultdict
from math import hypot


class LanePassageTracker:
    """Counts one vehicle passage and pairs its two speed-gate events."""

    def __init__(self, max_gate_travel_seconds=25.0,
                 duplicate_window_seconds=0.25, duplicate_radius_pixels=30,
                 min_speed_kmh=5.0, max_speed_kmh=160.0,
                 same_track_duplicate_window_seconds=1.2):
        self.max_gate_travel_seconds = float(max_gate_travel_seconds)
        self.duplicate_window_seconds = float(duplicate_window_seconds)
        self.duplicate_radius_pixels = float(duplicate_radius_pixels)
        self.min_speed_kmh = float(min_speed_kmh)
        self.max_speed_kmh = float(max_speed_kmh)
        self.same_track_duplicate_window_seconds = float(
            same_track_duplicate_window_seconds
        )
        self._next_passage_id = 1
        self._passages = {}
        self._track_to_passage = {}
        self._recent_events = defaultdict(list)
        self._counted_track_ids = set()

    @staticmethod
    def _vehicle_family(vehicle_type):
        """Normalize car/truck/bus labels so class flicker keeps gate pairing."""
        return "MOTO" if str(vehicle_type).upper() in {"MOTO", "MOTOCICLETA"} else "VEICULO"

    @staticmethod
    def _expected_second_gate(first_gate, direction_x):
        # Either order is valid: perspective can make horizontal direction
        # misleading. Lane, track ID, and the travel-time window pair gates.
        return "B" if first_gate == "A" else "A"

    def _new_passage(self, track_id, lane, gate, direction_x, vehicle_type):
        passage_id = self._next_passage_id
        self._next_passage_id += 1
        expected = self._expected_second_gate(gate, direction_x)
        passage = {
            "lane": lane,
            "vehicle_type": vehicle_type,
            "times": {},
            "points": {},
            "track_ids": {track_id},
            "expected_second_gate": expected,
            "speed_kmh": None,
            "speed_evaluated": False,
        }
        self._passages[passage_id] = passage
        self._track_to_passage[track_id] = passage_id
        return passage_id, passage

    def _find_same_gate_duplicate(self, lane, gate, timestamp, point,
                                  vehicle_type, track_id):
        events = self._recent_events[(lane, gate)]
        for event_time, event_point, passage_id, event_track_id in reversed(events):
            age = abs(timestamp - event_time)
            if age > max(
                    self.duplicate_window_seconds,
                    self.same_track_duplicate_window_seconds):
                continue
            if (event_track_id == track_id and
                    age <= self.same_track_duplicate_window_seconds):
                return passage_id
            if age > self.duplicate_window_seconds:
                continue
            passage = self._passages.get(passage_id)
            if passage is None or passage["vehicle_type"] != vehicle_type:
                continue
            if hypot(point[0] - event_point[0], point[1] - event_point[1]) <= self.duplicate_radius_pixels:
                return passage_id
        return None

    def _find_pending_pair(self, lane, gate, timestamp, max_elapsed_seconds, vehicle_type):
        opposite = "B" if gate == "A" else "A"
        candidates = []
        for passage_id, passage in self._passages.items():
            if (passage["lane"] != lane or passage["vehicle_type"] != vehicle_type or
                    gate in passage["times"] or opposite not in passage["times"]):
                continue
            elapsed = float(timestamp) - passage["times"][opposite]
            if 0.0 <= elapsed <= min(self.max_gate_travel_seconds, max_elapsed_seconds):
                candidates.append((passage["times"][opposite], passage_id))
        return min(candidates)[1] if candidates else None

    def _pair_window(self, distance_m):
        if self.min_speed_kmh <= 0:
            return self.max_gate_travel_seconds
        return min(
            self.max_gate_travel_seconds,
            float(distance_m) * 3.6 / self.min_speed_kmh,
        )

    def register_crossing(self, track_id, lane, gate, timestamp, point,
                          direction_x, distance_m, vehicle_type="VEICULO"):
        """Register one gate crossing; return count/speed changes for the HUD."""
        vehicle_type = self._vehicle_family(vehicle_type)
        if gate not in ("A", "B"):
            raise ValueError("gate must be 'A' or 'B'")

        timestamp = float(timestamp)
        point = tuple(map(float, point))
        recent = self._recent_events[(lane, gate)]
        self._recent_events[(lane, gate)] = [
            event for event in recent
            if timestamp - event[0] <= max(
                self.duplicate_window_seconds,
                self.same_track_duplicate_window_seconds,
            )
        ]

        passage_id = self._track_to_passage.get(track_id)
        passage = self._passages.get(passage_id)
        pair_window = self._pair_window(distance_m)
        if passage is not None and passage["lane"] == lane:
            if passage["speed_evaluated"]:
                # A long-lived tracker ID can cross the portals again later.
                passage = None
                passage_id = None
            elif gate in passage["times"]:
                age = timestamp - passage["times"][gate]
                if 0.0 <= age <= self.duplicate_window_seconds:
                    return {"new_passage": False, "speed_kmh": None}
                if age <= pair_window:
                    return {"new_passage": False, "speed_kmh": None}
                passage = None
                passage_id = None
            else:
                other_gate = "B" if gate == "A" else "A"
                if (other_gate in passage["times"] and
                        timestamp - passage["times"][other_gate] > pair_window):
                    # Do not turn an old unmatched gate into a near-zero speed.
                    passage = None
                    passage_id = None
        if passage is not None and (
                passage["lane"] != lane or passage["vehicle_type"] != vehicle_type):
            passage = None
            passage_id = None

        new_passage = False
        if passage is None:
            passage_id = self._find_same_gate_duplicate(
                lane, gate, timestamp, point, vehicle_type, track_id
            )
            if passage_id is not None:
                passage = self._passages[passage_id]
                passage["track_ids"].add(track_id)
                self._track_to_passage[track_id] = passage_id
                return {"new_passage": False, "speed_kmh": None}

            passage_id = self._find_pending_pair(
                lane, gate, timestamp, pair_window, vehicle_type
            )
            if passage_id is not None:
                passage = self._passages[passage_id]
                passage["track_ids"].add(track_id)
                self._track_to_passage[track_id] = passage_id
                self._counted_track_ids.add(track_id)
            else:
                passage_id, passage = self._new_passage(
                    track_id, lane, gate, float(direction_x), vehicle_type
                )
                new_passage = track_id not in self._counted_track_ids
                self._counted_track_ids.add(track_id)

        if gate in passage["times"]:
            return {"new_passage": new_passage, "speed_kmh": None}

        passage["times"][gate] = timestamp
        passage["points"][gate] = point
        passage["track_ids"].add(track_id)
        self._track_to_passage[track_id] = passage_id
        self._recent_events[(lane, gate)].append(
            (timestamp, point, passage_id, track_id)
        )

        measured_speed = None
        if (not passage["speed_evaluated"] and
                "A" in passage["times"] and "B" in passage["times"]):
            passage["speed_evaluated"] = True
            elapsed = abs(passage["times"]["B"] - passage["times"]["A"])
            if elapsed > 0:
                speed = (float(distance_m) / elapsed) * 3.6
                if self.min_speed_kmh <= speed <= self.max_speed_kmh:
                    passage["speed_kmh"] = speed
                    measured_speed = speed
            passage["expected_second_gate"] = False

        return {"new_passage": new_passage, "speed_kmh": measured_speed}

    def status_for_track(self, track_id):
        passage_id = self._track_to_passage.get(track_id)
        if passage_id is None:
            return {}
        passage = self._passages[passage_id]
        status = dict(passage["times"])
        status["speed_evaluated"] = passage["speed_evaluated"]
        if passage["speed_kmh"] is not None:
            status["speed_kmh"] = passage["speed_kmh"]
        return status

    def forget_track(self, track_id):
        """Cancel a partial passage when a vehicle is confirmed stationary."""
        passage_id = self._track_to_passage.pop(track_id, None)
        if passage_id is None:
            return
        passage = self._passages.pop(passage_id, None)
        if passage is None:
            return
        for associated_track in passage["track_ids"]:
            self._track_to_passage.pop(associated_track, None)
            self._counted_track_ids.discard(associated_track)
        for key, events in self._recent_events.items():
            self._recent_events[key] = [
                event for event in events if event[2] != passage_id
            ]
