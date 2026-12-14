"""Calibração visual das linhas A e B em um frame."""

import json
from pathlib import Path

import cv2


class LineCalibrator:
    """Permite marcar dois segmentos, com dois cliques por linha."""

    def __init__(self, frame):
        self.frame = frame.copy()
        self.points = {"A": [], "B": []}
        self.active_line = "A"

    def _on_mouse(self, event, x, y, flags, userdata):
        if event == cv2.EVENT_LBUTTONDOWN:
            line_points = self.points[self.active_line]
            if len(line_points) < 2:
                line_points.append((int(x), int(y)))
            else:
                self.points[self.active_line] = [(int(x), int(y))]

    def _draw(self):
        view = self.frame.copy()
        colors = {"A": (0, 220, 255), "B": (255, 120, 0)}
        for name, pts in self.points.items():
            color = colors[name]
            for point in pts:
                cv2.circle(view, point, 7, color, -1)
            if len(pts) == 2:
                cv2.line(view, pts[0], pts[1], color, 3)
            cv2.putText(view, f"Linha {name}", (18, 35 if name == "A" else 66),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2, cv2.LINE_AA)
        instructions = "Clique 2 pontos da linha ativa | A/B: selecionar | U: desfazer | ENTER: salvar | ESC: sair"
        cv2.putText(view, instructions, (18, view.shape[0] - 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
        return view

    def collect(self):
        cv2.namedWindow("Calibracao", cv2.WINDOW_NORMAL)
        cv2.setMouseCallback("Calibracao", self._on_mouse)
        try:
            while True:
                cv2.imshow("Calibracao", self._draw())
                key = cv2.waitKey(20) & 0xFF
                if key == ord("a"):
                    self.active_line = "A"
                elif key == ord("b"):
                    self.active_line = "B"
                elif key == ord("u"):
                    points = self.points[self.active_line]
                    if points:
                        points.pop()
                elif key in (10, 13) and all(len(p) == 2 for p in self.points.values()):
                    return self.points
                elif key == 27:
                    return None
        finally:
            cv2.destroyWindow("Calibracao")


def calibrate(frame, output_path):
    """Interage com o usuário e grava coordenadas e distância em JSON."""
    points = LineCalibrator(frame).collect()
    if points is None:
        raise RuntimeError("Calibração cancelada pelo usuário.")

    while True:
        raw = input("Distância real entre as linhas A e B, em metros: ").strip().replace(",", ".")
        try:
            distance_m = float(raw)
            if distance_m > 0:
                break
        except ValueError:
            pass
        print("Informe uma distância numérica maior que zero.")

    data = {
        "line_a": [list(p) for p in points["A"]],
        "line_b": [list(p) for p in points["B"]],
        "distance_m": distance_m,
    }
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(f"Calibração salva em: {path}")
    return data


def load_calibration(path):
    # Calibration files may be saved by Windows editors that add a UTF-8 BOM.
    with Path(path).open("r", encoding="utf-8-sig") as file:
        data = json.load(file)
    for key in ("line_a", "line_b"):
        if len(data[key]) != 2 or any(len(point) != 2 for point in data[key]):
            raise ValueError(f"Formato inválido para {key} em {path}")
    if float(data["distance_m"]) <= 0:
        raise ValueError("distance_m precisa ser maior que zero.")
    return data
