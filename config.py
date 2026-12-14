"""ConfiguraÃ§Ã£o do monitor de trÃ¡fego.

Para trocar a fonte no futuro, altere somente VIDEO_SOURCE. URLs RTSP/HTTP sÃ£o
tratadas como streams ao vivo; caminhos locais usam o timestamp do arquivo.
"""

from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent

# Pode ser um caminho local ou uma URL, por exemplo: "rtsp://IP_DA_CAMERA:554/stream".
VIDEO_SOURCE = str(PROJECT_DIR / "samples" / "trafego_demo.mp4")
MAX_DISPLAY_FPS = 15
VIDEO_DECODER_THREADS = 2
LIVE_STREAM_URL = "rtsp://IP_DA_CAMERA:554/stream"  # Informe o IP no painel.
LIVE_ROTATION_DEGREES = 180
RTSP_OPEN_TIMEOUT_MS = 20000
RTSP_READ_TIMEOUT_MS = 15000
# Ãndice da cÃ¢mera virtual do Camo (ou de outra webcam USB) no Windows.
# Se a cÃ¢mera aparecer em outro nÃºmero, altere aqui ou no painel.
USB_CAMERA_INDEX = 1
# O Camo expÃµe sua cÃ¢mera virtual pelo Media Foundation no Windows. A ordem
# dos Ã­ndices depende do backend, por isso o Ã­ndice acima deve ser usado com
# este backend para nÃ£o abrir outra cÃ¢mera instalada no computador.
USB_CAMERA_BACKEND = "MSMF"

FORCE_RECALIBRATE = False
CALIBRATION_FILE = PROJECT_DIR / "calibration.json"

MIN_CONTOUR_AREA = 900
MOG2_HISTORY = 500
MOG2_VAR_THRESHOLD = 32
MOG2_DETECT_SHADOWS = True
MORPH_KERNEL_SIZE = 5

# YOLO encontra a caixa inteira do veÃ­culo; ByteTrack preserva o mesmo ID.
DETECTOR_BACKEND = "yolo"
YOLO_MODEL = "yolo26n.pt"
YOLO_TRACKER = str(PROJECT_DIR / "traffic_bytetrack.yaml")
# Keep low-score detections available to ByteTrack's second association pass.
YOLO_CONFIDENCE = 0.02
YOLO_IMAGE_SIZE = 640
YOLO_CPU_THREADS = 1
# The inference worker is asynchronous and drops stale inputs, so this higher
# sampling target improves vehicle recall without queuing the display frames.
YOLO_MIN_INFERENCE_INTERVAL_SECONDS = 0.08
YOLO_POST_INFERENCE_COOLDOWN_SECONDS = 0.02
YOLO_DETECTION_CLASSES = (0, 2, 3, 5, 7)  # person and vehicles (COCO)

# Privacidade visual: modelos locais para rostos e placas, sem OCR e sem salvar
# recortes. A inferÃªncia acontece em uma thread independente do HUD.
PRIVACY_REDACTION_ENABLED = True
PRIVACY_FACE_MODEL = PROJECT_DIR / "models" / "privacy" / "face_detection_yunet_2023mar.onnx"
PRIVACY_PLATE_MODEL = PROJECT_DIR / "models" / "privacy" / "alpr_26n.pt"
PRIVACY_FACE_CONFIDENCE = 0.20
PRIVACY_PLATE_CONFIDENCE = 0.08
PRIVACY_FACE_MAX_WIDTH = 1920
PRIVACY_PLATE_IMAGE_SIZE = 512
PRIVACY_MAX_PLATE_CROPS = 2
PRIVACY_UPDATE_INTERVAL_SECONDS = 0.32
PRIVACY_POST_INFERENCE_COOLDOWN_SECONDS = 0.02
PRIVACY_FACE_SCAN_INTERVAL_SECONDS = 0.35
PRIVACY_PLATE_SCAN_INTERVAL_SECONDS = 0.75
PRIVACY_TRACK_GRACE_FRAMES = 5

# Exige deslocamento real antes de iniciar a contagem/mediÃ§Ã£o e identifica
# veÃ­culos imÃ³veis para nÃ£o tratÃ¡-los como trÃ¡fego.
STATIONARY_CONFIRMATION_SECONDS = 1.0
MOTION_HISTORY_SECONDS = 2.0
MOTION_MIN_WINDOW_SECONDS = 0.50
MOTION_MIN_DISPLACEMENT_PIXELS = 12
MOTION_MIN_SPEED_PIXELS_PER_SECOND = 8.0
MOTION_MIN_DIRECTIONAL_COHERENCE = 0.70
MOTION_MIN_PATH_EFFICIENCY = 0.55
MOTION_MAX_FIT_ERROR_PIXELS = 24.0
MOTION_STOP_CONFIRMATION_SECONDS = 1.5
MOTION_TRACK_RESET_SECONDS = 3.5
DISPLAY_BOX_PREDICTION_MAX_SECONDS = 0.50
DISPLAY_MOVING_TRACK_MAX_AGE_SECONDS = 1.0
# Overlap proportion (relative to the target box) that suspends motion promotion
# for non-moving tracks while adjacent vehicles occlude one another.
MOTION_OCCLUSION_OVERLAP_RATIO = 0.08

TRACKER_MAX_DISTANCE = 180
TRACKER_MAX_DISAPPEARED = 15

WINDOW_NAME = "Monitoramento de trÃ¡fego"
DISPLAY_SCALE = 0.60  # Compensa a escala de tela do Windows para exibir o quadro completo.

# Corredor da rua traÃ§ado a partir das linhas vermelhas da imagem enviada.
# Coordenadas em pixels para uma referÃªncia de 1920x1080; o detector escala
# automaticamente esses pontos para a resoluÃ§Ã£o efetiva da fonte.
ROAD_ROI_REFERENCE_SIZE = (1920, 1080)
ROAD_ROI_POINTS = [
    # Limite junto Ã  calÃ§ada (parte superior da via).
    (0, 565), (160, 560), (300, 545), (500, 515), (700, 485),
    (900, 455), (1100, 420), (1300, 385), (1500, 350),
    (1700, 315), (1830, 285), (1919, 275),
    # Limite junto Ã  grade (parte inferior da via), incluindo as duas faixas.
    (1919, 610), (1800, 630), (1650, 680), (1500, 740),
    (1350, 805), (1200, 870), (1050, 930), (900, 980),
    (750, 1030), (600, 1080), (0, 1080),
]

# PolÃ­gonos das faixas traÃ§ados sobre a captura da janela enviada.
# As coordenadas sÃ£o da captura de tela: o vÃ­deo comeÃ§a em y=29 e ocupa
# aproximadamente 1800x1012 pixels; o detector adapta os polÃ­gonos Ã  resoluÃ§Ã£o.
LANE_REFERENCE_REGION = (0, 29, 1800, 1012)  # x, y, largura, altura
LANE_AMBIGUITY_MARGIN_PIXELS = 2.0
LANE_MIN_INTERIOR_MARGIN_PIXELS = 0.0
LANE_CLASSIFICATION_POINT_FRACTION = 0.90
LANE_CLASSIFICATION_MIN_VOTES = 2
LANE_CLASSIFICATION_WINDOW = 5
LANE_GATE_REPLAY_SECONDS = 10.0
MIN_MEASURABLE_SPEED_KMH = 5.0
MAX_MEASURABLE_SPEED_KMH = 160.0
MAX_GATE_TRAVEL_SECONDS = 25.0
GATE_ENDPOINT_TOLERANCE_PIXELS = 12.0
GATE_EVIDENCE_ENDPOINT_TOLERANCE_PIXELS = 12.0
GATE_EVIDENCE_MIN_DISPLACEMENT_PIXELS = 8.0
GATE_EVIDENCE_MIN_SPEED_PIXELS_PER_SECOND = 5.0
GATE_SAME_TRACK_DUPLICATE_SECONDS = 1.2
LANE_POLYGONS = {
    "ESQUERDA": [
        # Limite junto Ã  calÃ§ada, seguindo da esquerda para a direita.
        (0, 558), (150, 554), (281, 540), (469, 512), (656, 483),
        (844, 455), (1031, 423), (1219, 390), (1406, 357),
        (1594, 324), (1716, 296), (1799, 287),
        # DivisÃ³ria entre as faixas, retornando para a esquerda.
        (1800, 435), (1558, 490), (1400, 470), (1300, 495),
        (1150, 525), (1000, 565), (800, 610), (600, 655),
        (430, 700), (280, 741), (0, 687),
    ],
    "DIREITA": [
        # A mesma divisÃ³ria; a faixa direita segue atÃ© a borda prÃ³xima da cÃ¢mera.
        (280, 741), (430, 700), (600, 655), (800, 610), (1000, 565),
        (1150, 525), (1300, 495),
        # Pequena zona de entrada na linha A: o carro jÃ¡ estÃ¡ na pista quando
        # cruza A, embora seu ponto inferior ainda esteja perto da divisÃ³ria.
        (1400, 470), (1558, 490),
        (1550, 590), (1480, 640), (1400, 700), (1300, 770),
        (1200, 830), (1050, 900), (900, 950), (750, 970),
        # A faixa continua atÃ© o canto inferior esquerdo da imagem; assim,
        # veÃ­culos prÃ³ximos da cÃ¢mera nÃ£o ficam fora do polÃ­gono.
        (605, 964), (450, 1010), (250, 1070), (0, 1080), (0, 687),
    ],
}

# Portais de velocidade em coordenadas do frame 1920x1080.
# A faixa direita usa as linhas A/B da calibration.json. A esquerda tem um par
# prÃ³prio porque as linhas calibradas originalmente quase tangenciavam essa faixa.
# A distÃ¢ncia fÃ­sica informada pelo usuÃ¡rio (13,2 m) Ã© aplicada aos dois pares.
LANE_SPEED_LINE_OVERRIDES = {
    "ESQUERDA": {
        # Os dois portÃµes atravessam toda a faixa superior, usando os limites
        # que foram delimitados na imagem enviada (referÃªncia 1920 x 1080).
        "A": ((1070, 426), (1154, 546)),
        "B": ((474, 520), (599, 677)),
    },
    "DIREITA": {
        # Both gate orders are accepted; pairings use lane, track ID, and time.
        "B": ((122, 482), (858, 1218)),
        "A": ((1360, 430), (1580, 660)),
    },
}
LANE_SPEED_LINE_REFERENCE_SIZE = (1920, 1080)

# PainÃ©is compactos sob o painel principal. A faixa esquerda fica Ã  esquerda
# da imagem e a faixa direita Ã  direita.
SPEEDOMETER_REFERENCE_SIZE = (1920, 1080)
SPEEDOMETER_BOXES = {
    # Mostradores iguais, posicionados nas extremidades superiores do vÃ­deo.
    # A faixa direita fica Ã  esquerda da tela, conforme o sentido do trÃ¡fego.
    "DIREITA": (24, 230, 430, 175),
    "ESQUERDA": (1466, 230, 430, 175),
}

# Eventos confirmados de passagem e velocidade sÃ£o acumulados neste CSV.
TRAFFIC_DATA_FILE = PROJECT_DIR / "traffic_data.csv"

