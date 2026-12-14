"""Painel local para alternar entre vídeo, câmera IP e webcam USB."""

import json
import os
import subprocess
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

import config


PROJECT_DIR = Path(__file__).resolve().parent
PAGE_FILE = PROJECT_DIR / "painel.html"
VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".m4v"}
HOST = "127.0.0.1"
PORT = 8765
CAMO_APP_ID = "ReincubateLtd.CamoStudio_9bq3v28c93p4r!App"
_camo_launch_lock = threading.Lock()
_camo_last_launch = 0.0


def open_camo_studio():
    """Activate the installed Camo Studio Windows app from the local panel."""
    global _camo_last_launch
    if os.name != "nt":
        return {"ok": False, "message": "A abertura automática do Camo requer Windows."}

    with _camo_launch_lock:
        now = time.monotonic()
        if now - _camo_last_launch < 8.0:
            return {"ok": True, "message": "Camo Studio já foi aberto."}
        try:
            subprocess.Popen(
                ["explorer.exe", f"shell:AppsFolder\\{CAMO_APP_ID}"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except OSError as exc:
            return {"ok": False, "message": f"Não foi possível abrir o Camo Studio: {exc}"}
        _camo_last_launch = now
    return {"ok": True, "message": "Camo Studio aberto. Conecte o iPhone por USB e aguarde a imagem."}


def available_videos():
    """Lista vídeos do projeto e da pasta do vídeo padrão, sem copiar arquivos."""
    folders = {PROJECT_DIR}
    default_video = Path(config.VIDEO_SOURCE)
    if not str(config.VIDEO_SOURCE).lower().startswith(("rtsp://", "http://", "https://")):
        folders.add(default_video.parent)

    found = {}
    for folder in folders:
        if not folder.is_dir():
            continue
        for path in folder.iterdir():
            if path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS:
                found[str(path.resolve())] = path
    return sorted(found, key=lambda item: item.lower())


class MonitorController:
    def __init__(self):
        self._lock = threading.Lock()
        self.process = None
        self.source = None
        self.mode = None
        self.last_error = None

    @staticmethod
    def _stop_detached_project_monitors():
        """Fecha uma instância antiga do main.py aberta fora deste painel."""
        if os.name != "nt":
            return
        project = str(PROJECT_DIR).replace("'", "''")
        script = f"""
$project = '{project}'
$items = @(Get-CimInstance Win32_Process -Filter "name = 'python.exe' or name = 'pythonw.exe'")
$roots = $items | Where-Object {{
    $_.CommandLine -and $_.CommandLine -match 'main[.]py' -and
    $_.CommandLine -like "*$project*"
}}
foreach ($item in $roots) {{
    & taskkill.exe /PID $item.ProcessId /T /F *> $null
}}
"""
        subprocess.run(
            ["powershell", "-NoProfile", "-Command", script],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )

    def stop(self):
        with self._lock:
            process = self.process
            if process is not None and process.poll() is None:
                if os.name == "nt":
                    subprocess.run(
                        ["taskkill.exe", "/PID", str(process.pid), "/T", "/F"],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        check=False,
                    )
                else:
                    process.terminate()
                    try:
                        process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        process.kill()
            self.process = None
            self.source = None
            self.mode = None
            self.last_error = None
        self._stop_detached_project_monitors()

    def start(self, mode, source):
        source = str(source).strip().strip('"')
        if mode == "video":
            video_path = Path(source).expanduser()
            if not video_path.is_file():
                raise ValueError("Selecione um arquivo de vídeo existente.")
            if video_path.suffix.lower() not in VIDEO_EXTENSIONS:
                raise ValueError("Formato não suportado. Use MP4, MOV, AVI, MKV ou M4V.")
            source = str(video_path.resolve())
        elif mode == "live":
            parsed = urlparse(source)
            if parsed.scheme.lower() not in {"rtsp", "http", "https"} or not parsed.netloc:
                raise ValueError("Informe um endereço RTSP ou HTTP válido.")
        elif mode == "usb":
            try:
                camera_index = int(source)
            except ValueError as exc:
                raise ValueError("Informe o índice numérico da câmera USB.") from exc
            if not 0 <= camera_index <= 9:
                raise ValueError("O índice da câmera USB deve estar entre 0 e 9.")
            source = f"webcam:{camera_index}"
        else:
            raise ValueError("Escolha vídeo gravado, câmera ao vivo ou câmera USB.")

        self.stop()
        python = PROJECT_DIR / ".venv" / "Scripts" / "python.exe"
        python_executable = str(python) if python.is_file() else sys.executable
        stdout_path = PROJECT_DIR / "run.log"
        stderr_path = PROJECT_DIR / "run-error.log"
        creationflags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)

        try:
            with stdout_path.open("a", encoding="utf-8") as stdout_file, \
                    stderr_path.open("w", encoding="utf-8") as stderr_file:
                process = subprocess.Popen(
                    [python_executable, "main.py", "--source", source],
                    cwd=PROJECT_DIR,
                    stdin=subprocess.DEVNULL,
                    stdout=stdout_file,
                    stderr=stderr_file,
                    creationflags=creationflags,
                )
        except OSError as exc:
            raise RuntimeError(f"Não foi possível iniciar o monitor: {exc}") from exc

        with self._lock:
            self.process = process
            self.source = source
            self.mode = mode
            self.last_error = None
        labels = {"video": "vídeo gravado", "live": "câmera ao vivo", "usb": "câmera USB"}
        label = labels[mode]
        return {"ok": True, "message": f"Monitor iniciado com {label}.", "pid": process.pid}

    def status(self):
        with self._lock:
            process = self.process
            running = process is not None and process.poll() is None
            if process is not None and not running and process.returncode not in (None, 0):
                error_file = PROJECT_DIR / "run-error.log"
                try:
                    error_text = error_file.read_text(encoding="utf-8", errors="replace")
                    useful_lines = [line.strip() for line in error_text.splitlines() if line.strip()]
                    self.last_error = "\n".join(useful_lines[-4:]) or "O monitor encerrou com erro."
                except OSError:
                    self.last_error = "O monitor encerrou com erro."
            return {
                "running": running,
                "mode": self.mode if running else None,
                "source": self.source if running else None,
                "pid": process.pid if running else None,
                "error": self.last_error if not running else None,
            }


controller = MonitorController()


class RequestHandler(BaseHTTPRequestHandler):
    def _send_json(self, data, status=200):
        payload = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self):
        if self.path == "/":
            try:
                page = PAGE_FILE.read_bytes()
            except OSError:
                self.send_error(500, "Não foi possível ler painel.html")
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(page)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(page)
            return
        if self.path == "/api/options":
            self._send_json({
                "videos": available_videos(),
                "default_video": str(config.VIDEO_SOURCE),
                "live_url": str(getattr(config, "LIVE_STREAM_URL", "")),
                "usb_camera_index": int(getattr(config, "USB_CAMERA_INDEX", 0)),
            })
            return
        if self.path == "/api/status":
            self._send_json(controller.status())
            return
        self.send_error(404)

    def do_POST(self):
        if self.path == "/api/camo/open":
            result = open_camo_studio()
            self._send_json(result, status=200 if result["ok"] else 500)
            return
        if self.path == "/api/start":
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length <= 0 or length > 16_384:
                    raise ValueError("Requisição inválida.")
                data = json.loads(self.rfile.read(length).decode("utf-8"))
                result = controller.start(data.get("mode"), data.get("source", ""))
                self._send_json(result)
            except (ValueError, json.JSONDecodeError) as exc:
                self._send_json({"ok": False, "message": str(exc)}, status=400)
            except Exception as exc:
                self._send_json({"ok": False, "message": str(exc)}, status=500)
            return
        if self.path == "/api/stop":
            controller.stop()
            self._send_json({"ok": True, "message": "Monitor encerrado."})
            return
        self.send_error(404)

    def log_message(self, _format, *_args):
        # Mantém o terminal limpo durante o uso normal do painel.
        return


def main():
    if not PAGE_FILE.is_file():
        raise FileNotFoundError(f"Página não encontrada: {PAGE_FILE}")
    server = ThreadingHTTPServer((HOST, PORT), RequestHandler)
    server.daemon_threads = True
    # Evita deixar o monitor antigo aberto fora do painel.
    controller._stop_detached_project_monitors()
    address = f"http://{HOST}:{PORT}"
    print(f"Painel do monitor disponível em {address}")
    webbrowser.open(address, new=2)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        controller.stop()
        server.server_close()


if __name__ == "__main__":
    main()
