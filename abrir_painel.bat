@echo off
cd /d "%~dp0"
set "PANEL_URL=http://127.0.0.1:8765/"

rem Se o servidor ja estiver aberto, apenas abre outra guia no navegador.
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -c "import urllib.request; urllib.request.urlopen('%PANEL_URL%', timeout=2).close()" >nul 2>nul
) else (
    py -c "import urllib.request; urllib.request.urlopen('%PANEL_URL%', timeout=2).close()" >nul 2>nul
)

if not errorlevel 1 (
    if exist ".venv\Scripts\python.exe" (
        ".venv\Scripts\python.exe" -c "import webbrowser; webbrowser.open('%PANEL_URL%', new=2)"
    ) else (
        py -c "import webbrowser; webbrowser.open('%PANEL_URL%', new=2)"
    )
    exit /b 0
)

if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" control_panel.py
) else (
    py control_panel.py
)

if errorlevel 1 (
    echo O painel nao iniciou. Verifique as dependencias e tente novamente.
    pause
)
