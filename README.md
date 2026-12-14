# Monitoramento de tráfego

Aplicativo em Python para contar e estimar a velocidade de veículos em duas faixas usando vídeo local, câmera USB/Camo ou stream RTSP/HTTP. A aplicação mantém captura, detecção, rastreamento, privacidade e interface desacoplados da fonte de vídeo.

## Recursos

- Detecção de carros, motos, ônibus e caminhões com YOLO e rastreamento ByteTrack.
- Contagem e estimativa de velocidade por faixa, usando dois portões calibrados.
- Interface local para escolher arquivo de vídeo, câmera USB/Camo ou URL de câmera IP.
- Proteção visual local de rostos e placas, sem OCR e sem salvar recortes.
- Registro local de passagens e velocidades em `traffic_data.csv`.

## Requisitos

- Windows 10/11 recomendado; Python 3.10 ou superior.
- Dependências listadas em `requirements.txt`.
- Conexão à internet na primeira execução para baixar o modelo principal do YOLO, caso ele ainda não esteja em cache.

## Instalação e execução no Windows

Abra o PowerShell nesta pasta e execute:

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe control_panel.py
```

O painel abre no navegador em `http://127.0.0.1:8765`. Escolha um arquivo, câmera USB/Camo ou stream e clique para iniciar. Também é possível abrir `abrir_painel.bat` pelo Explorador de Arquivos.

O projeto inclui `samples/trafego_demo.mp4`, uma amostra curta anonimizada selecionada por padrão, e `calibration.json` com a calibração correspondente. Assim, o monitor pode abrir essa amostra sem pedir calibração. O vídeo original completo não faz parte do repositório.

Para executar diretamente com um vídeo:

```powershell
.\.venv\Scripts\python.exe main.py --source "C:\videos\trafego.mp4"
```

## Calibração

Para usar outra câmera ou outro vídeo, recalibre as linhas A e B e informe a distância real entre elas:

```powershell
.\.venv\Scripts\python.exe main.py --source "C:\videos\trafego.mp4" --recalibrate
```

As faixas e os portões de velocidade padrão estão configurados em `config.py`. Revise as coordenadas para cada posição de câmera. Uma calibração adequada é necessária para estimativas de velocidade úteis.

## Privacidade e dados locais

A pixelização de rostos e placas é executada localmente. Ela reduz a exposição na janela, mas a detecção pode falhar e não altera o vídeo original. Não publique gravações que possam identificar pessoas. Consulte [PRIVACIDADE_LGPD.md](PRIVACIDADE_LGPD.md) antes de usar ou compartilhar gravações.

O histórico `traffic_data.csv`, vídeos pessoais, logs, ambiente virtual e caches de Python são ignorados pelo Git. O repositório inclui a calibração de `13,2 m` da amostra e somente o vídeo anonimizado `samples/trafego_demo.mp4`. Modelos de terceiros incluídos e suas licenças são descritos em `models/privacy/THIRD_PARTY_MODELS.md`.

## Estrutura

- `config.py`: fonte e parâmetros do detector, faixas, portões e interface.
- `main.py`: captura, rastreamento, contagem, velocidade e HUD.
- `detector.py`: detectores YOLO/MOG2 e extensão futura de cor HSV.
- `tracker.py`, `passage_tracker.py`: IDs e associação dos cruzamentos.
- `calibrator.py`: calibração interativa das linhas A/B.
- `control_panel.py`, `painel.html`: seleção da fonte de vídeo.
- `privacy.py`: pixelização de rostos e placas.
- `traffic_bytetrack.yaml`: parâmetros do rastreador.

As velocidades são estimativas baseadas na distância calibrada e no instante interpolado de cruzamento. Oclusões, perspectiva, detecções perdidas e configurações inadequadas da câmera podem afetar a medição; valide o resultado com vídeos conhecidos antes de utilizá-lo como instrumento de fiscalização.

## Publicar no GitHub

1. Crie um repositório vazio no GitHub, sem gerar outro README.
2. No GitHub Desktop, escolha **File > Add Local Repository** e selecione a pasta deste projeto.
3. Faça o primeiro commit e clique em **Publish repository** para enviar o código.

O `.gitignore` exclui vídeos, calibração, registros locais, logs e o ambiente virtual. Confira a lista de arquivos antes de publicar.
