"""Painel web local, em tempo real: captura do jogo, latência, FPS e preview.

Uso (na pasta poc, com o .venv ativo e o jogo aberto):
    python painel.py                    # abre em http://127.0.0.1:8000
    python painel.py --fps 60           # limite do loop de captura (0 = sem limite)
    python painel.py --porta 8001

Arquitetura:
    thread de captura  ->  Estado (só o último valor, com Lock)  <-  servidor web
    - a captura nunca espera pela web; a web só lê o último frame e as métricas
    - /eventos : métricas por SSE (~5x por segundo)
    - /preview : vídeo MJPEG do último frame (JPEG só para visualizar; dataset é PNG)
    - /api/print : salva o último frame em PNG (pasta prints/)
O servidor escuta só em 127.0.0.1: o painel mostra a tela do jogo e não deve
ficar acessível pela rede.
"""

import argparse
import asyncio
import collections
import json
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import uvicorn
import win32gui
from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse

from janela import (MSS, PASTA_PRINTS, eh_janela_principal, listar_janelas_processo,
                    regiao_cliente, salvar_png, tornar_dpi_aware)

PASTA_WEB = Path(__file__).resolve().parent / "web"
AMOSTRAS = 300  # tamanho da janela deslizante das estatísticas e do gráfico
INTERVALO_EVENTOS = 0.2  # s entre envios de métricas (SSE)


# --- Estado compartilhado --------------------------------------------------------
class Estado:
    """Último frame e métricas. Escrito pela thread de captura, lido pela web."""

    def __init__(self):
        self.lock = threading.Lock()
        self.frame = None  # np.ndarray BGR; nunca é alterado depois de publicado
        self.seq = 0  # nº de frames capturados
        self.latencias = collections.deque(maxlen=AMOSTRAS)  # ms por captura
        self.instantes = collections.deque(maxlen=120)  # perf_counter de cada frame
        self.regiao = None
        self.titulo = ""
        self.foco = False
        self.erro = "iniciando"
        self.fps_alvo = 0.0
        self.inicio = time.perf_counter()

    def publicar(self, frame, latencia_ms, regiao, titulo, foco):
        agora = time.perf_counter()
        with self.lock:
            self.frame = frame
            self.seq += 1
            self.latencias.append(latencia_ms)
            self.instantes.append(agora)
            self.regiao, self.titulo, self.foco, self.erro = regiao, titulo, foco, None

    def falhar(self, mensagem):
        with self.lock:
            self.erro = mensagem
            self.foco = False

    def ultimo_frame(self):
        with self.lock:
            return self.seq, self.frame

    def metricas(self):
        with self.lock:
            lat = np.fromiter(self.latencias, dtype=float)
            inst = list(self.instantes)
            dados = {
                "frames": self.seq,
                "regiao": self.regiao,
                "titulo": self.titulo,
                "foco": self.foco,
                "erro": self.erro,
                "fps_alvo": self.fps_alvo,
            }
        agora = time.perf_counter()
        dados["uptime_s"] = round(agora - self.inicio, 1)
        dados["idade_frame_ms"] = round((agora - inst[-1]) * 1000, 1) if inst else None
        # FPS real: frames entregues por segundo nos últimos ~120 frames
        dados["fps"] = (round((len(inst) - 1) / (inst[-1] - inst[0]), 1)
                        if len(inst) > 1 and inst[-1] > inst[0] else 0.0)
        if lat.size:
            dados["latencia"] = {
                "ultima": round(float(lat[-1]), 2),
                "media": round(float(lat.mean()), 2),
                "p50": round(float(np.percentile(lat, 50)), 2),
                "p95": round(float(np.percentile(lat, 95)), 2),
                "max": round(float(lat.max()), 2),
            }
            dados["serie"] = [round(float(v), 2) for v in lat]
        else:
            dados["latencia"], dados["serie"] = None, []
        return dados


estado = Estado()
parar = threading.Event()


# --- Thread de captura -----------------------------------------------------------
def procurar_janela():
    janelas = [j for j in listar_janelas_processo() if eh_janela_principal(j)]
    return janelas[0]["hwnd"] if janelas else None


def loop_captura(fps_alvo):
    periodo = 1.0 / fps_alvo if fps_alvo > 0 else 0.0
    hwnd = None
    # O MSS é criado AQUI, dentro da thread que o usa: o mss não é thread-safe.
    # E é criado uma vez só (modo B do captura_bench), fora do loop.
    with MSS() as sct:
        while not parar.is_set():
            inicio_ciclo = time.perf_counter()

            if hwnd is None:
                hwnd = procurar_janela()
                if hwnd is None:
                    estado.falhar("janela do jogo não encontrada")
                    parar.wait(1.0)
                    continue

            try:
                regiao = regiao_cliente(hwnd)  # relido a cada frame: a janela pode ter sido movida
                titulo = win32gui.GetWindowText(hwnd)
            except win32gui.error:  # a janela foi fechada
                hwnd = None
                continue
            if regiao["width"] == 0 or regiao["height"] == 0:
                estado.falhar("janela minimizada")
                parar.wait(0.5)
                continue

            try:
                t0 = time.perf_counter()
                frame = np.asarray(sct.grab(regiao))[:, :, :3]  # BGRA -> BGR
                latencia_ms = (time.perf_counter() - t0) * 1000.0
            except Exception as e:  # ex.: região fora da tela
                estado.falhar(f"falha na captura: {e}")
                parar.wait(0.5)
                continue

            # Sem foco, outra janela pode estar POR CIMA do jogo e sair no frame.
            foco = win32gui.GetForegroundWindow() == hwnd
            estado.publicar(frame, latencia_ms, regiao, titulo, foco)

            if periodo:
                resto = periodo - (time.perf_counter() - inicio_ciclo)
                if resto > 0:
                    parar.wait(resto)


# --- Servidor web ----------------------------------------------------------------
app = FastAPI(title="Painel do agente L2")


@app.get("/")
def pagina():
    return FileResponse(PASTA_WEB / "index.html")


@app.get("/eventos")
async def eventos(request: Request):
    async def gerar():
        while not await request.is_disconnected():
            yield f"data: {json.dumps(estado.metricas())}\n\n"
            await asyncio.sleep(INTERVALO_EVENTOS)

    return StreamingResponse(gerar(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache"})


def codificar_jpeg(frame, qualidade, escala):
    if escala != 1.0:
        frame = cv2.resize(frame, None, fx=escala, fy=escala, interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", np.ascontiguousarray(frame),
                           [cv2.IMWRITE_JPEG_QUALITY, qualidade])
    return buf.tobytes() if ok else None


@app.get("/preview")
async def preview(request: Request, fps: float = 10.0, qualidade: int = 70, escala: float = 1.0):
    fps = min(max(fps, 1.0), 30.0)
    qualidade = min(max(qualidade, 30), 95)
    escala = min(max(escala, 0.25), 1.0)

    async def gerar():
        ultimo = -1
        while not await request.is_disconnected():
            seq, frame = estado.ultimo_frame()
            if frame is not None and seq != ultimo:
                ultimo = seq
                # codificar JPEG custa CPU: roda fora do event loop e fora da captura
                jpg = await asyncio.to_thread(codificar_jpeg, frame, qualidade, escala)
                if jpg:
                    yield (b"--frame\r\nContent-Type: image/jpeg\r\n"
                           b"Content-Length: " + str(len(jpg)).encode() + b"\r\n\r\n" + jpg + b"\r\n")
            await asyncio.sleep(1.0 / fps)

    return StreamingResponse(gerar(), media_type="multipart/x-mixed-replace; boundary=frame",
                             headers={"Cache-Control": "no-cache"})


@app.post("/api/print")
async def salvar_print():
    _, frame = estado.ultimo_frame()
    if frame is None:
        return JSONResponse({"ok": False, "erro": "nenhum frame capturado ainda"}, status_code=409)
    caminho = await asyncio.to_thread(salvar_png, np.ascontiguousarray(frame), PASTA_PRINTS, "painel")
    return {"ok": True, "arquivo": str(caminho)}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--fps", type=float, default=30.0, help="limite do loop de captura (0 = sem limite)")
    parser.add_argument("--porta", type=int, default=8000)
    args = parser.parse_args()

    tornar_dpi_aware()  # antes de ler qualquer coordenada
    estado.fps_alvo = args.fps
    threading.Thread(target=loop_captura, args=(args.fps,), daemon=True, name="captura").start()

    print(f"Painel em http://127.0.0.1:{args.porta}  (Ctrl+C para sair)")
    try:
        uvicorn.run(app, host="127.0.0.1", port=args.porta, log_level="warning")
    finally:
        parar.set()


if __name__ == "__main__":
    main()
