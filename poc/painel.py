"""Painel web local, em tempo real: captura do jogo, latência, FPS e preview.

Uso (na pasta poc, com o .venv ativo e o jogo aberto):
    python painel.py                    # abre em http://127.0.0.1:8000
    python painel.py --captura tela     # captura pela tela (mss): o jogo precisa estar visível
    python painel.py --fps 60           # limite de FPS da captura (0 = sem limite)
    python painel.py --porta 8001

Modos de captura:
    janela (padrão): Windows Graphics Capture (pacote windows-capture). Captura a
        janela do jogo mesmo COBERTA por outras janelas. Não funciona com a janela
        minimizada (o Windows para de desenhar o jogo).
    tela: mss. Fotografa a região da tela; o que estiver por cima do jogo sai na imagem.

Arquitetura:
    thread de captura  ->  Estado (só o último valor, com Lock)  <-  servidor web
    thread de leitura (10/s): lê barras, números, XP, buffs e alvo do último frame,
        atualiza os rastreadores e entrega ao gravador (se estiver gravando)
    thread de entrada (~125/s): teclas/mouse do jogador, para o gravador (só leitura)
    thread do detector (5/s): YOLO no último frame (mobs na tela), usado pela leitura e pelo preview
    modo sombra: a cada leitura o modelo de imitação e as regras sugerem uma tecla (sem enviar
        nada) e a sugestão é comparada com a tecla que o jogador apertou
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
import ctypes
import json
import threading
import time
from ctypes import wintypes
from pathlib import Path

import cv2
import numpy as np
import uvicorn
import win32gui
from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse

import alvo
import detector
import gravador
import sombra
from barras import carregar_rois, desenhar_rois, ler_barras
from buffs import (RastreadorBuffs, carregar_biblioteca, coletar_novos, desenhar_buffs,
                   ler_buffs)
from numeros import carregar_templates, ler_numeros
from xp import RastreadorXP, carregar_templates_xp, ler_xp
from janela import (MSS, PASTA_PRINTS, eh_janela_principal, listar_janelas_processo,
                    regiao_cliente, salvar_png, tornar_dpi_aware)

PASTA_WEB = Path(__file__).resolve().parent / "web"
AMOSTRAS = 300  # tamanho da janela deslizante das estatísticas e do gráfico
INTERVALO_EVENTOS = 0.2  # s entre envios de métricas (SSE)
LIMIAR_PRETO = 10  # frame com todos os pixels abaixo disso = provavelmente captura bloqueada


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
        self.aviso = None  # problema que não impede a captura (ex.: frames pretos)
        self.modo = ""
        self.fps_alvo = 0.0
        self.inicio = time.perf_counter()
        self.hwnd = None
        self.jogo = {}  # última leitura do estado do jogo (thread de leitura)

    def publicar(self, frame, latencia_ms, regiao, titulo, foco, aviso=None, hwnd=None):
        agora = time.perf_counter()
        with self.lock:
            self.frame = frame
            self.hwnd = hwnd
            self.seq += 1
            self.latencias.append(latencia_ms)
            self.instantes.append(agora)
            self.regiao, self.titulo, self.foco, self.erro = regiao, titulo, foco, None
            self.aviso = aviso

    def falhar(self, mensagem):
        with self.lock:
            self.erro = mensagem
            self.foco = False

    def ultimo_frame(self):
        with self.lock:
            return self.seq, self.frame

    def instante_ultimo_frame(self):
        with self.lock:
            return self.instantes[-1] if self.instantes else None

    def publicar_jogo(self, jogo):
        with self.lock:
            self.jogo = jogo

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
                "aviso": self.aviso,
                "modo": self.modo,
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

        with self.lock:
            jogo = self.jogo
        for chave in ("barras", "numeros", "xp", "buffs", "alvo", "tempo_barras_ms", "tempo_numeros_ms",
                      "tempo_xp_ms", "tempo_buffs_ms", "tempo_alvo_ms", "tempo_leitura_ms", "mundo"):
            dados[chave] = jogo.get(chave)
        if jogo.get("aviso_tamanho") and not dados["aviso"]:
            dados["aviso"] = jogo["aviso_tamanho"]
        dados["gravacao"] = GRAVADOR.status()
        dados["sombra"] = SOMBRA.status()
        dados["entrada"] = dict(zip(("foco", "mouse", "teclas"), ENTRADA.snapshot())) if ENTRADA else None
        return dados


def ler_jogo(frame, agora):
    """Todas as leituras do frame + atualização dos rastreadores (só na thread de leitura)."""
    dados = {}
    esperado = ROIS.get("tamanho_cliente")
    if esperado and [frame.shape[1], frame.shape[0]] != list(esperado):
        dados["aviso_tamanho"] = (f"janela do jogo com {frame.shape[1]}x{frame.shape[0]}, mas as ROIs são "
                                  f"para {esperado[0]}x{esperado[1]}: XP e alvo não serão lidos certo. "
                                  "Volte a janela ao tamanho original.")
    t_inicio = t0 = time.perf_counter()
    dados["barras"] = ler_barras(frame, ROIS)
    dados["tempo_barras_ms"] = round((time.perf_counter() - t0) * 1000, 3)
    t0 = time.perf_counter()
    dados["numeros"] = ler_numeros(frame, ROIS, TEMPLATES, dados["barras"])
    dados["tempo_numeros_ms"] = round((time.perf_counter() - t0) * 1000, 3)
    t0 = time.perf_counter()
    leitura_xp = ler_xp(frame, ROIS, TEMPLATES_XP)
    dados["tempo_xp_ms"] = round((time.perf_counter() - t0) * 1000, 3)
    RASTREADOR_XP.atualizar(agora, leitura_xp)
    dados["xp"] = {"leitura": leitura_xp, **RASTREADOR_XP.resumo(agora)}
    t0 = time.perf_counter()
    leitura_buffs = ler_buffs(frame, ROIS, BIBLIOTECA_BUFFS)
    dados["tempo_buffs_ms"] = round((time.perf_counter() - t0) * 1000, 3)
    RASTREADOR_BUFFS.atualizar(agora, leitura_buffs)
    dados["buffs"] = {"slots": len(leitura_buffs["icones"]),
                      "desconhecidos": leitura_buffs["desconhecidos"],
                      "biblioteca": len(BIBLIOTECA_BUFFS),
                      "ativos": RASTREADOR_BUFFS.ativos(agora)}
    t0 = time.perf_counter()
    leitura_alvo = alvo.ler_alvo(frame, ROIS, BIBLIOTECA_ALVO)
    dados["tempo_alvo_ms"] = round((time.perf_counter() - t0) * 1000, 3)
    RASTREADOR_ALVO.atualizar(agora, leitura_alvo)
    dados["alvo"] = {"leitura": {k: v for k, v in leitura_alvo.items() if k != "x_fim"},
                     "nomes_salvos": len(BIBLIOTECA_ALVO["nomes"]),
                     **RASTREADOR_ALVO.resumo(agora)}
    dados["mundo"] = (DETECTOR.resumo(agora) if DETECTOR
                      else {"ativo": False, "erro": "detector desligado (--sem-yolo)"})
    dados["tempo_leitura_ms"] = round((time.perf_counter() - t_inicio) * 1000, 3)
    return dados


def loop_deteccao(hz=5):
    """YOLO no último frame, no seu próprio ritmo (a GPU é dividida com o jogo)."""
    periodo = 1.0 / hz
    proximo = time.perf_counter()
    ultimo_seq = None
    while not parar.is_set():
        seq, frame = estado.ultimo_frame()
        if DETECTOR is not None and DETECTOR.ativo and frame is not None and seq != ultimo_seq:
            ultimo_seq = seq
            try:
                DETECTOR.passo(seq, np.ascontiguousarray(frame))
            except Exception as erro:
                print("detector:", repr(erro))
        proximo += periodo
        espera = proximo - time.perf_counter()
        if espera > 0:
            time.sleep(espera)
        else:
            proximo = time.perf_counter()


def loop_leitura(hz=10):
    """Lê o estado do jogo a cada novo frame (até `hz` vezes/s) e alimenta o gravador.

    Antes a leitura era feita a cada envio de métricas: com duas abas abertas os
    rastreadores (XP, kills) eram atualizados em dobro. Agora há um único leitor.
    """
    periodo = 1.0 / hz
    proximo = time.perf_counter()
    ultimo_seq = None
    while not parar.is_set():
        seq, frame = estado.ultimo_frame()
        if frame is not None and seq != ultimo_seq:  # frame repetido não é lido de novo
            ultimo_seq = seq
            t_frame = estado.instante_ultimo_frame()
            agora = time.perf_counter()
            try:
                jogo = ler_jogo(frame, agora)
                estado.publicar_jogo(jogo)
                GRAVADOR.registrar(agora, seq, frame, jogo)
                foco = ENTRADA.snapshot()[0] if ENTRADA else estado.foco
                SOMBRA.passo(agora, jogo, foco=foco, t_frame=t_frame)
            except Exception as erro:
                print("leitura:", repr(erro))
        proximo += periodo
        espera = proximo - time.perf_counter()
        if espera > 0:
            time.sleep(espera)
        else:
            proximo = time.perf_counter()  # atrasou: não tenta compensar em rajada


def alternar_gravacao(fps_frames=None, escala=None, acao=None):
    """Liga/desliga a gravação. Devolve (ok, info).

    acao="iniciar"/"parar" (botão do painel): pedido repetido é ignorado, então um
    clique duplo não para a gravação que acabou de começar. acao=None (tecla Pause): alterna.
    """
    if acao == "iniciar" and GRAVADOR.ativo:
        return True, str(GRAVADOR.pasta)
    if acao == "parar" and not GRAVADOR.ativo:
        return True, GRAVADOR.ultimo_resumo or "nenhuma gravação ativa"
    if GRAVADOR.ativo:
        return True, GRAVADOR.parar()
    with estado.lock:
        hwnd, frame = estado.hwnd, estado.frame
    if hwnd is None or frame is None:
        return False, "janela do jogo não encontrada"
    pasta = GRAVADOR.iniciar(hwnd=hwnd, tamanho=[frame.shape[1], frame.shape[0]], rois=ROIS,
                             fps_frames=fps_frames, escala=escala, teclas=list(TECLAS))
    return True, str(pasta)


ROIS = carregar_rois()  # rois.json: coordenadas relativas à área cliente
TEMPLATES = carregar_templates()  # templates/digitos/*.png (python numeros.py coletar ...)
TEMPLATES_XP = carregar_templates_xp()  # templates/xp/*.png (python xp.py coletar ...)
RASTREADOR_XP = RastreadorXP(janela_s=900)  # XP/hora numa janela de 15 min
BIBLIOTECA_BUFFS = carregar_biblioteca()  # templates/buffs/*.png (nomeados por você)
RASTREADOR_BUFFS = RastreadorBuffs(tolerancia_s=2.0)  # tolera o piscar do ícone
BIBLIOTECA_ALVO = alvo.carregar_biblioteca()  # templates/alvo: moldura + nomes de mobs
RASTREADOR_ALVO = alvo.RastreadorAlvo()  # estado estável do alvo + kills
GRAVADOR = gravador.Gravador()  # pasta definida em main (--gravacoes)
DETECTOR = None  # detector.Detector, criado em main (--yolo / --sem-yolo)
SOMBRA = sombra.Sombra()  # modelos/imitacao.pkl (ou --modelo); sem modelo, fica desligado
ENTRADA = None  # gravador.MonitorEntrada, criado em main
TECLAS = dict(gravador.TECLAS_PADRAO)
estado = Estado()
parar = threading.Event()


# --- Thread de captura -----------------------------------------------------------
def procurar_janela():
    janelas = [j for j in listar_janelas_processo() if eh_janela_principal(j)]
    return janelas[0]["hwnd"] if janelas else None


def loop_captura_tela(fps_alvo):
    """Modo tela (mss): latência = tempo da cópia da região da tela."""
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
            estado.publicar(frame, latencia_ms, regiao, titulo, foco, hwnd=hwnd)

            if periodo:
                resto = periodo - (time.perf_counter() - inicio_ciclo)
                if resto > 0:
                    parar.wait(resto)


def offset_cliente(hwnd):
    """Posição (x, y) da área cliente DENTRO do frame do WGC.

    O WGC entrega a janela visível inteira (barra de título e borda incluídas), cujo
    retângulo é o DWMWA_EXTENDED_FRAME_BOUNDS. GetWindowRect não serve: no Windows 10/11
    ele inclui bordas invisíveis de redimensionamento.
    """
    rect = wintypes.RECT()
    DWMWA_EXTENDED_FRAME_BOUNDS = 9
    falhou = ctypes.windll.dwmapi.DwmGetWindowAttribute(
        wintypes.HWND(hwnd), DWMWA_EXTENDED_FRAME_BOUNDS, ctypes.byref(rect), ctypes.sizeof(rect))
    if falhou:
        rect.left, rect.top, _, _ = win32gui.GetWindowRect(hwnd)
    x, y = win32gui.ClientToScreen(hwnd, (0, 0))
    return x - rect.left, y - rect.top


def criar_captura_janela(hwnd, fps_alvo, recursos):
    from windows_capture import WindowsCapture  # só exigido no modo janela

    return WindowsCapture(
        cursor_capture=False,
        # sem a borda amarela: só no Windows 11
        draw_border=False if recursos["sem_borda"] else None,
        # limite de FPS feito pelo próprio Windows: só em versões recentes do Windows 11
        minimum_update_interval=(int(1000 / fps_alvo)
                                 if recursos["intervalo"] and fps_alvo > 0 else None),
        window_hwnd=hwnd,  # pelo HWND: o título muda depois do login
    )


def desligar_recurso(recursos, erro):
    """Desliga o recurso opcional que o Windows recusou. Devolve False se não sobrou nenhum."""
    msg = str(erro).lower()
    if recursos["intervalo"] and "update interval" in msg:
        recursos["intervalo"] = False
    elif recursos["sem_borda"] and "border" in msg:
        recursos["sem_borda"] = False
    elif recursos["intervalo"]:  # mensagem desconhecida: desliga um opcional por vez
        recursos["intervalo"] = False
    elif recursos["sem_borda"]:
        recursos["sem_borda"] = False
    else:
        return False
    print(f"Captura de janela: recurso não suportado, tentando sem ele ({erro})")
    return True


def loop_captura_janela(fps_alvo):
    """Modo janela (WGC): o Windows ENTREGA cada frame novo por callback.

    Latência aqui = tempo para copiar e recortar o frame entregue (não há "tirar print").
    O FPS mostra quantos frames o Windows entregou, o que revela se o jogo reduz o FPS
    quando perde o foco.
    """
    recursos = {"intervalo": True, "sem_borda": True}  # opcionais; desligados se o Windows recusar
    periodo = 1.0 / fps_alvo if fps_alvo > 0 else 0.0
    while not parar.is_set():
        hwnd = procurar_janela()
        if hwnd is None:
            estado.falhar("janela do jogo não encontrada")
            parar.wait(1.0)
            continue

        encerrada = threading.Event()
        proximo = [0.0]  # instante (perf_counter) a partir do qual o próximo frame é aceito

        def on_frame_arrived(frame, controle):
            if parar.is_set():
                controle.stop()
                return
            # Sem o limite do Windows, o limite de FPS é feito aqui: descarta o frame
            # ANTES de copiar, então frames descartados quase não custam nada.
            # Agenda fixa (próximo += período), e não "tempo desde o último aceito": com
            # frames chegando a ~60 FPS com variação, a regra antiga descartava frames que
            # chegavam 0,1 ms antes e o FPS real caía para ~24 com limite 30.
            if periodo and not recursos["intervalo"]:
                agora = time.perf_counter()
                if agora < proximo[0]:
                    return
                proximo[0] += periodo
                if proximo[0] < agora:  # atrasou (ou 1º frame): reancora, sem rajada
                    proximo[0] = agora + periodo
            try:
                t0 = time.perf_counter()
                regiao = regiao_cliente(hwnd)
                ox, oy = offset_cliente(hwnd)
                w, h = regiao["width"], regiao["height"]
                # .copy(): o buffer do frame só é válido durante este callback
                img = frame.frame_buffer[oy:oy + h, ox:ox + w, :3].copy()
                latencia_ms = (time.perf_counter() - t0) * 1000.0
                if img.shape[:2] != (h, w):
                    estado.falhar(f"recorte fora do frame ({frame.width}x{frame.height}, "
                                  f"offset {ox},{oy})")
                    return
                aviso = None
                if int(img.max()) < LIMIAR_PRETO:
                    aviso = ("frames pretos: o jogo pode estar bloqueando a captura de janela; "
                             "use --captura tela")
                estado.publicar(img, latencia_ms, regiao, win32gui.GetWindowText(hwnd),
                                win32gui.GetForegroundWindow() == hwnd, aviso, hwnd=hwnd)
            except Exception as e:  # exceção aqui derrubaria a sessão de captura
                estado.falhar(f"falha no frame: {e}")

        def on_closed():
            encerrada.set()

        try:
            cap = criar_captura_janela(hwnd, fps_alvo, recursos)
            cap.frame_handler, cap.closed_handler = on_frame_arrived, on_closed
            controle = cap.start_free_threaded()
        except Exception as e:
            if desligar_recurso(recursos, e):
                continue
            estado.falhar(f"não consegui iniciar a captura de janela: {e}")
            parar.wait(2.0)
            continue

        # Supervisiona a sessão: janela fechada ou minimizada.
        while not (parar.is_set() or encerrada.is_set() or controle.is_finished()):
            if not win32gui.IsWindow(hwnd):
                break
            if win32gui.IsIconic(hwnd):
                estado.falhar("janela minimizada: o Windows não desenha o jogo")
            parar.wait(0.5)
        try:
            controle.stop()
        except Exception:
            pass
        if not parar.is_set():
            parar.wait(1.0)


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


def codificar_jpeg(frame, qualidade, escala, rois=False):
    if rois:
        copia = frame
        frame = desenhar_rois(frame, ROIS)  # desenha numa cópia: o frame publicado não muda
        desenhar_buffs(frame, ler_buffs(copia, ROIS, BIBLIOTECA_BUFFS), ROIS)
        alvo.desenhar_alvo(frame, alvo.ler_alvo(copia, ROIS, BIBLIOTECA_ALVO), ROIS)
        if DETECTOR is not None:
            DETECTOR.desenhar(frame)
    if escala != 1.0:
        frame = cv2.resize(frame, None, fx=escala, fy=escala, interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", np.ascontiguousarray(frame),
                           [cv2.IMWRITE_JPEG_QUALITY, qualidade])
    return buf.tobytes() if ok else None


@app.get("/preview")
async def preview(request: Request, fps: float = 10.0, qualidade: int = 70, escala: float = 1.0,
                  rois: bool = False):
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
                jpg = await asyncio.to_thread(codificar_jpeg, frame, qualidade, escala, rois)
                if jpg:
                    yield (b"--frame\r\nContent-Type: image/jpeg\r\n"
                           b"Content-Length: " + str(len(jpg)).encode() + b"\r\n\r\n" + jpg + b"\r\n")
            await asyncio.sleep(1.0 / fps)

    return StreamingResponse(gerar(), media_type="multipart/x-mixed-replace; boundary=frame",
                             headers={"Cache-Control": "no-cache"})


@app.post("/api/recarregar")
def recarregar():
    """Relê rois.json e os templates de dígitos sem reiniciar o painel."""
    global ROIS, TEMPLATES, TEMPLATES_XP, BIBLIOTECA_BUFFS, BIBLIOTECA_ALVO
    ROIS, TEMPLATES, TEMPLATES_XP = carregar_rois(), carregar_templates(), carregar_templates_xp()
    BIBLIOTECA_BUFFS = carregar_biblioteca()
    BIBLIOTECA_ALVO = alvo.carregar_biblioteca()
    faltando = [c for c in "0123456789/" if c not in TEMPLATES]
    faltando_xp = [c for c in "0123456789." if c not in TEMPLATES_XP]
    return {"ok": True, "templates": sum(len(v) for v in TEMPLATES.values()), "faltando": faltando,
            "templates_xp": sum(len(v) for v in TEMPLATES_XP.values()), "faltando_xp": faltando_xp,
            "buffs": len(BIBLIOTECA_BUFFS), "alvos": len(BIBLIOTECA_ALVO["nomes"])}


@app.post("/api/buffs/coletar")
async def coletar_buffs():
    """Salva em templates/buffs/_novos/ os ícones do frame atual que ainda não têm nome."""
    _, frame = estado.ultimo_frame()
    if frame is None:
        return JSONResponse({"ok": False, "erro": "nenhum frame capturado ainda"}, status_code=409)
    salvos = await asyncio.to_thread(coletar_novos, frame, ROIS, BIBLIOTECA_BUFFS)
    return {"ok": True, "novos": len(salvos), "pasta": str(salvos[0].parent) if salvos else None}


@app.post("/api/alvo/salvar")
async def salvar_alvo(request: Request):
    """Salva o nome do alvo selecionado agora (e a moldura, na 1ª vez). Corpo: {"nome": "..."}."""
    global BIBLIOTECA_ALVO
    _, frame = estado.ultimo_frame()
    if frame is None:
        return JSONResponse({"ok": False, "erro": "nenhum frame capturado ainda"}, status_code=409)
    nome = str((await request.json()).get("nome", ""))
    frame = np.ascontiguousarray(frame)
    try:
        if not BIBLIOTECA_ALVO["moldura"]:
            await asyncio.to_thread(alvo.salvar_moldura, frame, ROIS)
        elif alvo.ler_alvo(frame, ROIS, BIBLIOTECA_ALVO)["presente"] is False:
            return JSONResponse({"ok": False, "erro": "nenhum alvo selecionado"}, status_code=409)
        caminho = await asyncio.to_thread(alvo.salvar_nome, frame, nome, ROIS)
    except ValueError as erro:
        return JSONResponse({"ok": False, "erro": str(erro)}, status_code=400)
    BIBLIOTECA_ALVO = alvo.carregar_biblioteca()
    return {"ok": True, "arquivo": caminho.name, "nomes": len(BIBLIOTECA_ALVO["nomes"])}


@app.post("/api/alvo/zerar")
def zerar_kills():
    """Recomeça a contagem de kills."""
    global RASTREADOR_ALVO
    RASTREADOR_ALVO = alvo.RastreadorAlvo()
    return {"ok": True}


@app.post("/api/gravacao/alternar")
async def gravacao_alternar(request: Request):
    """Inicia (com {"fps_frames", "escala"}) ou para a gravação de gameplay."""
    corpo = await request.json() if await request.body() else {}
    acao = corpo.get("acao")
    if acao not in (None, "iniciar", "parar"):
        return JSONResponse({"ok": False, "erro": "acao deve ser iniciar ou parar"}, status_code=400)
    ok, info = await asyncio.to_thread(alternar_gravacao, corpo.get("fps_frames"), corpo.get("escala"), acao)
    if not ok:
        return JSONResponse({"ok": False, "erro": info}, status_code=409)
    return {"ok": True, "info": info, "status": GRAVADOR.status()}


@app.post("/api/yolo/recarregar")
async def recarregar_yolo():
    """Relê o modelo YOLO (ex.: depois de copiar um best.pt novo para poc/modelos/yolo_mob.pt)."""
    if DETECTOR is None:
        return JSONResponse({"ok": False, "info": "detector desligado (--sem-yolo)"}, status_code=409)
    ok, info = await asyncio.to_thread(DETECTOR.carregar)
    return {"ok": ok, "info": info}


@app.post("/api/sombra/zerar")
def zerar_sombra():
    """Recomeça a contagem de concordância do modo sombra."""
    SOMBRA.zerar()
    return {"ok": True}


@app.post("/api/sombra/recarregar")
async def recarregar_sombra():
    """Relê o modelo (depois de rodar python imitacao.py treinar de novo)."""
    ok, info = await asyncio.to_thread(SOMBRA.carregar)
    return {"ok": ok, "info": info}


@app.post("/api/xp/zerar")
def zerar_xp():
    """Recomeça a medição de XP/hora (ex.: ao trocar de mapa ou de estratégia)."""
    global RASTREADOR_XP
    RASTREADOR_XP = RastreadorXP(janela_s=900)
    return {"ok": True}


@app.post("/api/print")
async def salvar_print():
    _, frame = estado.ultimo_frame()
    if frame is None:
        return JSONResponse({"ok": False, "erro": "nenhum frame capturado ainda"}, status_code=409)
    caminho = await asyncio.to_thread(salvar_png, np.ascontiguousarray(frame), PASTA_PRINTS, "painel")
    return {"ok": True, "arquivo": str(caminho)}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--captura", choices=["janela", "tela"], default="janela",
                        help="janela = WGC (funciona coberta); tela = mss (precisa estar visível)")
    parser.add_argument("--fps", type=float, default=30.0, help="limite de FPS da captura (0 = sem limite)")
    parser.add_argument("--porta", type=int, default=8000)
    parser.add_argument("--gravacoes", default=str(gravador.PASTA_PADRAO),
                        help="pasta das gravações de gameplay (evite o OneDrive: são GB por hora)")
    parser.add_argument("--numeros", action="store_true",
                        help="grava também as teclas 1-0 (cuidado: aparecem em senha e chat)")
    parser.add_argument("--yolo", default=str(detector.MODELO_PADRAO), help="modelo YOLO (best.pt)")
    parser.add_argument("--yolo-hz", type=float, default=5.0, help="detecções por segundo")
    parser.add_argument("--yolo-conf", type=float, default=0.35, help="confiança mínima")
    parser.add_argument("--yolo-imgsz", type=int, default=1024)
    parser.add_argument("--sem-yolo", action="store_true", help="não carrega o detector")
    parser.add_argument("--modelo", default=str(sombra.MODELO_PADRAO),
                        help="modelo de imitação para o modo sombra (python imitacao.py treinar ...)")
    args = parser.parse_args()

    tornar_dpi_aware()  # antes de ler qualquer coordenada
    if Path(args.modelo).resolve() != SOMBRA.caminho.resolve():
        SOMBRA.carregar(args.modelo)
    print("modo sombra:", SOMBRA.erro or f"modelo {SOMBRA.caminho.name} carregado")
    estado.fps_alvo = args.fps
    estado.modo = args.captura
    if args.captura == "janela":
        try:
            import windows_capture  # noqa: F401  (falha cedo, com mensagem clara)
        except ImportError:
            raise SystemExit("Modo janela precisa do pacote: python -m pip install windows-capture\n"
                             "(ou rode com --captura tela)")
    loop = loop_captura_janela if args.captura == "janela" else loop_captura_tela
    threading.Thread(target=loop, args=(args.fps,), daemon=True, name="captura").start()
    threading.Thread(target=loop_leitura, daemon=True, name="leitura").start()
    global DETECTOR
    if not args.sem_yolo:
        DETECTOR = detector.Detector(args.yolo, imgsz=args.yolo_imgsz, conf=args.yolo_conf)
        print("detector:", DETECTOR.erro or f"{DETECTOR.caminho.name} em {DETECTOR.dispositivo}")
        threading.Thread(target=loop_deteccao, args=(args.yolo_hz,), daemon=True, name="deteccao").start()

    global ENTRADA
    GRAVADOR.pasta_base = Path(args.gravacoes)
    if args.numeros:
        TECLAS.update(gravador.TECLAS_NUMEROS)
    def ao_evento(t, tipo, tecla, mouse):
        GRAVADOR.evento(t, tipo, tecla, mouse)
        SOMBRA.evento(t, tipo, tecla, mouse)

    ENTRADA = gravador.MonitorEntrada(lambda: estado.hwnd, ao_evento,
                                      lambda: print("gravação:", alternar_gravacao()[1]), TECLAS)
    GRAVADOR.entrada = ENTRADA
    ENTRADA.start()

    print(f"Painel em http://127.0.0.1:{args.porta}  |  captura: {args.captura}  (Ctrl+C para sair)")
    try:
        uvicorn.run(app, host="127.0.0.1", port=args.porta, log_level="warning")
    finally:
        parar.set()
        if GRAVADOR.ativo:
            print("gravação encerrada:", GRAVADOR.parar())


if __name__ == "__main__":
    main()
