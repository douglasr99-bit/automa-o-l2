"""Gravador de gameplay: print + estado lido da tela + teclas/cliques do JOGADOR HUMANO.

Serve para (1) o modelo de imitação (etapa 6: "neste estado, o humano apertou X") e
(2) as métricas do jogador humano (kills/h, XP/h) para comparar com o agente.
O gravador só LÊ: não envia nenhuma tecla ao jogo.

Sessão (uma pasta por gravação, em ~/L2Gravacoes/AAAAMMDD_HHMMSS/):
    sessao.json     metadados: início/fim, tamanho da janela, config, ROIs, contagens
    estado.jsonl    1 linha por leitura (10/s): t, frame salvo, foco, mouse, teclas
                    seguradas, CP/HP/MP, alvo, buffs, XP
    eventos.jsonl   1 linha por tecla/botão: t, "desce"/"sobe", tecla, mouse (x, y)
    frames/         PNG da área cliente (fps e escala configuráveis)
`t` é o mesmo relógio nos dois arquivos (segundos desde o início): para rotular, o
evento entre duas linhas de estado é a "ação" tomada naquele estado.

Entrada: GetAsyncKeyState lido ~125x/s (sem hook no sistema). Só grava:
    - com a janela do JOGO em primeiro plano (nada digitado em outro programa entra);
    - uma lista fechada de teclas: F1-F12, Esc, Shift/Ctrl/Alt e os botões do mouse.
      Letras nunca são gravadas (chat, senha). Números (barra 1-0) só com --numeros,
      porque também aparecem em senha/chat.
Atalho: a tecla Pause, com o jogo em foco, liga/desliga a gravação.

Inspecionar uma sessão:
    python gravador.py resumo C:/Users/voce/L2Gravacoes/20261211_153000
"""

import argparse
import collections
import ctypes
import datetime as dt
import json
import queue
import threading
import time
from pathlib import Path

import cv2
import numpy as np

PASTA_PADRAO = Path.home() / "L2Gravacoes"  # fora do OneDrive: são GB por hora
VK_PAUSE = 0x13
TECLAS_PADRAO = {
    **{f"F{i}": 0x6F + i for i in range(1, 13)},
    "Esc": 0x1B, "Shift": 0x10, "Ctrl": 0x11, "Alt": 0x12,
    "MouseEsq": 0x01, "MouseDir": 0x02, "MouseMeio": 0x04,
}
TECLAS_NUMEROS = {str(i): 0x30 + i for i in range(10)}


# --- Entrada (Windows) -------------------------------------------------------------
class EntradaWindows:
    """Leitura do teclado/mouse pela API do Windows (só leitura)."""

    def __init__(self):
        from ctypes import wintypes
        self.user32 = ctypes.windll.user32
        self.POINT = wintypes.POINT

    def em_foco(self, hwnd):
        return hwnd is not None and self.user32.GetForegroundWindow() == hwnd

    def pressionada(self, vk):
        return bool(self.user32.GetAsyncKeyState(vk) & 0x8000)

    def cursor_cliente(self, hwnd):
        p = self.POINT()
        if not self.user32.GetCursorPos(ctypes.byref(p)):
            return None
        self.user32.ScreenToClient(hwnd, ctypes.byref(p))
        return [p.x, p.y]


class MonitorEntrada(threading.Thread):
    """Thread que acompanha as teclas da lista e avisa as mudanças.

    ao_evento(t, tipo, tecla, mouse) é chamado em cada "desce"/"sobe";
    ao_atalho() quando a tecla Pause é apertada com o jogo em foco.
    """

    def __init__(self, obter_hwnd, ao_evento, ao_atalho, teclas, fonte=None, hz=125):
        super().__init__(daemon=True, name="entrada")
        self.obter_hwnd, self.ao_evento, self.ao_atalho = obter_hwnd, ao_evento, ao_atalho
        self.teclas = dict(teclas)
        self.fonte = fonte or EntradaWindows()
        self.periodo = 1.0 / hz
        self.parar = threading.Event()
        self.lock = threading.Lock()
        self.seguradas = set()
        self.foco = False
        self.mouse = None
        self._pause = False
        self._t_atalho = float("-inf")
        self.intervalo_atalho = 1.0  # s: Pause repetido mais rápido que isso é ignorado

    def snapshot(self):
        with self.lock:
            return self.foco, self.mouse, sorted(self.seguradas)

    def passo(self, t):
        """Uma leitura (separada do loop para poder ser testada)."""
        hwnd = self.obter_hwnd()
        foco = self.fonte.em_foco(hwnd)
        mouse = self.fonte.cursor_cliente(hwnd) if foco else None
        agora = {n for n, vk in self.teclas.items() if self.fonte.pressionada(vk)} if foco else set()
        pause = foco and self.fonte.pressionada(VK_PAUSE)
        with self.lock:
            antes = self.seguradas
            self.seguradas, self.foco, self.mouse = agora, foco, mouse
        for tecla in sorted(agora - antes):
            self.ao_evento(t, "desce", tecla, mouse)
        for tecla in sorted(antes - agora):  # inclui as soltas por perda de foco
            self.ao_evento(t, "sobe", tecla, mouse)
        if pause and not self._pause and t - self._t_atalho >= self.intervalo_atalho:
            self._t_atalho = t
            self.ao_atalho()
        self._pause = pause

    def run(self):
        proximo = time.perf_counter()
        while not self.parar.is_set():
            try:
                self.passo(time.perf_counter())
            except Exception as erro:  # janela fechada no meio da leitura etc.
                print("entrada:", erro)
            proximo += self.periodo
            espera = proximo - time.perf_counter()
            if espera > 0:
                time.sleep(espera)
            else:
                proximo = time.perf_counter()


# --- Estado compacto ---------------------------------------------------------------
def compactar(jogo):
    """Reduz as leituras do painel ao que interessa para treino (1 linha JSON pequena)."""
    saida = {}
    barras, numeros = jogo.get("barras") or {}, jogo.get("numeros") or {}
    for nome in ("cp", "hp", "mp"):
        b, n = barras.get(nome), numeros.get(nome)
        saida[nome] = b["pct"] if b and b.get("valida") else None
        saida[nome + "_num"] = [n["atual"], n["maximo"]] if n and n.get("valido") else None
    a = jogo.get("alvo")
    saida["alvo"] = ({"presente": a["presente"], "nome": a["nome"], "hp": a["hp"], "morto": a["morto"]}
                     if a else None)
    b = jogo.get("buffs")
    saida["buffs"] = sorted(b["ativos"]) if b else None
    x = jogo.get("xp")
    saida["xp"] = x["xp"] if x else None
    saida["kills"] = a["kills"] if a else None
    m = jogo.get("mundo")  # detector YOLO (None se desligado ou ainda sem detecção)
    saida["mundo"] = ({**{k: m[k] for k in CAMPOS_MUNDO},
                       "caixas": [[d["classe"], d["conf"], d["x0"], d["y0"], d["x1"], d["y1"]]
                                  for d in m["deteccoes"]]}
                      if m and m.get("pronto") else None)
    return saida


CAMPOS_MUNDO = ("mobs_vivos", "mobs_mortos", "mob_dist", "mobs_perto", "sem_mob_ha_s", "idade_ms")


# --- Gravador ----------------------------------------------------------------------
class Gravador:
    def __init__(self, pasta_base=PASTA_PADRAO):
        self.pasta_base = Path(pasta_base)
        self.lock = threading.Lock()
        self.ativo = False
        self.config = {"fps_frames": 2.0, "escala": 0.5}
        self.ultimo_resumo = None
        self.entrada = None  # MonitorEntrada (para o snapshot de teclas/mouse)

    # chamado pelo painel
    def iniciar(self, hwnd, tamanho, rois=None, fps_frames=None, escala=None, teclas=None):
        with self.lock:
            if self.ativo:
                return self.pasta
            if fps_frames is not None:
                self.config["fps_frames"] = float(fps_frames)
            if escala is not None:
                self.config["escala"] = float(escala)
            self.inicio = time.perf_counter()
            self.pasta = self.pasta_base / dt.datetime.now().strftime("%Y%m%d_%H%M%S")
            (self.pasta / "frames").mkdir(parents=True, exist_ok=True)
            self.meta = {"formato": 1, "inicio": dt.datetime.now().isoformat(timespec="seconds"),
                         "tamanho_cliente": tamanho, "hwnd": hwnd, **self.config,
                         "hz_estado": 10, "teclas": sorted(teclas or []), "rois": rois}
            self._gravar_meta()
            self.f_estado = open(self.pasta / "estado.jsonl", "w", encoding="utf-8")
            self.f_eventos = open(self.pasta / "eventos.jsonl", "w", encoding="utf-8")
            self.n_frames = self.n_descartados = self.n_linhas = self.n_eventos = 0
            self.bytes = 0
            self.por_tecla = collections.Counter()
            self.t_ultimo_frame = None
            self.fila = queue.Queue(maxsize=20)
            self.escritor = threading.Thread(target=self._escrever, args=(self.fila,),
                                             daemon=True, name="gravador-png")
            self.escritor.start()
            self.ativo = True
        if self.entrada:  # tecla já segurada no início: registra o "desce" para o par fechar
            _, mouse, seguradas = self.entrada.snapshot()
            for tecla in seguradas:
                self.evento(self.inicio, "desce", tecla, mouse)
        return self.pasta

    def parar(self):
        with self.lock:
            if not self.ativo:
                return self.ultimo_resumo
            self.ativo = False
        # fora do lock: com a fila cheia o put espera o escritor, que também usa o lock
        self.fila.put(None)  # fim: o escritor termina a fila e sai
        self.escritor.join(timeout=30)
        with self.lock:
            self.f_estado.close()
            self.f_eventos.close()
            duracao = time.perf_counter() - self.inicio
            self.meta.update(fim=dt.datetime.now().isoformat(timespec="seconds"),
                             duracao_s=round(duracao, 1), frames=self.n_frames,
                             frames_descartados=self.n_descartados, linhas_estado=self.n_linhas,
                             eventos=self.n_eventos, por_tecla=dict(self.por_tecla),
                             mb=round(self.bytes / 1e6, 1))
            self._gravar_meta()
            self.ultimo_resumo = {k: self.meta[k] for k in
                                  ("duracao_s", "frames", "frames_descartados", "eventos", "mb")}
            self.ultimo_resumo["pasta"] = str(self.pasta)
            return self.ultimo_resumo

    def alternar(self, **kwargs):
        return self.parar() if self.ativo else self.iniciar(**kwargs)

    def evento(self, t_perf, tipo, tecla, mouse):
        """Chamado pela thread de entrada."""
        with self.lock:
            if not self.ativo:
                return
            linha = {"t": round(t_perf - self.inicio, 3), "tipo": tipo, "tecla": tecla, "mouse": mouse}
            self.f_eventos.write(json.dumps(linha) + "\n")
            self.n_eventos += 1
            if tipo == "desce":
                self.por_tecla[tecla] += 1

    def registrar(self, t_perf, seq, frame, jogo):
        """Chamado pelo loop de leitura (10/s) com o frame e as leituras dele."""
        with self.lock:
            if not self.ativo:
                return
            t = t_perf - self.inicio
            arquivo = None
            fps = self.config["fps_frames"]
            if fps > 0 and (self.t_ultimo_frame is None or t - self.t_ultimo_frame >= 1.0 / fps - 0.02):
                arquivo = f"frames/{self.n_frames:06d}.png"
                try:
                    self.fila.put_nowait((self.pasta / arquivo, frame, self.config["escala"]))
                    self.n_frames += 1
                    self.t_ultimo_frame = t
                except queue.Full:  # disco lento: perde o frame, mas o estado continua
                    arquivo = None
                    self.n_descartados += 1
            foco, mouse, seguradas = self.entrada.snapshot() if self.entrada else (None, None, [])
            linha = {"t": round(t, 3), "seq": seq, "frame": arquivo, "foco": foco,
                     "mouse": mouse, "teclas": seguradas, **compactar(jogo)}
            self.f_estado.write(json.dumps(linha, ensure_ascii=False) + "\n")
            self.n_linhas += 1
            if self.n_linhas % 50 == 0:  # ~5 s: não perder muito se o PC desligar
                self.f_estado.flush()
                self.f_eventos.flush()

    def status(self):
        with self.lock:
            base = {"ativo": self.ativo, "config": dict(self.config), "pasta_base": str(self.pasta_base),
                    "aviso_onedrive": "onedrive" in str(self.pasta_base).lower(),
                    "ultimo": self.ultimo_resumo}
            if self.ativo:
                dur = time.perf_counter() - self.inicio
                base.update(pasta=str(self.pasta), duracao_s=round(dur, 1), frames=self.n_frames,
                            descartados=self.n_descartados, eventos=self.n_eventos,
                            mb=round(self.bytes / 1e6, 1), fila=self.fila.qsize(),
                            mb_por_min=round(self.bytes / 1e6 / dur * 60, 1) if dur > 5 else None)
            return base

    # interno
    def _gravar_meta(self):
        with open(self.pasta / "sessao.json", "w", encoding="utf-8") as f:
            json.dump(self.meta, f, ensure_ascii=False, indent=1)

    def _escrever(self, fila):
        while True:
            item = fila.get()
            if item is None:
                return
            caminho, frame, escala = item
            if escala != 1.0:
                frame = cv2.resize(frame, None, fx=escala, fy=escala, interpolation=cv2.INTER_AREA)
            ok, dados = cv2.imencode(".png", frame, [cv2.IMWRITE_PNG_COMPRESSION, 1])  # rápido
            if ok:
                dados.tofile(str(caminho))  # tofile: funciona com acento no caminho
                with self.lock:
                    self.bytes += dados.nbytes


# --- Linha de comando ----------------------------------------------------------------
def cmd_resumo(args):
    pasta = Path(args.pasta)
    meta = json.loads((pasta / "sessao.json").read_text(encoding="utf-8"))
    estados = [json.loads(l) for l in (pasta / "estado.jsonl").read_text(encoding="utf-8").splitlines() if l]
    eventos = [json.loads(l) for l in (pasta / "eventos.jsonl").read_text(encoding="utf-8").splitlines() if l]
    frames = [e["frame"] for e in estados if e["frame"]]
    faltando = [f for f in frames if not (pasta / f).exists()]
    dur = estados[-1]["t"] if estados else 0
    print(f"Sessão {pasta.name}: {meta['inicio']} -> {meta.get('fim', '(não finalizada)')}")
    tam, esperado = meta.get("tamanho_cliente"), (meta.get("rois") or {}).get("tamanho_cliente")
    print(f"  janela {tam[0]}x{tam[1]}" + ("" if not esperado or list(tam) == list(esperado) else
          f"  <-- ATENÇÃO: as ROIs são para {esperado[0]}x{esperado[1]}; XP e alvo ficam errados"))
    print(f"  duração {dur / 60:.1f} min · {len(estados)} linhas de estado "
          f"({len(estados) / dur if dur else 0:.1f}/s) · {len(frames)} frames "
          f"({len(faltando)} faltando) · {len(eventos)} eventos")
    cont = collections.Counter(e["tecla"] for e in eventos if e["tipo"] == "desce")
    print("  teclas:", ", ".join(f"{k}={v}" for k, v in cont.most_common()) or "nenhuma")
    if estados:
        foco = sum(1 for e in estados if e["foco"]) / len(estados)
        com_alvo = sum(1 for e in estados if e["alvo"] and e["alvo"]["presente"]) / len(estados)
        kills = [e["kills"] for e in estados if e["kills"] is not None]
        xp = [e["xp"] for e in estados if e["xp"] is not None]
        print(f"  jogo em foco {foco:.0%} do tempo · com alvo {com_alvo:.0%}")
        n = len(estados)
        lidos = {c: sum(1 for e in estados if e.get(c) is not None) / n for c in ("cp", "hp", "mp", "xp")}
        lidos["buffs"] = sum(1 for e in estados if e.get("buffs")) / n
        lidos["mundo (yolo)"] = sum(1 for e in estados if e.get("mundo")) / n
        lidos["alvo calibrado"] = sum(1 for e in estados if e["alvo"] and e["alvo"]["presente"] is not None) / n
        print("  leituras válidas:", " · ".join(f"{c} {v:.0%}" for c, v in lidos.items()))
        nomes = collections.Counter(e["alvo"]["nome"] or "?" for e in estados
                                    if e["alvo"] and e["alvo"]["presente"])
        if nomes:
            print("  alvos:", ", ".join(f"{k} {v / n:.0%}" for k, v in nomes.most_common()))
        mundo = [e["mundo"] for e in estados if e.get("mundo")]
        if mundo:
            vivos = np.array([m["mobs_vivos"] for m in mundo])
            print(f"  mobs vivos na tela: média {vivos.mean():.1f} · sem nenhum {np.mean(vivos == 0):.0%} do tempo")
        if kills:
            print(f"  kills na sessão: {kills[-1] - kills[0]}")
        if len(xp) > 1:
            print(f"  XP: {xp[0]:.4f} -> {xp[-1]:.4f} ({xp[-1] - xp[0]:+.4f} pontos de %)")


def main():
    parser = argparse.ArgumentParser(description="Gravações de gameplay.")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("resumo", help="resume uma sessão gravada")
    p.add_argument("pasta")
    p.set_defaults(func=cmd_resumo)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
