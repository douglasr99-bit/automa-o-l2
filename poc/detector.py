"""Percepção do mundo: detector YOLO (mob, mob_morto) sobre o frame do jogo, com a máscara da interface.

Roda numa thread própria do painel, no seu próprio ritmo (padrão 5/s): a GPU é dividida com o
jogo e a leitura das barras (10/s) não pode esperar pela rede neural. O painel usa sempre a
última detecção pronta, com a idade dela.

Features do mundo (as mesmas vão para a gravação e para a imitação):
  mobs_vivos, mobs_mortos        quantos há na tela
  mob_dist                       distância (px, na janela 1360x705) do personagem ao pé do mob vivo mais perto; -1 sem mob
  mobs_perto                     mobs vivos a menos de `raio_perto` px do personagem
  sem_mob_ha_s                   há quanto tempo nenhum mob vivo aparece (spot vazio)

Para usar: copie o best.pt do treino para poc/modelos/yolo_mob.pt (ou passe --yolo no painel).
"""
import collections
import json
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from frames_yolo import aplicar_mascara, carregar_mascaras

MODELO_PADRAO = Path(__file__).resolve().parent / "modelos" / "yolo_mob.pt"
PERSONAGEM_PADRAO = (690, 400)  # centro do personagem na janela 1360x705 (câmera atrás dele)
RAIO_PERTO = 200
CORES = {"mob": (60, 70, 230), "mob_morto": (150, 150, 150)}  # BGR


def caracteristicas(deteccoes, personagem=PERSONAGEM_PADRAO, raio=RAIO_PERTO):
    """Features do mundo a partir de uma lista de detecções."""
    vivos = [d for d in deteccoes if d["classe"] == "mob"]
    px, py = personagem
    dist = [float(np.hypot((d["x0"] + d["x1"]) / 2 - px, d["y1"] - py)) for d in vivos]  # pé do mob
    return {"mobs_vivos": len(vivos), "mobs_mortos": len(deteccoes) - len(vivos),
            "mob_dist": round(min(dist), 1) if dist else -1.0,
            "mobs_perto": sum(1 for v in dist if v <= raio)}


class Detector:
    def __init__(self, caminho=MODELO_PADRAO, imgsz=1024, conf=0.35, dispositivo=None, rois=None):
        self.lock = threading.Lock()
        self.caminho, self.imgsz, self.conf = Path(caminho), imgsz, conf
        self.dispositivo = dispositivo
        self.modelo, self.erro = None, None
        caminho_rois = Path(rois) if rois else Path(__file__).resolve().parent / "rois.json"
        self.mascaras, self.tamanho = carregar_mascaras(caminho_rois)
        cfg = json.loads(caminho_rois.read_text(encoding="utf-8")).get("yolo", {})
        self.personagem = tuple(cfg.get("personagem", PERSONAGEM_PADRAO))
        self.raio = cfg.get("raio_perto", RAIO_PERTO)
        self.ultimo = None          # {"t", "seq", "deteccoes", "ms"}
        self.tempos = collections.deque(maxlen=300)
        self.instantes = collections.deque(maxlen=50)
        self.t_ultimo_mob = None
        self.carregar()

    def carregar(self, caminho=None):
        if caminho:
            self.caminho = Path(caminho)
        modelo, erro = None, None
        if not self.caminho.exists():
            erro = f"modelo YOLO não encontrado: {self.caminho} (copie o best.pt para lá)"
        else:
            try:
                from ultralytics import YOLO
                if self.dispositivo is None:
                    try:
                        import torch
                        self.dispositivo = "0" if torch.cuda.is_available() else "cpu"
                    except ImportError:
                        self.dispositivo = "cpu"
                modelo = YOLO(str(self.caminho))
                modelo.predict(np.zeros((64, 64, 3), np.uint8), imgsz=64, device=self.dispositivo,
                               verbose=False)  # aquece (a 1ª chamada é lenta)
            except Exception as e:
                erro, modelo = f"falha ao carregar o YOLO: {e!r}", None
        with self.lock:
            self.modelo, self.erro, self.ultimo = modelo, erro, None
            self.tempos.clear()
        return erro is None, erro or f"YOLO {self.caminho.name} em {self.dispositivo}"

    @property
    def ativo(self):
        return self.modelo is not None

    def detectar(self, frame):
        """Lista de detecções no frame (coordenadas da janela). Usa a máscara da interface."""
        img = aplicar_mascara(frame, self.mascaras, frame.shape[1] / self.tamanho[0] if self.tamanho else 1.0)
        r = self.modelo.predict(img, imgsz=self.imgsz, conf=self.conf, device=self.dispositivo,
                                verbose=False)[0]
        nomes = r.names
        saida = []
        for (x0, y0, x1, y1), k, c in zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist(), r.boxes.conf.tolist()):
            saida.append({"classe": nomes[int(k)], "conf": round(float(c), 2),
                          "x0": int(x0), "y0": int(y0), "x1": int(x1), "y1": int(y1)})
        return saida

    def passo(self, seq, frame):
        """Uma detecção (thread do detector)."""
        if self.modelo is None:
            return
        t0 = time.perf_counter()
        deteccoes = self.detectar(frame)
        fim = time.perf_counter()
        with self.lock:
            self.ultimo = {"t": fim, "seq": seq, "deteccoes": deteccoes, "ms": (fim - t0) * 1000}
            self.tempos.append((fim - t0) * 1000)
            self.instantes.append(fim)
            if any(d["classe"] == "mob" for d in deteccoes):
                self.t_ultimo_mob = fim

    def resumo(self, agora):
        """Features + metadados para o painel e a gravação (thread de leitura)."""
        with self.lock:
            if self.modelo is None:
                return {"ativo": False, "erro": self.erro}
            u = self.ultimo
            if u is None:
                return {"ativo": True, "erro": None, "pronto": False}
            feats = caracteristicas(u["deteccoes"], self.personagem, self.raio)
            feats["sem_mob_ha_s"] = round(agora - self.t_ultimo_mob, 1) if self.t_ultimo_mob else None
            inst = list(self.instantes)
            t = np.fromiter(self.tempos, float)
            return {"ativo": True, "erro": None, "pronto": True, **feats,
                    "idade_ms": round((agora - u["t"]) * 1000), "deteccoes": u["deteccoes"],
                    "ms_p50": round(float(np.percentile(t, 50)), 1), "ms_p95": round(float(np.percentile(t, 95)), 1),
                    "hz": round((len(inst) - 1) / (inst[-1] - inst[0]), 1) if len(inst) > 1 and inst[-1] > inst[0] else None,
                    "dispositivo": self.dispositivo, "modelo": self.caminho.name}

    def desenhar(self, img):
        """Desenha (in-place) a última detecção e a posição do personagem."""
        with self.lock:
            u = self.ultimo
        px, py = self.personagem
        cv2.circle(img, (px, py), self.raio, (255, 200, 0), 1)
        cv2.drawMarker(img, (px, py), (255, 200, 0), cv2.MARKER_CROSS, 14, 2)
        if not u:
            return img
        for d in u["deteccoes"]:
            cor = CORES.get(d["classe"], (0, 255, 255))
            cv2.rectangle(img, (d["x0"], d["y0"]), (d["x1"], d["y1"]), cor, 2)
            cv2.putText(img, f"{d['classe']} {d['conf']:.2f}", (d["x0"], max(12, d["y0"] - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, cor, 1, cv2.LINE_AA)
        return img
