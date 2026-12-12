"""Leitura da janela do alvo (topo central): tem alvo?, nome e HP do alvo; contagem de kills.

Layout medido nos prints (área cliente 1356x695, rois.json["alvo"]):
    ┌─»──────── Lavasillisk ───────── X ─┐   y ≈ 8-20: nome (fonte proporcional) e botão X
    │  ████████████████████████████████  │   y 27-30: HP do alvo (vermelho, x 709-858, SEM números)
    └────────────────────────────────────┘   (jogador selecionado tem também MP, y 35-38)

1. Tem alvo?  O botão X da janela é fixo. Correlação com o template dele: com janela
   >= 0,99; sem janela (céu de lava, chão) <= 0,6. Limite: assinatura_min = 0,8.
   (O "»" à esquerda NÃO serve: é um botão que muda de estado, ^ ou v.)
   As partes usadas são as de rois.json["alvo"]["assinatura"]; templates extras são ignorados. Sem essa checagem o céu vermelho
   seria lido como "HP 100%".
   Os templates da moldura são salvos do 1º frame com alvo (botão do painel ou CLI).
2. HP: a mesma regra das barras do personagem (coluna cheia mais à direita).
   Mob morto continua selecionado com a barra vazia -> HP 0.
3. Nome: máscara dos pixels quase brancos, recortada no contorno do texto e comparada
   (1 - IoU) com nomes já salvos. Mesmo nome: <= 0,01; nomes diferentes: >= 0,76.
   Limite: dist_max = 0,3. Nome que não bate -> "desconhecido" (salve com o painel).

Biblioteca de nomes: templates/alvo/<Nome do mob>.png (máscara preto/branco). O nome do
arquivo é o nome exibido; variantes: "Magma Drake_01.png". Arquivos com "_" na frente
(_moldura_*.png) são da moldura.

Salvar o alvo atual de um print:
    python alvo.py salvar prints/painel_x.png "Magma Drake"
Ler:
    python alvo.py ler prints/painel_x.png ...
"""

import argparse
import re
from pathlib import Path

import cv2
import numpy as np

from barras import carregar_rois, ler_barra
from numeros import _gravar_png, _ler_imagem

PASTA_TEMPLATES = Path(__file__).resolve().parent / "templates" / "alvo"
NOME_VALIDO = re.compile(r"^[\w' .-]{1,40}$")  # letras (com acento), dígitos, espaço, ' . -


def _recorte(img, caixa):
    (x0, x1), (y0, y1) = caixa["x"], caixa["y"]
    return img[y0:y1, x0:x1]


def _cinza(img):
    return cv2.cvtColor(np.ascontiguousarray(img), cv2.COLOR_BGR2GRAY)


# --- Biblioteca ------------------------------------------------------------------
def carregar_biblioteca(pasta=PASTA_TEMPLATES):
    """{"moldura": {parte: template cinza} , "nomes": [(nome, máscara bool)]}."""
    pasta = Path(pasta)
    moldura, nomes = {}, []
    for arq in sorted(pasta.glob("*.png")):
        img = cv2.imdecode(np.fromfile(str(arq), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        if arq.stem.startswith("_moldura_"):
            moldura[arq.stem[len("_moldura_"):]] = img
            continue
        nome = arq.stem
        partes = nome.rsplit("_", 1)
        if len(partes) == 2 and partes[1].isdigit():  # "Magma Drake_01" -> "Magma Drake"
            nome = partes[0]
        nomes.append((nome, img > 127))
    return {"moldura": moldura, "nomes": nomes}


def salvar_moldura(img, rois=None, pasta=PASTA_TEMPLATES):
    """Grava os templates do "»" e do X a partir de um frame COM alvo selecionado."""
    cfg = (rois or carregar_rois())["alvo"]
    pasta = Path(pasta)
    for parte, caixa in cfg["assinatura"].items():
        _gravar_png(pasta / f"_moldura_{parte}.png", _cinza(_recorte(img, caixa)))


def salvar_nome(img, nome, rois=None, pasta=PASTA_TEMPLATES):
    """Grava a máscara do nome do alvo atual como <nome>.png (ou <nome>_NN.png)."""
    nome = nome.strip()
    if not NOME_VALIDO.match(nome) or nome.startswith("_"):
        raise ValueError("nome inválido: use letras, números, espaço, ' . -")
    cfg = (rois or carregar_rois())["alvo"]
    mascara = mascara_nome(img, cfg)
    if mascara is None:
        raise ValueError("não há nome de alvo legível neste frame")
    pasta = Path(pasta)
    caminho, n = pasta / f"{nome}.png", 1
    while caminho.exists():
        caminho, n = pasta / f"{nome}_{n:02d}.png", n + 1
    _gravar_png(caminho, mascara.astype(np.uint8) * 255)
    return caminho


# --- Leitura ---------------------------------------------------------------------
def assinatura(img, cfg, moldura):
    """Menor correlação entre as partes da moldura (1 = janela do alvo certamente aberta)."""
    if not moldura:
        return None
    folga = cfg["folga_busca"]
    partes = [p for p in cfg["assinatura"] if p in moldura]
    if not partes:
        return None
    menor = 1.0
    for parte in partes:
        tpl, caixa = moldura[parte], cfg["assinatura"][parte]
        (x0, x1), (y0, y1) = caixa["x"], caixa["y"]
        regiao = _cinza(img[max(y0 - folga, 0):y1 + folga, max(x0 - folga, 0):x1 + folga])
        if regiao.shape[0] < tpl.shape[0] or regiao.shape[1] < tpl.shape[1]:
            return 0.0
        r = cv2.matchTemplate(regiao, tpl, cv2.TM_CCOEFF_NORMED)
        menor = min(menor, float(np.nan_to_num(r).max()))  # região lisa dá NaN
    return menor


def mascara_nome(img, cfg):
    """Pixels quase brancos da faixa do nome, recortados no contorno do texto (ou None)."""
    faixa = _recorte(img, cfg["nome"])
    m = faixa.min(axis=2) > cfg["limiar_branco"]
    ys, xs = np.nonzero(m)
    if xs.size < cfg["pixels_min"]:
        return None
    return m[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


def distancia(a, b, folga=2):
    """1 - IoU entre duas máscaras, testando deslocamentos de até `folga` px."""
    if abs(a.shape[0] - b.shape[0]) > folga or abs(a.shape[1] - b.shape[1]) > folga:
        return 1.0  # tamanhos muito diferentes: nomes diferentes
    h, w = max(a.shape[0], b.shape[0]), max(a.shape[1], b.shape[1])
    B = np.zeros((h, w), bool)
    B[:b.shape[0], :b.shape[1]] = b
    melhor = 1.0
    for dy in range(h - a.shape[0] + 1):
        for dx in range(w - a.shape[1] + 1):
            A = np.zeros((h, w), bool)
            A[dy:dy + a.shape[0], dx:dx + a.shape[1]] = a
            uniao = (A | B).sum()
            melhor = min(melhor, 1.0 - (A & B).sum() / max(uniao, 1))
    return melhor


def identificar_nome(mascara, nomes):
    melhor, d_melhor = None, 1.0
    for nome, tpl in nomes:
        d = distancia(mascara, tpl)
        if d < d_melhor:
            melhor, d_melhor = nome, d
    return melhor, d_melhor


def ler_alvo(img, rois=None, biblioteca=None):
    """{"presente", "assinatura", "nome", "nome_dist", "hp", "hp_confianca", "x_fim", "calibrado"}.

    presente=None quando a moldura ainda não foi salva (sem calibração).
    """
    rois = rois or carregar_rois()
    cfg = rois["alvo"]
    biblioteca = biblioteca if biblioteca is not None else carregar_biblioteca()
    a = assinatura(img, cfg, biblioteca["moldura"])
    saida = {"presente": None if a is None else a >= cfg["assinatura_min"],
             "assinatura": None if a is None else round(a, 3), "calibrado": a is not None,
             "nome": None, "nome_dist": None, "hp": None, "hp_confianca": None, "x_fim": None}
    if saida["presente"] is False:
        return saida
    m = mascara_nome(img, cfg)
    if m is not None:
        nome, d = identificar_nome(m, biblioteca["nomes"])
        saida["nome_dist"] = round(d, 3)
        saida["nome"] = nome if d <= cfg["dist_max"] else None
        if saida["presente"] is None:
            saida["presente"] = True  # sem calibração: nome visível já indica janela aberta
    lim = rois["barras_limiares"]
    hp = ler_barra(img, cfg["hp"], lim["s_min"], lim["v_min"])
    saida.update(hp=hp["pct"], hp_confianca=hp["confianca"], x_fim=hp["x_fim"])
    return saida


def desenhar_alvo(img, leitura, rois=None):
    """Desenha (in-place) a faixa do nome, as partes da moldura e a barra de HP do alvo."""
    cfg = (rois or carregar_rois())["alvo"]
    cor = (0, 255, 0) if leitura["presente"] else (0, 0, 255)
    for caixa in [cfg["nome"], *cfg["assinatura"].values()]:
        (x0, x1), (y0, y1) = caixa["x"], caixa["y"]
        cv2.rectangle(img, (x0, y0), (x1 - 1, y1 - 1), cor, 1)
    hp = cfg["hp"]
    y0, y1 = hp["y_bar"]
    cv2.rectangle(img, (hp["x0"], y0), (hp["x1"], y1), cor, 1)
    if leitura.get("x_fim") is not None:
        cv2.line(img, (leitura["x_fim"], y0 - 2), (leitura["x_fim"], y1 + 2), (255, 0, 255), 2)
    return img


class RastreadorAlvo:
    """Estado estável do alvo e contagem de kills.

    Uma leitura só vira estado depois de repetir `confirmacoes` vezes (filtra frames ruins).
    Kill = o alvo estável passa de HP > 0 para HP 0 sem trocar de nome.
    """

    def __init__(self, confirmacoes=2, hp_morto=0.5):
        self.confirmacoes = confirmacoes
        self.hp_morto = hp_morto
        self.estado = None  # (presente, nome, morto)
        self.hp = None
        self._candidato, self._repeticoes = None, 0
        self.kills = []  # [(t, nome)]
        self.inicio = None

    def atualizar(self, t, leitura):
        if self.inicio is None:
            self.inicio = t
        if leitura["presente"] is None:
            return
        morto = leitura["presente"] and leitura["hp"] is not None and leitura["hp"] <= self.hp_morto
        chave = (leitura["presente"], leitura["nome"], morto)
        if chave == self._candidato:
            self._repeticoes += 1
        else:
            self._candidato, self._repeticoes = chave, 1
        if self._repeticoes < self.confirmacoes:
            return
        anterior = self.estado
        self.estado, self.hp = chave, leitura["hp"]
        if (morto and anterior is not None and anterior[0] and not anterior[2]
                and anterior[1] == chave[1]):
            self.kills.append((t, chave[1]))

    def resumo(self, t):
        horas = (t - self.inicio) / 3600 if self.inicio is not None else 0
        presente, nome, morto = self.estado or (None, None, None)
        return {"presente": presente, "nome": nome, "morto": morto, "hp": self.hp,
                "kills": len(self.kills),
                "kills_h": round(len(self.kills) / horas, 1) if horas >= 1 / 60 else None,
                "ultimo_kill_ha_s": round(t - self.kills[-1][0]) if self.kills else None}


# --- Linha de comando ------------------------------------------------------------
def cmd_salvar(args):
    rois = carregar_rois()
    img = _ler_imagem(args.imagem)
    if not carregar_biblioteca()["moldura"]:
        salvar_moldura(img, rois)
        print("moldura salva (este print precisa ter um alvo selecionado)")
    print("salvo:", salvar_nome(img, args.nome, rois))


def cmd_ler(args):
    rois = carregar_rois()
    biblioteca = carregar_biblioteca()
    if not biblioteca["moldura"]:
        print("Sem moldura salva: rode 'python alvo.py salvar <print com alvo> \"Nome\"'")
    for caminho in args.imagens:
        r = ler_alvo(_ler_imagem(caminho), rois, biblioteca)
        if r["presente"] is False:
            print(f"{caminho}: sem alvo (assinatura {r['assinatura']})")
            continue
        print(f"{caminho}: alvo={r['nome'] or '?'} (dist {r['nome_dist']}) HP {r['hp']}% "
              f"(confiança {r['hp_confianca']}) assinatura {r['assinatura']}")


def main():
    parser = argparse.ArgumentParser(description="Leitura da janela do alvo.")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("salvar", help="salva o nome do alvo do print (e a moldura, se faltar)")
    p.add_argument("imagem")
    p.add_argument("nome")
    p.set_defaults(func=cmd_salvar)
    p = sub.add_parser("ler", help="lê o alvo de um ou mais prints")
    p.add_argument("imagens", nargs="+")
    p.set_defaults(func=cmd_ler)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
