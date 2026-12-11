"""Leitura dos buffs ativos (grade de ícones à direita da janela de status).

A grade é fixa: 12 colunas x 4 linhas, 26 px entre ícones (rois.json["buffs"]).
    linhas 1-2: buffs (quebram para a linha 2) | linha 3: músicas/danças | linha 4: especiais
A ORDEM muda (um buff novo empurra os outros), então cada slot é identificado
comparando o ícone com uma biblioteca de ícones rotulados, nunca pela posição.

1. Slot ocupado, em ordem de confiança:
   a) o ícone bate com a biblioteca (dist <= dist_max) -> ícone conhecido;
   b) senão, ícone desconhecido só se a moldura for clara (V >= v_borda_min) E o interior
      tiver detalhe (|Laplaciano| médio >= detalhe_min). Ícones reais: >= ~48; céu
      liso ou com nuvem: ~1-3. Só a moldura clara não basta: céu claro passa nela.
   c) contiguidade: os buffs enchem a linha da esquerda para a direita. A leitura da
      linha para depois de 2 slots vazios seguidos (1 vazio é tolerado: ícone piscando),
      e a 2ª linha de buffs só é lida se a 1ª estiver cheia.
2. Identificação: diferença média de cor (22x22 px) contra cada ícone da biblioteca,
   ignorando o canto superior direito, onde aparece o contador (ex.: "4").
   Mesmo ícone: <= ~0,02; ícones diferentes: >= ~0,06. Limite: dist_max = 0,04.
3. Piscar: ícone acabando pisca, e em alguns frames some. O RastreadorBuffs só
   considera um buff ausente depois de `tolerancia_s` sem vê-lo.

Biblioteca: templates/buffs/<nome>.png (ex.: haste.png, might_00.png, might_01.png).
Coletar ícones novos de um print (vão para templates/buffs/_novos/ para você nomear):
    python buffs.py coletar prints/painel_x.png
Ler:
    python buffs.py ler prints/painel_x.png
"""

import argparse
import hashlib
import sys
from pathlib import Path

import cv2
import numpy as np

from barras import carregar_rois
from numeros import _gravar_png, _ler_imagem

PASTA_TEMPLATES = Path(__file__).resolve().parent / "templates" / "buffs"
PASTA_NOVOS = PASTA_TEMPLATES / "_novos"
TAM = 22  # interior do ícone usado na comparação (sem a moldura)
MARGEM = 2  # pixels pulados a partir do canto do slot (moldura)


def _mascara(cfg):
    m = np.ones((TAM, TAM), dtype=bool)
    k = cfg["canto_contador"]
    m[:k, TAM - k:] = False  # canto do contador de cargas/tempo
    return m


def carregar_biblioteca(pasta=PASTA_TEMPLATES):
    """[(nome, ícone float 22x22x3)] a partir de templates/buffs/*.png (sem subpastas)."""
    biblioteca = []
    for arq in sorted(Path(pasta).glob("*.png")):
        nome = arq.stem
        partes = nome.rsplit("_", 1)
        if len(partes) == 2 and partes[1].isdigit():  # might_00 -> might
            nome = partes[0]
        img = _ler_imagem(arq)
        if img.shape[:2] != (TAM, TAM):
            img = cv2.resize(img, (TAM, TAM), interpolation=cv2.INTER_AREA)
        biblioteca.append((nome, img.astype(np.float32) / 255.0))
    return biblioteca


def _parece_icone(hsv, cinza, x, y, cfg):
    """Moldura clara E interior com detalhe (critério para ícone ainda sem nome)."""
    p = cfg["passo"]
    borda = np.concatenate([hsv[y + 3:y + p - 3, x], hsv[y, x + 3:x + p - 3]])
    if np.median(borda[:, 2]) < cfg["v_borda_min"]:
        return False
    interior = cinza[y + MARGEM:y + MARGEM + TAM, x + MARGEM:x + MARGEM + TAM]
    detalhe = float(np.abs(cv2.Laplacian(interior, cv2.CV_32F)).mean())
    return detalhe >= cfg["detalhe_min"]


def slots_ocupados(img, cfg, banco, mascara):
    """[(linha, coluna, ícone uint8 22x22x3, nome|None, dist)] dos slots com ícone."""
    p = cfg["passo"]
    area = np.ascontiguousarray(img[:cfg["y0"] + cfg["linhas"] * p + 1,
                                    :cfg["x0"] + cfg["colunas"] * p + 1])
    hsv = cv2.cvtColor(area, cv2.COLOR_BGR2HSV)
    cinza = cv2.cvtColor(area, cv2.COLOR_BGR2GRAY).astype(np.float32)
    saida = []
    for lin in range(cfg["linhas"]):
        # 2ª linha de buffs só existe se a 1ª estiver cheia (o último slot ocupado)
        if cfg["tipos_linha"][lin] == "buff" and lin > 0 and \
                not any(s[0] == lin - 1 and s[1] == cfg["colunas"] - 1 for s in saida):
            continue
        vazios = 0
        for col in range(cfg["colunas"]):
            x, y = cfg["x0"] + col * p, cfg["y0"] + lin * p
            if y + p > area.shape[0] or x + p > area.shape[1]:
                break
            icone = np.ascontiguousarray(img[y + MARGEM:y + MARGEM + TAM, x + MARGEM:x + MARGEM + TAM])
            nome, d = identificar(icone, banco, mascara)
            if d <= cfg["dist_max"]:
                saida.append((lin, col, icone, nome, d))
                vazios = 0
            elif _parece_icone(hsv, cinza, x, y, cfg):
                saida.append((lin, col, icone, None, d))
                vazios = 0
            else:
                vazios += 1
                if vazios >= 2:  # fim da linha (1 vazio é tolerado: ícone piscando)
                    break
    return saida


def preparar(biblioteca, mascara):
    """Empilha a biblioteca uma vez: (nomes, array (N, pixels_da_máscara, 3))."""
    if not biblioteca:
        return [], None
    return [b[0] for b in biblioteca], np.stack([b[1][mascara] for b in biblioteca])


def identificar(icone, banco, mascara):
    """(nome, distância) do ícone mais parecido; (None, inf) com biblioteca vazia."""
    nomes, pilha = banco
    if pilha is None:
        return None, float("inf")
    alvo = icone.astype(np.float32)[mascara] / 255.0  # (pixels, 3)
    dists = np.abs(pilha - alvo[None]).mean(axis=(1, 2))
    i = int(dists.argmin())
    return nomes[i], float(dists[i])


def ler_buffs(img, rois=None, biblioteca=None):
    """{"icones": [{linha, coluna, tipo, nome, dist}], "ativos": [nomes], "desconhecidos": n}."""
    rois = rois or carregar_rois()
    cfg = rois["buffs"]
    biblioteca = biblioteca if biblioteca is not None else carregar_biblioteca()
    mascara = _mascara(cfg)
    banco = preparar(biblioteca, mascara)
    icones, ativos, desconhecidos = [], [], 0
    for lin, col, _icone, nome, d in slots_ocupados(img, cfg, banco, mascara):
        if nome is None:
            desconhecidos += 1
        else:
            ativos.append(nome)
        icones.append({"linha": lin, "coluna": col, "tipo": cfg["tipos_linha"][lin],
                       "nome": nome, "dist": round(d, 3) if np.isfinite(d) else None})
    return {"icones": icones, "ativos": sorted(set(ativos)), "desconhecidos": desconhecidos}


def coletar_novos(img, rois=None, biblioteca=None):
    """Salva em _novos/ os ícones que não estão na biblioteca. Devolve os caminhos."""
    rois = rois or carregar_rois()
    cfg = rois["buffs"]
    biblioteca = biblioteca if biblioteca is not None else carregar_biblioteca()
    mascara = _mascara(cfg)
    banco = preparar(biblioteca, mascara)
    ja_salvos = carregar_biblioteca(PASTA_NOVOS) if PASTA_NOVOS.exists() else []
    salvos = []
    for lin, col, icone, nome, _d in slots_ocupados(img, cfg, banco, mascara):
        if nome is not None:
            continue  # já está na biblioteca
        _, d_novo = identificar(icone, preparar(ja_salvos, mascara), mascara)
        if d_novo <= cfg["dist_max"]:
            continue  # já está em _novos/ esperando nome
        assinatura = hashlib.sha1(icone.tobytes()).hexdigest()[:8]
        caminho = PASTA_NOVOS / f"{cfg['tipos_linha'][lin]}_{assinatura}.png"
        _gravar_png(caminho, icone)
        ja_salvos.append((caminho.stem, icone.astype(np.float32) / 255.0))
        salvos.append(caminho)
    return salvos


def desenhar_buffs(img, leitura, rois=None):
    """Desenha os slots lidos: verde = identificado, vermelho = desconhecido (in-place)."""
    cfg = (rois or carregar_rois())["buffs"]
    p = cfg["passo"]
    for i in leitura["icones"]:
        x, y = cfg["x0"] + i["coluna"] * p, cfg["y0"] + i["linha"] * p
        cor = (0, 255, 0) if i["nome"] else (0, 0, 255)
        cv2.rectangle(img, (x, y), (x + p - 1, y + p - 1), cor, 1)
    return img


class RastreadorBuffs:
    """Presença estável: um buff só some depois de `tolerancia_s` sem ser visto (piscar)."""

    def __init__(self, tolerancia_s=2.0):
        self.tolerancia_s = tolerancia_s
        self.visto_em = {}  # nome -> último instante em que apareceu
        self.desde = {}  # nome -> instante em que começou a aparecer (sessão contínua)

    def atualizar(self, t, leitura):
        for nome in leitura["ativos"]:
            if nome not in self.desde or t - self.visto_em.get(nome, t) > self.tolerancia_s:
                self.desde[nome] = t
            self.visto_em[nome] = t

    def ativos(self, t):
        """{nome: {"ha_s": há quanto tempo está ativo, "visto_ha_s": última vez visto}}.

        visto_ha_s > 0 por mais de um ciclo = o ícone está sumindo/piscando (acabando).
        """
        saida = {}
        for nome, visto in self.visto_em.items():
            if t - visto <= self.tolerancia_s:
                saida[nome] = {"ha_s": round(t - self.desde[nome], 1),
                               "visto_ha_s": round(t - visto, 1)}
        return saida


# --- Linha de comando ------------------------------------------------------------
def cmd_coletar(args):
    rois = carregar_rois()
    biblioteca = carregar_biblioteca()
    total = 0
    for caminho in args.imagens:
        salvos = coletar_novos(_ler_imagem(caminho), rois, biblioteca)
        total += len(salvos)
        print(f"{caminho}: {len(salvos)} ícones novos")
    print(f"{total} ícones em {PASTA_NOVOS}")
    if total:
        print("Renomeie cada um com o nome do buff (ex.: haste.png; mais exemplos do mesmo "
              "buff: haste_01.png) e mova para", PASTA_TEMPLATES)


def cmd_ler(args):
    rois = carregar_rois()
    biblioteca = carregar_biblioteca()
    if not biblioteca:
        print("Biblioteca vazia: todos os ícones vão aparecer como '?'. "
              "Rode: python buffs.py coletar <print>")
    for caminho in args.imagens:
        r = ler_buffs(_ler_imagem(caminho), rois, biblioteca)
        print(f"{caminho}: {len(r['icones'])} ícones, {r['desconhecidos']} desconhecidos")
        for lin in range(rois["buffs"]["linhas"]):
            nomes = [i["nome"] or "?" for i in r["icones"] if i["linha"] == lin]
            if nomes:
                print(f"  linha {lin + 1} ({rois['buffs']['tipos_linha'][lin]}): {', '.join(nomes)}")


def main():
    parser = argparse.ArgumentParser(description="Leitura dos buffs ativos.")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("coletar", help="salva ícones ainda sem nome em templates/buffs/_novos/")
    p.add_argument("imagens", nargs="+")
    p.set_defaults(func=cmd_coletar)
    p = sub.add_parser("ler", help="lista os buffs de um ou mais prints")
    p.add_argument("imagens", nargs="+")
    p.set_defaults(func=cmd_ler)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
