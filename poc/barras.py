"""Etapa 1C: ler a % de CP, HP e MP pelas barras da janela de status.

Regra: em uma linha da barra SEM o texto branco (as últimas 2 linhas), cada coluna é
"cheia" se o pixel tem a cor da barra (matiz certo, saturado e claro). A % é a posição da
coluna cheia MAIS À DIREITA. A sombra escura do texto "6373/6373" chega até essas linhas e
apaga alguns pixels cheios, mas nunca cria pixel cheio na parte vazia: por isso a borda
direita é robusta e a contagem de pixels não seria.

Resolução: 1 coluna = 1/153 ≈ 0,65%. Para o valor exato, use o OCR dos números (etapa 3).

Uso (valida um print salvo; com --esperado compara com o gabarito):
    python barras.py prints/painel_x.png
    python barras.py prints/painel_x.png --esperado cp=100 hp=51.45 mp=100
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

ARQ_ROIS = Path(__file__).resolve().parent / "rois.json"
CONFIANCA_MIN = 0.5  # fração mínima de colunas cheias até a borda para a leitura valer


def carregar_rois(caminho=ARQ_ROIS):
    with open(caminho, encoding="utf-8") as f:
        return json.load(f)


def _mascara_cheia(hsv, faixas_hue, s_min, v_min):
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    no_hue = np.zeros(h.shape, dtype=bool)
    for lo, hi in faixas_hue:
        no_hue |= (h >= lo) & (h <= hi)
    return no_hue & (s >= s_min) & (v >= v_min)


def ler_barra(img, cfg, s_min, v_min):
    """Devolve {"pct": float, "confianca": float, "x_fim": int|None} para uma barra."""
    x0, x1 = cfg["x0"], cfg["x1"]
    linhas = cfg["linhas_leitura"]
    faixa = img[linhas[0]:linhas[1] + 1, x0:x1 + 1]
    hsv = cv2.cvtColor(np.ascontiguousarray(faixa), cv2.COLOR_BGR2HSV)
    coluna_cheia = _mascara_cheia(hsv, cfg["hue"], s_min, v_min).any(axis=0)

    cheias = np.flatnonzero(coluna_cheia)
    largura = x1 - x0 + 1
    if cheias.size == 0:
        return {"pct": 0.0, "confianca": 1.0, "x_fim": None}
    fim = int(cheias[-1])
    pct = 100.0 * (fim + 1) / largura
    # Quanto do trecho [início, borda] está cheio: perto de 1 = leitura limpa; baixo =
    # a ROI provavelmente não está sobre a barra (janela coberta, interface mudou...).
    confianca = float(coluna_cheia[:fim + 1].mean())
    return {"pct": round(pct, 1), "confianca": round(confianca, 2), "x_fim": x0 + fim}


def ler_barras(img, rois=None):
    """Lê todas as barras de um frame BGR da área cliente. Devolve {nome: leitura}."""
    rois = rois or carregar_rois()
    lim = rois["barras_limiares"]
    leituras = {}
    for nome, cfg in rois["barras"].items():
        r = ler_barra(img, cfg, lim["s_min"], lim["v_min"])
        r["valida"] = r["confianca"] >= CONFIANCA_MIN
        leituras[nome] = r
    return leituras


def desenhar_rois(img, rois=None):
    """Cópia do frame com as ROIs das barras e a borda lida (para depurar no painel)."""
    rois = rois or carregar_rois()
    saida = img.copy()
    for nome, r in ler_barras(img, rois).items():
        cfg = rois["barras"][nome]
        y0, y1 = cfg["y_bar"]
        cv2.rectangle(saida, (cfg["x0"], y0), (cfg["x1"], y1), (0, 255, 0), 1)
        ly0, ly1 = cfg["linhas_leitura"]
        cv2.line(saida, (cfg["x0"], ly1 + 2), (cfg["x1"], ly1 + 2), (255, 255, 0), 1)
        if r["x_fim"] is not None:
            cv2.line(saida, (r["x_fim"], y0 - 2), (r["x_fim"], y1 + 2), (255, 0, 255), 2)
    return saida


def _ler_imagem(caminho):
    # imdecode + fromfile: funciona com acento no caminho (Windows)
    img = cv2.imdecode(np.fromfile(str(caminho), dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise SystemExit(f"Não consegui ler a imagem: {caminho}")
    return img


def main():
    parser = argparse.ArgumentParser(description="Lê as barras CP/HP/MP de um print da área cliente.")
    parser.add_argument("imagens", nargs="+")
    parser.add_argument("--esperado", nargs="*", default=[], help="ex.: cp=100 hp=51.45 mp=100")
    parser.add_argument("--debug", action="store_true", help="salva *_rois.png com as ROIs desenhadas")
    args = parser.parse_args()

    esperado = {k: float(v) for k, v in (item.split("=") for item in args.esperado)}
    rois = carregar_rois()
    for caminho in args.imagens:
        img = _ler_imagem(caminho)
        if tuple(img.shape[1::-1]) != tuple(rois["tamanho_cliente"]):
            print(f"Aviso: {caminho} tem {img.shape[1]}x{img.shape[0]}, esperado "
                  f"{rois['tamanho_cliente']}: as ROIs podem estar fora do lugar.")
        print(caminho)
        for nome, r in ler_barras(img, rois).items():
            linha = f"  {nome.upper()}: {r['pct']:5.1f}%  confiança {r['confianca']:.2f}"
            if not r["valida"]:
                linha += "  (SUSPEITA)"
            if nome in esperado:
                linha += f"  | esperado {esperado[nome]:.2f}%  erro {r['pct'] - esperado[nome]:+.2f}"
            print(linha)
        if args.debug:
            saida = Path(caminho).with_name(Path(caminho).stem + "_rois.png")
            ok, buf = cv2.imencode(".png", desenhar_rois(img, rois))
            buf.tofile(str(saida))
            print(f"  debug: {saida}")


if __name__ == "__main__":
    main()
