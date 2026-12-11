"""Etapa 3: ler os números "atual/máximo" escritos sobre as barras CP/HP/MP.

Método: template matching dos dígitos (a fonte do jogo é fixa e monoespaçada: 8 px por
caractere, 8 linhas de altura), em vez de OCR genérico.

1. Faixa do texto -> "brancura" = min(R, G, B) de cada pixel. Texto branco tem os três
   canais altos; amarelo, vermelho, azul e a parte vazia escura da barra têm pelo menos
   um canal baixo. Assim o fundo some igual em todas as barras.
2. Segmentação: colunas com brancura > limiar formam um caractere (há 3 px de espaço
   entre eles).
3. Cada caractere vira uma célula 8x7 centrada e é comparado com os templates
   (vizinho mais próximo, tolerando 1 px de deslocamento). Distância alta = "?".
4. Validação: formato N/N, atual <= máximo e coerência com a % lida na barra.

Templates: PNGs em templates/digitos/, coletados de prints com o texto conhecido:
    python numeros.py coletar prints/painel_x.png cp=1918/1918 hp=3279/6373 mp=4462/4462
Ler (e comparar com o gabarito):
    python numeros.py ler prints/painel_x.png
    python numeros.py ler prints/painel_x.png --esperado hp=3279/6373
"""

import argparse
import re
import sys
from pathlib import Path

import cv2
import numpy as np

from barras import carregar_rois, ler_barras

PASTA_TEMPLATES = Path(__file__).resolve().parent / "templates" / "digitos"
NOME_ARQUIVO = {"/": "barra"}  # "/" não pode ser nome de arquivo
CHAR_DO_NOME = {"barra": "/"}
TOLERANCIA_COERENCIA = 2.5  # pontos percentuais entre número e barra
DIST_DUPLICADO = 0.03  # na coleta: amostra quase igual a uma existente não é salva


# --- Imagem -> caracteres --------------------------------------------------------
def brancura(img, y0, y1):
    """min(B, G, R) da faixa de texto, em float 0..1."""
    return img[y0:y1 + 1].min(axis=2).astype(np.float32) / 255.0


def segmentar(faixa, x0, x1, limiar, largura_celula):
    """Devolve as colunas (xa, xb) de cada caractere dentro de [x0, x1]."""
    tem_texto = (faixa[:, x0:x1 + 1] > limiar / 255.0).any(axis=0)
    trechos, inicio = [], None
    for i, t in enumerate(tem_texto):
        if t and inicio is None:
            inicio = i
        elif not t and inicio is not None:
            trechos.append((x0 + inicio, x0 + i - 1))
            inicio = None
    if inicio is not None:
        trechos.append((x0 + inicio, x1))
    # Dois caracteres colados (raro): divide pelo passo da fonte (8 px).
    passo = largura_celula + 1
    saida = []
    for xa, xb in trechos:
        while xb - xa + 1 > passo + 1:
            saida.append((xa, xa + largura_celula - 2))
            xa += passo
        saida.append((xa, xb))
    return saida


def celula(faixa, xa, xb, largura, folga=1):
    """Célula (altura x largura+2*folga) centrada no caractere, com bordas em zero."""
    centro = (xa + xb) // 2
    meia = largura // 2 + folga
    lo, hi = centro - meia, centro + meia + 1
    saida = np.zeros((faixa.shape[0], hi - lo), dtype=np.float32)
    src_lo, src_hi = max(lo, 0), min(hi, faixa.shape[1])
    saida[:, src_lo - lo:src_hi - lo] = faixa[:, src_lo:src_hi]
    return saida


# --- Templates -------------------------------------------------------------------
def _ler_png(caminho, flags=cv2.IMREAD_GRAYSCALE):
    return cv2.imdecode(np.fromfile(str(caminho), dtype=np.uint8), flags)


def _gravar_png(caminho, img):
    caminho.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise RuntimeError(f"falha ao gravar {caminho}")
    buf.tofile(str(caminho))


def carregar_templates(pasta=PASTA_TEMPLATES):
    """{caractere: [array 8x7 float]}. Vários exemplos por caractere."""
    templates = {}
    for arq in sorted(Path(pasta).glob("*.png")):
        nome = arq.stem.rsplit("_", 1)[0]
        char = CHAR_DO_NOME.get(nome, nome)
        templates.setdefault(char, []).append(_ler_png(arq).astype(np.float32) / 255.0)
    return templates


def empilhar(templates):
    """Junta todos os templates num único array (N, 8, 7) para comparar de uma vez."""
    chars = [c for c, exemplos in templates.items() for _ in exemplos]
    pilha = np.stack([t for exemplos in templates.values() for t in exemplos])
    return chars, pilha


def classificar(cel, banco):
    """Vizinho mais próximo, vetorizado: todas as posições x todos os templates."""
    chars, pilha = banco
    w = pilha.shape[2]
    janelas = np.stack([cel[:, dx:dx + w] for dx in range(cel.shape[1] - w + 1)])  # (D,8,7)
    dists = np.abs(janelas[:, None] - pilha[None]).mean(axis=(2, 3))  # (D, N)
    i = int(dists.min(axis=0).argmin())
    return chars[i], float(dists[:, i].min())


# --- Leitura ---------------------------------------------------------------------
def _cfg_num(rois):
    return rois["numeros"]


def caracteres_da_barra(img, cfg_barra, cfg_num):
    """Lista de células (uma por caractere) do texto de uma barra."""
    y0, y1 = cfg_barra["y_texto"]
    faixa = brancura(img, y0, y1)
    trechos = segmentar(faixa, cfg_num["x0_texto"], cfg_barra["x1"],
                        cfg_num["limiar_branco"], cfg_num["largura_celula"])
    return [celula(faixa, xa, xb, cfg_num["largura_celula"]) for xa, xb in trechos]


def ler_texto_barra(img, cfg_barra, cfg_num, banco):
    texto, dists = "", []
    for cel in caracteres_da_barra(img, cfg_barra, cfg_num):
        char, d = classificar(cel, banco)
        if d > cfg_num["dist_max"]:
            char = "?"
        texto += char
        dists.append(round(d, 3))
    return texto, dists


def interpretar(texto):
    """'3279/6373' -> (3279, 6373, None) ou (None, None, motivo)."""
    m = re.fullmatch(r"(\d+)/(\d+)", texto)
    if not m:
        return None, None, "formato inválido" if "?" not in texto else "caractere desconhecido"
    atual, maximo = int(m.group(1)), int(m.group(2))
    if maximo == 0 or atual > maximo:
        return None, None, "atual > máximo"
    return atual, maximo, None


def ler_numeros(img, rois=None, templates=None, barras=None):
    """{nome: {texto, atual, maximo, pct, valido, motivo, coerente, dist_max}}."""
    rois = rois or carregar_rois()
    templates = templates if templates is not None else carregar_templates()
    cfg_num = _cfg_num(rois)
    if barras is None:
        barras = ler_barras(img, rois)
    banco = empilhar(templates) if templates else None
    resultado = {}
    for nome, cfg in rois["barras"].items():
        if banco is None:
            resultado[nome] = {"texto": "", "valido": False, "motivo": "sem templates"}
            continue
        texto, dists = ler_texto_barra(img, cfg, cfg_num, banco)
        atual, maximo, motivo = interpretar(texto)
        r = {"texto": texto, "atual": atual, "maximo": maximo, "valido": motivo is None,
             "motivo": motivo, "dist_max": max(dists) if dists else None}
        if r["valido"]:
            r["pct"] = round(100.0 * atual / maximo, 2)
            b = barras.get(nome)
            # Validação cruzada: o número tem de concordar com o tamanho da barra.
            r["coerente"] = bool(b and abs(r["pct"] - b["pct"]) <= TOLERANCIA_COERENCIA)
        resultado[nome] = r
    return resultado


# --- Linha de comando ------------------------------------------------------------
def _ler_imagem(caminho):
    img = _ler_png(caminho, cv2.IMREAD_COLOR)
    if img is None:
        sys.exit(f"Não consegui ler a imagem: {caminho}")
    return img


def _pares(itens):
    try:
        return dict(item.split("=", 1) for item in itens)
    except ValueError:
        sys.exit("Use o formato barra=atual/maximo, ex.: hp=3279/6373")


def cmd_coletar(args):
    rois = carregar_rois()
    cfg_num = _cfg_num(rois)
    textos = _pares(args.textos)
    templates = carregar_templates()
    img = _ler_imagem(args.imagem)
    novos = 0
    for nome, texto in textos.items():
        if nome not in rois["barras"]:
            sys.exit(f"Barra desconhecida: {nome}")
        celulas = caracteres_da_barra(img, rois["barras"][nome], cfg_num)
        if len(celulas) != len(texto):
            print(f"  {nome.upper()}: achei {len(celulas)} caracteres, mas o texto '{texto}' tem "
                  f"{len(texto)}. Pulei esta barra (texto errado ou ROI fora do lugar?).")
            continue
        for char, cel in zip(texto, celulas):
            tpl = cel[:, 1:-1]  # tira a folga: template = célula exata 8x7
            existentes = templates.get(char, [])
            if any(float(np.abs(tpl - e).mean()) < DIST_DUPLICADO for e in existentes):
                continue
            idx = len(existentes)
            nome_arq = NOME_ARQUIVO.get(char, char)
            _gravar_png(PASTA_TEMPLATES / f"{nome_arq}_{idx:02d}.png",
                        np.clip(tpl * 255, 0, 255).astype(np.uint8))
            templates.setdefault(char, []).append(tpl)
            novos += 1
        print(f"  {nome.upper()}: '{texto}' ok")
    faltando = [c for c in "0123456789/" if c not in templates]
    print(f"{novos} templates novos em {PASTA_TEMPLATES}")
    print("Faltam: " + (" ".join(faltando) if faltando else "nenhum (0-9 e / completos)"))


def cmd_ler(args):
    rois = carregar_rois()
    templates = carregar_templates()
    if not templates:
        sys.exit("Sem templates. Rode primeiro: python numeros.py coletar <print> cp=... hp=... mp=...")
    esperado = _pares(args.esperado)
    acertos = total = 0
    for caminho in args.imagens:
        img = _ler_imagem(caminho)
        print(caminho)
        for nome, r in ler_numeros(img, rois, templates).items():
            linha = f"  {nome.upper()}: {r['texto']:<12}"
            linha += (f" {r['pct']:6.2f}%  {'coerente com a barra' if r['coerente'] else 'INCOERENTE com a barra'}"
                      if r["valido"] else f" inválido ({r['motivo']})")
            linha += f"  dist máx {r['dist_max']}"
            if nome in esperado:
                total += 1
                ok = r["texto"] == esperado[nome]
                acertos += ok
                linha += "  ✓" if ok else f"  ✗ esperado {esperado[nome]}"
            print(linha)
    if total:
        print(f"Acertos: {acertos}/{total}")


def main():
    parser = argparse.ArgumentParser(description="Leitura dos números atual/máximo das barras.")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("coletar", help="extrai templates de um print com o texto conhecido")
    p.add_argument("imagem")
    p.add_argument("textos", nargs="+", help="ex.: cp=1918/1918 hp=3279/6373 mp=4462/4462")
    p.set_defaults(func=cmd_coletar)
    p = sub.add_parser("ler", help="lê os números de um ou mais prints")
    p.add_argument("imagens", nargs="+")
    p.add_argument("--esperado", nargs="*", default=[], help="ex.: hp=3279/6373")
    p.set_defaults(func=cmd_ler)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
