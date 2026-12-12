"""Leitura da XP% (texto "99.1185%" sobre a barra de XP, embaixo da tela).

Usa o mesmo motor de template matching do numeros.py, com outra fonte (menor: passo de
6 px, célula de 5 px) e templates próprios em templates/xp/.

O formato é sempre NN.NNNN% (4 casas decimais). Por isso o "%", que é largo e às vezes
se parte em dois pedaços, é simplesmente ignorado: o valor termina no 4º dígito depois
do ponto.

Coletar templates (o texto SEM o %):
    python xp.py coletar prints/painel_x.png 99.1185
Ler (e comparar com o gabarito):
    python xp.py ler prints/painel_x.png --esperado 99.1185
"""

import argparse
import re
import sys
from pathlib import Path

import numpy as np

from barras import carregar_rois
from numeros import (_gravar_png, _ler_imagem, brancura, carregar_templates, celula,
                     classificar, empilhar, segmentar)

PASTA_TEMPLATES = Path(__file__).resolve().parent / "templates" / "xp"
NOME_ARQUIVO = {".": "ponto"}
DIST_DUPLICADO = 0.03
FORMATO = re.compile(r"(\d{1,3})\.(\d{4})")


def carregar_templates_xp():
    templates = carregar_templates(PASTA_TEMPLATES)
    if "ponto" in templates:
        templates["."] = templates.pop("ponto")
    return templates


def celulas_xp(img, cfg):
    y0, y1 = cfg["y_texto"]
    faixa = brancura(img, y0, y1)
    trechos = segmentar(faixa, cfg["x0"], cfg["x1"], cfg["limiar_branco"], cfg["largura_celula"])
    return [celula(faixa, xa, xb, cfg["largura_celula"]) for xa, xb in trechos]


def ler_xp(img, rois=None, templates=None):
    """{"texto", "pct", "valido", "motivo", "dist_max"}."""
    rois = rois or carregar_rois()
    cfg = rois["xp"]
    templates = templates if templates is not None else carregar_templates_xp()
    if not templates:
        return {"texto": "", "pct": None, "valido": False, "motivo": "sem templates", "dist_max": None}
    banco = empilhar(templates)

    texto, dists = "", []
    for cel in celulas_xp(img, cfg):
        char, d = classificar(cel, banco)
        if d > cfg["dist_max"]:
            char = "?"
        texto += char
        dists.append(d)
        m = FORMATO.match(texto)
        if m:  # chegou ao 4º decimal: o resto é o "%"
            break

    m = FORMATO.fullmatch(texto)
    r = {"texto": texto, "pct": None, "valido": False, "motivo": None,
         "dist_max": round(max(dists), 3) if dists else None}
    if not m:
        r["motivo"] = "caractere desconhecido" if "?" in texto else "formato inválido"
    elif not 0.0 <= float(texto) <= 100.0:  # 100.0000% aparece no nível máximo
        r["motivo"] = "fora de 0–100%"
    else:
        r["pct"], r["valido"] = float(texto), True
    return r


# --- XP por hora -----------------------------------------------------------------
class RastreadorXP:
    """Transforma leituras de XP% ao longo do tempo em XP/hora (em % do nível por hora).

    - Filtro: um valor só é aceito depois de lido igual `confirmacoes` vezes seguidas
      (uma leitura isolada errada não entra na conta).
    - Subida de nível: se a XP cai mais de 50 pontos (ex.: 99.8 -> 0.3), conta +100.
      Quedas pequenas (penalidade de morte) entram como perda real.
    - Taxa: XP acumulada na janela (padrão 15 min) / tempo da janela. O tempo corre
      até "agora", então ficar parado faz a taxa cair, como deve.
    """

    def __init__(self, janela_s=900.0, confirmacoes=2):
        self.janela_s = janela_s
        self.confirmacoes = confirmacoes
        self.amostras = []  # [(t, xp_acumulada)], uma por mudança de valor aceita
        self.ultimo_pct = None
        self.acumulado = 0.0  # níveis * 100 + pct
        self.subidas = 0
        self._candidato, self._repeticoes = None, 0

    def atualizar(self, t, leitura):
        if not leitura or not leitura.get("valido"):
            self._candidato, self._repeticoes = None, 0
            return
        pct = leitura["pct"]
        if pct == self._candidato:
            self._repeticoes += 1
        else:
            self._candidato, self._repeticoes = pct, 1
        if self._repeticoes < self.confirmacoes or pct == self.ultimo_pct:
            return
        if self.ultimo_pct is None:
            self.acumulado = pct
        else:
            delta = pct - self.ultimo_pct
            if delta < -50:  # subiu de nível
                delta += 100.0
                self.subidas += 1
            self.acumulado += delta
        self.ultimo_pct = pct
        self.amostras.append((t, self.acumulado))
        # Guarda só o necessário: amostras dentro de 2 janelas (+1 de base).
        limite = t - 2 * self.janela_s
        while len(self.amostras) > 2 and self.amostras[1][0] < limite:
            self.amostras.pop(0)

    def _valor_em(self, t):
        """XP acumulada vigente no instante t (último valor aceito até t)."""
        valor = None
        for ti, vi in self.amostras:
            if ti > t:
                break
            valor = vi
        return valor

    def resumo(self, t):
        r = {"xp": self.ultimo_pct, "xp_h": None, "eta_h": None, "subidas": self.subidas,
             "mudancas": len(self.amostras), "janela_min": None}
        if len(self.amostras) < 2:
            return r
        t_base = max(self.amostras[0][0], t - self.janela_s)
        base = self._valor_em(t_base)
        duracao = t - t_base
        if base is None or duracao < 30:
            return r
        r["janela_min"] = round(duracao / 60, 1)
        r["xp_h"] = round((self.acumulado - base) / duracao * 3600, 4)
        if r["xp_h"] > 0:
            r["eta_h"] = round((100.0 - self.ultimo_pct) / r["xp_h"], 2)
        return r


# --- Linha de comando ------------------------------------------------------------
def cmd_coletar(args):
    if not FORMATO.fullmatch(args.texto):
        sys.exit("Informe o texto no formato NN.NNNN, sem o % (ex.: 99.1185)")
    cfg = carregar_rois()["xp"]
    img = _ler_imagem(args.imagem)
    celulas = celulas_xp(img, cfg)
    if len(celulas) < len(args.texto) + 1:
        sys.exit(f"Achei {len(celulas)} caracteres; esperava {len(args.texto)} + o %. "
                 "Texto errado ou ROI fora do lugar?")
    templates = carregar_templates_xp()
    novos = 0
    for char, cel in zip(args.texto, celulas):  # o que sobra depois é o %
        tpl = cel[:, 1:-1]
        existentes = templates.get(char, [])
        if any(float(np.abs(tpl - e).mean()) < DIST_DUPLICADO for e in existentes):
            continue
        nome = NOME_ARQUIVO.get(char, char)
        _gravar_png(PASTA_TEMPLATES / f"{nome}_{len(existentes):02d}.png",
                    np.clip(tpl * 255, 0, 255).astype(np.uint8))
        templates.setdefault(char, []).append(tpl)
        novos += 1
    faltando = [c for c in "0123456789." if c not in templates]
    print(f"'{args.texto}' ok: {novos} templates novos em {PASTA_TEMPLATES}")
    print("Faltam: " + (" ".join(faltando) if faltando else "nenhum (0-9 e . completos)"))


def cmd_ler(args):
    templates = carregar_templates_xp()
    if not templates:
        sys.exit("Sem templates. Rode primeiro: python xp.py coletar <print> 99.1185")
    rois = carregar_rois()
    for caminho in args.imagens:
        r = ler_xp(_ler_imagem(caminho), rois, templates)
        linha = f"{caminho}\n  XP: {r['texto']:<10}"
        linha += f" {r['pct']:.4f}%" if r["valido"] else f" inválido ({r['motivo']})"
        linha += f"  dist máx {r['dist_max']}"
        if args.esperado:
            linha += "  ✓" if r["texto"] == args.esperado else f"  ✗ esperado {args.esperado}"
        print(linha)


def main():
    parser = argparse.ArgumentParser(description="Leitura da XP% da barra inferior.")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("coletar", help="extrai templates de um print com a XP conhecida")
    p.add_argument("imagem")
    p.add_argument("texto", help="XP sem o %, ex.: 99.1185")
    p.set_defaults(func=cmd_coletar)
    p = sub.add_parser("ler", help="lê a XP% de um ou mais prints")
    p.add_argument("imagens", nargs="+")
    p.add_argument("--esperado", help="ex.: 99.1185")
    p.set_defaults(func=cmd_ler)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
