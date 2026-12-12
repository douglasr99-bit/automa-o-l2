"""Seleciona frames das gravações para anotar no Label Studio (dataset do YOLO).

Uso (na pasta poc):
  python frames_yolo.py selecionar <sessao> [<sessao> ...] --lote lote1 [--max 300]
  python frames_yolo.py mascara <imagem.png>      # confere os retângulos da máscara

O que o `selecionar` faz:
  1. pega só frames com o jogo em foco, com pelo menos --intervalo segundos entre eles;
  2. cobre a interface (rois.json -> yolo.mascaras) de cinza: a mesma máscara vai ser usada na
     detecção ao vivo, então o modelo nunca vê (nem aprende) a interface;
  3. descarta quase duplicados: frames cuja miniatura (64x36, já mascarada) difere menos que
     --dif (0–255) de algum frame já escolhido; parado no mesmo spot, a maioria cai aqui;
  4. se sobrar mais que --max, sorteia proporcionalmente por sessão (--semente fixa: repetível);
  5. grava em <saida>/<lote>/: images/*.png, manifesto.csv, label_config.xml e LEIA-ME.txt.

A saída padrão fica fora do OneDrive (são centenas de MB) em ~/L2Dataset.
"""
import argparse
import csv
import json
import random
from pathlib import Path

import cv2
import numpy as np

PASTA_SAIDA = Path.home() / "L2Dataset"
ROIS = Path(__file__).resolve().parent / "rois.json"
CINZA = 114  # mesmo cinza do "letterbox" do Ultralytics
CLASSES = [("mob", "#e5484d"), ("mob_morto", "#8b8d98")]

LABEL_CONFIG = """<View>
  <Image name="image" value="$image" zoom="true" zoomControl="true" rotateControl="false"/>
  <RectangleLabels name="label" toName="image">
{labels}
  </RectangleLabels>
</View>
"""

LEIA_ME = """Lote {lote}: {n} imagens ({largura}x{altura}, escala {escala} da janela {tam}).

COMO IMPORTAR NO LABEL STUDIO
  1. Create Project -> nome "{lote}".
  2. Labeling Setup -> Custom template -> cole o conteúdo de label_config.xml -> Save.
  3. Data Import -> arraste os PNGs da pasta images/ (em partes, se o navegador reclamar).
  4. Ao terminar: Export -> "YOLO" (gera images/ + labels/ + classes.txt).

REGRAS DE ANOTAÇÃO (siga sempre as mesmas: inconsistência derruba o mAP)
  - mob: todo monstro vivo com pelo menos ~{min_px} px de altura nesta imagem.
  - mob_morto: corpo caído no chão (depois da morte, antes de sumir).
  - Caixa justa ao CORPO: sem o nome, sem o nível, sem os círculos azuis/vermelhos do chão.
  - Mob cortado pela borda ou pela área cinza: anote a parte visível se ao menos metade aparece;
    menos que isso, não anote.
  - Mob coberto por efeito de magia: anote se você consegue dizer onde está o corpo.
  - NÃO anote: o seu personagem, outros jogadores, pets/summons, NPCs, nada dentro da área cinza.
  - Imagem sem nenhum mob: deixe sem caixa e marque como concluída (é exemplo negativo, ajuda).
  - Na dúvida, anote como acha certo e escreva o caso aqui embaixo, para decidir igual nas próximas.

CASOS DECIDIDOS
  -
"""


# --- Imagens (caminhos com acento no Windows: cv2.imread/imwrite falham) --------------
def ler_png(caminho):
    dados = np.fromfile(str(caminho), dtype=np.uint8)
    return cv2.imdecode(dados, cv2.IMREAD_COLOR) if dados.size else None


def gravar_png(caminho, img):
    ok, buf = cv2.imencode(".png", img, [cv2.IMWRITE_PNG_COMPRESSION, 3])
    if not ok:
        raise IOError(f"falha ao codificar {caminho}")
    buf.tofile(str(caminho))


# --- Máscara ---------------------------------------------------------------------------
def carregar_mascaras(caminho=ROIS):
    cfg = json.loads(Path(caminho).read_text(encoding="utf-8"))
    return cfg.get("yolo", {}).get("mascaras", {}), cfg.get("tamanho_cliente")


def aplicar_mascara(img, mascaras, escala=1.0):
    """Cobre de cinza os retângulos da interface (coordenadas da janela inteira * escala)."""
    saida = img.copy()
    h, w = saida.shape[:2]
    for x0, y0, x1, y1 in mascaras.values():
        x0, x1 = (max(0, min(w, round(v * escala))) for v in (x0, x1))
        y0, y1 = (max(0, min(h, round(v * escala))) for v in (y0, y1))
        saida[y0:y1, x0:x1] = CINZA
    return saida


def miniatura(img):
    cinza = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return cv2.resize(cinza, (64, 36), interpolation=cv2.INTER_AREA).astype(np.float32)


# --- Seleção ---------------------------------------------------------------------------
def _ler_jsonl(caminho):
    linhas = []
    with open(caminho, encoding="utf-8") as f:
        for linha in f:
            try:
                linhas.append(json.loads(linha))
            except json.JSONDecodeError:
                pass
    return linhas


def candidatos(pasta, intervalo):
    """Linhas de estado com frame, em foco, espaçadas por `intervalo` segundos."""
    escolhidos, t_ultimo = [], None
    for est in _ler_jsonl(Path(pasta) / "estado.jsonl"):
        if not est.get("frame") or est.get("foco") is False:
            continue
        if t_ultimo is not None and est["t"] - t_ultimo < intervalo:
            continue
        escolhidos.append(est)
        t_ultimo = est["t"]
    return escolhidos


def selecionar(pastas, intervalo=2.0, dif=3.0, maximo=300, semente=0, mascaras=None):
    """Devolve ([(pasta, est, escala)], relatório por sessão)."""
    if mascaras is None:
        mascaras, _ = carregar_mascaras()
    mantidos, assinaturas, relatorio = [], [], {}
    for pasta in pastas:
        pasta = Path(pasta)
        meta = json.loads((pasta / "sessao.json").read_text(encoding="utf-8"))
        escala = float(meta.get("escala", 1.0))
        cands = candidatos(pasta, intervalo)
        rel = relatorio[pasta.name] = {"escala": escala, "candidatos": len(cands), "duplicados": 0,
                                       "ilegiveis": 0, "mantidos": 0}
        for est in cands:
            img = ler_png(pasta / est["frame"])
            if img is None:
                rel["ilegiveis"] += 1
                continue
            m = miniatura(aplicar_mascara(img, mascaras, escala))
            if assinaturas:
                dist = np.abs(np.stack(assinaturas) - m).mean(axis=(1, 2))
                if dist.min() < dif:
                    rel["duplicados"] += 1
                    continue
            assinaturas.append(m)
            mantidos.append((pasta, est, escala))
            rel["mantidos"] += 1

    if len(mantidos) > maximo:  # sorteio proporcional por sessão
        rng = random.Random(semente)
        por_sessao = {}
        for item in mantidos:
            por_sessao.setdefault(item[0].name, []).append(item)
        escolha = []
        for nome, itens in por_sessao.items():
            k = max(1, round(maximo * len(itens) / len(mantidos)))
            escolha += rng.sample(itens, min(k, len(itens)))
        mantidos = sorted(escolha[:maximo], key=lambda i: (i[0].name, i[1]["t"]))
    for rel in relatorio.values():
        rel["selecionados"] = 0
    for pasta, _, _ in mantidos:
        relatorio[pasta.name]["selecionados"] += 1
    return mantidos, relatorio


def exportar(selecionados, destino, lote, mascarar=True, mascaras=None, tamanho=None):
    if mascaras is None:
        mascaras, tamanho = carregar_mascaras()
    destino = Path(destino) / lote
    pasta_img = destino / "images"
    pasta_img.mkdir(parents=True, exist_ok=True)
    forma, escalas = None, set()
    with open(destino / "manifesto.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["arquivo", "sessao", "frame", "t", "escala", "alvo_presente", "alvo_nome", "alvo_hp"])
        for pasta, est, escala in selecionados:
            img = ler_png(pasta / est["frame"])
            if mascarar:
                img = aplicar_mascara(img, mascaras, escala)
            nome = f"{pasta.name}_{Path(est['frame']).stem}.png"
            gravar_png(pasta_img / nome, img)
            forma, _ = img.shape[:2], escalas.add(escala)
            a = est.get("alvo") or {}
            w.writerow([nome, pasta.name, est["frame"], est["t"], escala,
                        a.get("presente"), a.get("nome"), a.get("hp")])
    labels = "\n".join(f'    <Label value="{n}" background="{c}"/>' for n, c in CLASSES)
    (destino / "label_config.xml").write_text(LABEL_CONFIG.format(labels=labels), encoding="utf-8")
    escala = min(escalas) if escalas else 1.0
    (destino / "LEIA-ME.txt").write_text(LEIA_ME.format(
        lote=lote, n=len(selecionados), largura=forma[1] if forma else "?", altura=forma[0] if forma else "?",
        escala=escala, tam="x".join(map(str, tamanho or ["?"])), min_px=max(8, round(15 * escala))),
        encoding="utf-8")
    return destino


# --- CLI -------------------------------------------------------------------------------
def cmd_selecionar(args):
    mascaras, tamanho = carregar_mascaras()
    sel, rel = selecionar(args.sessoes, args.intervalo, args.dif, args.max, args.semente, mascaras)
    print(f"{'sessão':<18}{'escala':>7}{'candidatos':>12}{'duplicados':>12}{'mantidos':>10}{'selecionados':>14}")
    for nome, r in rel.items():
        print(f"{nome:<18}{r['escala']:>7}{r['candidatos']:>12}{r['duplicados']:>12}{r['mantidos']:>10}"
              f"{r['selecionados']:>14}" + (f"   ({r['ilegiveis']} ilegíveis)" if r["ilegiveis"] else ""))
    if not sel:
        raise SystemExit("nenhum frame selecionado (confira as pastas e o --dif)")
    destino = exportar(sel, args.saida, args.lote, not args.sem_mascara, mascaras, tamanho)
    print(f"\n{len(sel)} imagens em {destino}")
    if any(r["escala"] < 1.0 for r in rel.values()):
        print("ATENÇÃO: há sessões gravadas com escala < 1.0. Mobs distantes ficam com poucos pixels;\n"
              "  para o dataset, grave com Escala 1.0 no painel. Estas servem para um primeiro lote.")
    print("Próximo: leia o LEIA-ME.txt dessa pasta (importação e regras de anotação).")


def cmd_mascara(args):
    mascaras, tamanho = carregar_mascaras()
    img = ler_png(args.imagem)
    if img is None:
        raise SystemExit(f"não consegui ler {args.imagem}")
    escala = img.shape[1] / tamanho[0] if tamanho else 1.0
    saida = img.copy()
    for nome, (x0, y0, x1, y1) in mascaras.items():
        p0, p1 = (round(x0 * escala), round(y0 * escala)), (round(x1 * escala), round(y1 * escala))
        cv2.rectangle(saida, p0, p1, (0, 255, 255), 2)
        cv2.putText(saida, nome, (p0[0] + 4, p0[1] + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
    saida = cv2.addWeighted(saida, 0.6, aplicar_mascara(img, mascaras, escala), 0.4, 0)
    caminho = Path(args.imagem).with_name(Path(args.imagem).stem + "_mascara.png")
    gravar_png(caminho, saida)
    print(f"salvo: {caminho} (escala {escala:.2f})")


def main():
    parser = argparse.ArgumentParser(description="Frames das gravações -> dataset para o YOLO.")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("selecionar", help="escolhe frames variados e exporta para o Label Studio")
    p.add_argument("sessoes", nargs="+")
    p.add_argument("--lote", default="lote1")
    p.add_argument("--saida", default=str(PASTA_SAIDA))
    p.add_argument("--intervalo", type=float, default=2.0, help="s mínimos entre frames da mesma sessão")
    p.add_argument("--dif", type=float, default=3.0,
                   help="diferença mínima (0–255) entre miniaturas; ~1 = mesma cena, ~3 = luta em outro momento")
    p.add_argument("--max", type=int, default=300)
    p.add_argument("--semente", type=int, default=0)
    p.add_argument("--sem-mascara", action="store_true", help="exporta sem cobrir a interface")
    p.set_defaults(func=cmd_selecionar)
    p = sub.add_parser("mascara", help="desenha os retângulos da máscara sobre um print")
    p.add_argument("imagem")
    p.set_defaults(func=cmd_mascara)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
