"""Dataset do Label Studio -> treino do YOLO (Ultralytics).

Uso (na pasta poc, com o .venv do projeto; pip install ultralytics):
  python yolo_treino.py preparar <export.json> --lote C:\\Users\\voce\\L2Dataset\\lote1
  python yolo_treino.py treinar  C:\\Users\\voce\\L2Dataset\\lote1\\yolo\\data.yaml
  python yolo_treino.py velocidade <best.pt> C:\\Users\\voce\\L2Dataset\\lote1\\images
  python yolo_treino.py preanotar <best.pt> --lote ...\\lote1 --exports ...\\lote1\\export.json
  python yolo_treino.py preparar <export1.json> <export2.json> --lote ...   # junta os dois projetos

preparar:
  - lê o export JSON do Label Studio (Export -> JSON). Usa só as tarefas ENVIADAS (Submit):
    tarefa sem anotação fica de fora; Submit sem caixa = imagem negativa (sem mob), que ajuda;
    tarefa pulada (Skip) fica de fora;
  - pega a imagem ORIGINAL do lote (pelo nome) e aplica a máscara ATUAL do rois.json: se a
    máscara ganhou um retângulo depois da anotação, ele também vale no treino;
  - caixa cuja maior parte ficou dentro da máscara é descartada (o modelo não vê aquilo);
  - validação = últimos 20% (no tempo) de cada sessão: frames vizinhos não vazam do treino;
  - grava <lote>/yolo/{images,labels}/{train,val} e data.yaml, e mostra o tamanho das caixas
    (para escolher o imgsz).
"""
import argparse
from urllib.parse import quote, unquote
import csv
import json
import re
import shutil
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from frames_yolo import aplicar_mascara, carregar_mascaras, gravar_png, ler_png

CLASSES = ["mob", "mob_morto"]
FRAC_VAL = 0.2
MAX_DENTRO_MASCARA = 0.5  # caixa com mais que isso dentro da máscara é descartada


# --- Label Studio ----------------------------------------------------------------------
def nome_original(caminho_ls):
    """/data/upload/3/1a2b3c4d-20261213_090019_000123.png -> 20261213_090019_000123.png
    /data/local-files/?d=L2Dataset/lote1/images/20261213_090019_000123.png -> idem"""
    texto = str(caminho_ls)
    if "?d=" in texto:
        return Path(unquote(texto.split("?d=", 1)[1]).replace("\\", "/")).name
    return re.sub(r"^[0-9a-f]{8}-", "", Path(texto.split("?")[0]).name)


def ler_export(caminho):
    """[(nome_original, [(classe, x, y, w, h) em fração 0–1, centro])] das tarefas enviadas,
    contagem do que foi ignorado e [(segundos na imagem, veio de pré-anotação?)]."""
    tarefas = json.loads(Path(caminho).read_text(encoding="utf-8"))
    saida, ignoradas, tempos = [], Counter(), []
    for t in tarefas:
        anots = [a for a in t.get("annotations", []) if not a.get("was_cancelled")]
        if not anots:
            ignoradas["sem anotação ou pulada"] += 1
            continue
        a = max(anots, key=lambda a: a.get("updated_at") or a.get("created_at") or "")  # a mais recente
        if a.get("lead_time"):
            tempos.append((float(a["lead_time"]), bool(t.get("predictions") or a.get("parent_prediction"))))
        caixas = []
        for r in a.get("result", []):
            if r.get("type") != "rectanglelabels":
                continue
            v = r["value"]
            rotulo = (v.get("rectanglelabels") or [None])[0]
            if rotulo not in CLASSES or abs(v.get("rotation", 0)) > 1:
                ignoradas[f"caixa com rótulo {rotulo!r} ou girada"] += 1
                continue
            x, y, w, h = (v[k] / 100.0 for k in ("x", "y", "width", "height"))
            x0, y0 = max(0.0, x), max(0.0, y)
            x1, y1 = min(1.0, x + w), min(1.0, y + h)
            if x1 - x0 <= 0 or y1 - y0 <= 0:
                continue
            caixas.append((CLASSES.index(rotulo), (x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0))
        imagem = (t.get("data") or {}).get("image")
        if not imagem:
            ignoradas["tarefa sem imagem"] += 1
            continue
        saida.append((nome_original(imagem), caixas))
    return saida, ignoradas, tempos


# --- Máscara ---------------------------------------------------------------------------
def fracao_mascarada(caixa, mascaras, escala, largura, altura):
    """Quanto da caixa (fração 0–1) fica dentro dos retângulos da máscara."""
    _, cx, cy, w, h = caixa
    bx0, by0, bx1, by1 = (cx - w / 2) * largura, (cy - h / 2) * altura, (cx + w / 2) * largura, (cy + h / 2) * altura
    area = max(1e-6, (bx1 - bx0) * (by1 - by0))
    grade = np.zeros((max(1, round(by1) - int(by0)), max(1, round(bx1) - int(bx0))), dtype=bool)
    for mx0, my0, mx1, my1 in mascaras.values():
        ix0, iy0 = max(bx0, mx0 * escala), max(by0, my0 * escala)
        ix1, iy1 = min(bx1, mx1 * escala), min(by1, my1 * escala)
        if ix1 > ix0 and iy1 > iy0:  # retângulos podem se sobrepor: marca numa grade
            grade[int(iy0 - int(by0)):round(iy1 - int(by0)), int(ix0 - int(bx0)):round(ix1 - int(bx0))] = True
    return min(1.0, grade.sum() / area)


# --- preparar --------------------------------------------------------------------------
def _manifesto(lote):
    caminho = Path(lote) / "manifesto.csv"
    if not caminho.exists():
        return {}
    with open(caminho, encoding="utf-8") as f:
        return {l["arquivo"]: l for l in csv.DictReader(f)}


def preparar(exports, lote, frac_val=FRAC_VAL):
    lote = Path(lote)
    mascaras, _ = carregar_mascaras()
    manifesto = _manifesto(lote)
    por_nome, ignoradas, tempos = {}, Counter(), []
    for export in exports:  # vários projetos (manual + correção): o último export vence
        t, ig, tp = ler_export(export)
        por_nome.update(dict(t))
        ignoradas.update(ig)
        tempos += tp
    tarefas = sorted(por_nome.items())
    saida = lote / "yolo"
    if saida.exists():
        shutil.rmtree(saida)

    # validação = últimos 20% de cada sessão (pelo número do frame)
    por_sessao = defaultdict(list)
    for nome, caixas in tarefas:
        sessao = manifesto.get(nome, {}).get("sessao") or nome.rsplit("_", 1)[0]
        por_sessao[sessao].append((nome, caixas))
    divisao = {}
    for sessao, itens in por_sessao.items():
        itens.sort(key=lambda i: i[0])
        n_val = max(1, round(len(itens) * frac_val)) if len(itens) >= 3 else 0
        for i, (nome, _) in enumerate(itens):
            divisao[nome] = "val" if i >= len(itens) - n_val else "train"

    cont = {"train": Counter(), "val": Counter()}
    alturas, faltando = [], []
    for nome, caixas in tarefas:
        img = ler_png(lote / "images" / nome)
        if img is None:
            faltando.append(nome)
            continue
        escala = float(manifesto.get(nome, {}).get("escala") or 1.0)
        altura, largura = img.shape[:2]
        img = aplicar_mascara(img, mascaras, escala)
        mantidas = []
        for c in caixas:
            if fracao_mascarada(c, mascaras, escala, largura, altura) > MAX_DENTRO_MASCARA:
                ignoradas["caixa dentro da máscara"] += 1
                continue
            mantidas.append(c)
            alturas.append(c[4] * altura)
        parte = divisao[nome]
        (saida / "images" / parte).mkdir(parents=True, exist_ok=True)
        (saida / "labels" / parte).mkdir(parents=True, exist_ok=True)
        gravar_png(saida / "images" / parte / nome, img)
        linhas = [f"{k} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}" for k, cx, cy, w, h in mantidas]
        (saida / "labels" / parte / (Path(nome).stem + ".txt")).write_text("\n".join(linhas), encoding="utf-8")
        cont[parte]["imagens"] += 1
        cont[parte]["negativas"] += not mantidas
        for k, *_ in mantidas:
            cont[parte][CLASSES[k]] += 1

    yaml = saida / "data.yaml"
    yaml.write_text(f"path: {saida.as_posix()}\ntrain: images/train\nval: images/val\n"
                    f"names:\n" + "".join(f"  {i}: {n}\n" for i, n in enumerate(CLASSES)), encoding="utf-8")
    return yaml, cont, ignoradas, alturas, faltando, tempos


def cmd_preparar(args):
    yaml, cont, ignoradas, alturas, faltando, tempos = preparar(args.exports, args.lote, args.val)
    print(f"{'':<8}{'imagens':>9}{'negativas':>11}" + "".join(f"{c:>11}" for c in CLASSES))
    for parte in ("train", "val"):
        c = cont[parte]
        print(f"{parte:<8}{c['imagens']:>9}{c['negativas']:>11}" + "".join(f"{c[k]:>11}" for k in CLASSES))
    if ignoradas:
        print("ignorados: " + ", ".join(f"{k} {v}" for k, v in ignoradas.items()))
    if faltando:
        print(f"ATENÇÃO: {len(faltando)} imagens do export não estão em {Path(args.lote) / 'images'} "
              f"(ex.: {faltando[0]}). Use o --lote de onde elas foram importadas.")
    if alturas:
        a = np.array(alturas)
        print(f"altura das caixas (px): mín {a.min():.0f} · p10 {np.percentile(a, 10):.0f} · "
              f"mediana {np.median(a):.0f} · máx {a.max():.0f}")
        if np.percentile(a, 10) < 16:
            print("  há muitos mobs pequenos: treine com --imgsz 1280 (ou 1024 no mínimo)")
    for pre, rotulo in ((False, "do zero"), (True, "corrigindo pré-anotação")):
        t = [s for s, p in tempos if p == pre]
        if t:
            print(f"tempo por imagem ({rotulo}): mediana {np.median(t):.0f} s · média {np.mean(t):.0f} s · {len(t)} imagens")
    if cont["val"]["imagens"] == 0:
        print("ATENÇÃO: validação vazia (poucas imagens por sessão). Anote mais antes de treinar.")
    print(f"\ndata.yaml: {yaml}")


# --- treinar ---------------------------------------------------------------------------
def dispositivo_auto():
    try:
        import torch
        return "0" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


def cmd_treinar(args):
    from ultralytics import YOLO
    disp = args.dispositivo or dispositivo_auto()
    print(f"treinando {args.modelo} em {disp} (imgsz {args.imgsz}, {args.epocas} épocas)")
    if disp == "cpu":
        print("  sem GPU: vai demorar. Para testar o processo antes, use --epocas 10.")
    projeto = Path(args.dados).resolve().parent.parent / "treinos"
    modelo = YOLO(args.modelo)  # baixa os pesos pré-treinados na 1ª vez
    modelo.train(data=args.dados, imgsz=args.imgsz, epochs=args.epocas, batch=args.batch, device=disp,
                 project=str(projeto), name=args.nome, patience=30, seed=0,
                 fliplr=0.5, mosaic=1.0, hsv_h=0.01,  # o jogo tem cores fixas: pouca variação de matiz
                 plots=True, exist_ok=False)
    melhor = Path(modelo.trainer.best)
    m = YOLO(melhor).val(data=args.dados, imgsz=args.imgsz, device=disp, plots=False)
    print(f"\nmelhor modelo: {melhor}")
    print(f"validação: mAP50 {m.box.map50:.3f} · mAP50-95 {m.box.map:.3f} · "
          f"precisão {m.box.mp:.3f} · recall {m.box.mr:.3f}")
    for i, nome in enumerate(CLASSES):
        if i < len(m.box.ap50):
            print(f"  {nome}: AP50 {m.box.ap50[i]:.3f}")


def cmd_velocidade(args):
    """Latência de detecção por imagem (o que importa para o tempo real)."""
    from ultralytics import YOLO
    disp = args.dispositivo or dispositivo_auto()
    modelo = YOLO(args.modelo)
    imagens = sorted(Path(args.imagens).glob("*.png"))[:args.n]
    if not imagens:
        raise SystemExit(f"nenhum PNG em {args.imagens}")
    mascaras, _ = carregar_mascaras()
    tempos, deteccoes = [], []
    for i, caminho in enumerate(imagens):
        img = aplicar_mascara(ler_png(caminho), mascaras)
        t0 = time.perf_counter()
        r = modelo.predict(img, imgsz=args.imgsz, device=disp, conf=args.conf, verbose=False)[0]
        if i >= 3:  # as primeiras aquecem
            tempos.append((time.perf_counter() - t0) * 1000)
        deteccoes.append(len(r.boxes))
    t = np.array(tempos)
    print(f"{len(imagens)} imagens em {disp} · imgsz {args.imgsz}: p50 {np.percentile(t, 50):.1f} ms · "
          f"p95 {np.percentile(t, 95):.1f} ms · média de {np.mean(deteccoes):.1f} detecções/imagem")


# --- pré-anotação ----------------------------------------------------------------------
def preanotar(modelo_pt, lote, exports=(), raiz=None, conf=0.3, imgsz=1024, dispositivo=None):
    """Detecta nas imagens do lote ainda NÃO anotadas e gera tarefas do Label Studio com as
    caixas como predições (o anotador só corrige). As imagens são servidas pelo próprio
    Label Studio a partir do disco (local files): nada é enviado de novo."""
    from ultralytics import YOLO
    lote = Path(lote)
    raiz = Path(raiz) if raiz else Path.home()
    feitas = set()
    for e in exports:
        feitas |= {n for n, _ in ler_export(e)[0]}
    mascaras, _ = carregar_mascaras()
    manifesto = _manifesto(lote)
    modelo = YOLO(modelo_pt)
    disp = dispositivo or dispositivo_auto()
    tarefas, n_caixas = [], 0
    for caminho in sorted((lote / "images").glob("*.png")):
        if caminho.name in feitas:
            continue
        img = ler_png(caminho)
        escala = float(manifesto.get(caminho.name, {}).get("escala") or 1.0)
        altura, largura = img.shape[:2]
        r = modelo.predict(aplicar_mascara(img, mascaras, escala), imgsz=imgsz, conf=conf,
                           device=disp, verbose=False)[0]
        resultado = []
        for (x0, y0, x1, y1), k, c in zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist(), r.boxes.conf.tolist()):
            resultado.append({
                "from_name": "label", "to_name": "image", "type": "rectanglelabels",
                "original_width": largura, "original_height": altura, "image_rotation": 0,
                "value": {"x": 100 * x0 / largura, "y": 100 * y0 / altura,
                          "width": 100 * (x1 - x0) / largura, "height": 100 * (y1 - y0) / altura,
                          "rotation": 0, "rectanglelabels": [CLASSES[int(k)]]},
                "score": round(float(c), 3)})
        n_caixas += len(resultado)
        relativo = caminho.resolve().relative_to(raiz.resolve()).as_posix()
        tarefas.append({"data": {"image": f"/data/local-files/?d={quote(relativo)}"},
                        "predictions": [{"model_version": Path(modelo_pt).parent.parent.name,
                                         "score": round(float(np.mean(r.boxes.conf.tolist())), 3)
                                         if resultado else 0.0,
                                         "result": resultado}]})
    return tarefas, n_caixas, len(feitas)


def cmd_preanotar(args):
    tarefas, n_caixas, n_feitas = preanotar(args.modelo, args.lote, args.exports, args.raiz,
                                            args.conf, args.imgsz, args.dispositivo)
    saida = Path(args.lote) / "preanotacao.json"
    saida.write_text(json.dumps(tarefas, ensure_ascii=False), encoding="utf-8")
    print(f"{len(tarefas)} imagens pré-anotadas ({n_caixas} caixas, conf ≥ {args.conf}); "
          f"{n_feitas} já anotadas ficaram de fora")
    print(f"arquivo: {saida}")


def main():
    parser = argparse.ArgumentParser(description="Label Studio -> YOLO: preparar, treinar, medir.")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("preparar", help="export JSON do Label Studio -> dataset YOLO mascarado")
    p.add_argument("exports", nargs="+", help="um ou mais export JSON (ex.: manual + correção)")
    p.add_argument("--lote", required=True, help="pasta do lote (a que tem images/ e manifesto.csv)")
    p.add_argument("--val", type=float, default=FRAC_VAL, help="fração final de cada sessão para validação")
    p.set_defaults(func=cmd_preparar)
    p = sub.add_parser("treinar", help="treina o YOLO")
    p.add_argument("dados", help="data.yaml gerado pelo preparar")
    p.add_argument("--modelo", default="yolo11n.pt")
    p.add_argument("--imgsz", type=int, default=1024)
    p.add_argument("--epocas", type=int, default=100)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--nome", default="mob")
    p.add_argument("--dispositivo", default=None, help="0 = 1ª GPU, cpu = processador (padrão: auto)")
    p.set_defaults(func=cmd_treinar)
    p = sub.add_parser("velocidade", help="mede a latência de detecção")
    p.add_argument("modelo")
    p.add_argument("imagens")
    p.add_argument("--imgsz", type=int, default=1024)
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("-n", type=int, default=50)
    p.add_argument("--dispositivo", default=None)
    p.set_defaults(func=cmd_velocidade)
    p = sub.add_parser("preanotar", help="gera tarefas do Label Studio com as detecções (para corrigir)")
    p.add_argument("modelo", help="best.pt")
    p.add_argument("--lote", required=True)
    p.add_argument("--exports", nargs="*", default=[], help="exports com as imagens já anotadas (puladas)")
    p.add_argument("--raiz", default=None, help="LABEL_STUDIO_LOCAL_FILES_DOCUMENT_ROOT (padrão: pasta do usuário)")
    p.add_argument("--conf", type=float, default=0.3)
    p.add_argument("--imgsz", type=int, default=1024)
    p.add_argument("--dispositivo", default=None)
    p.set_defaults(func=cmd_preanotar)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
