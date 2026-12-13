"""Imitação: transforma sessões gravadas em pares (estado -> tecla) e treina um classificador.

Uso:
  python imitacao.py dataset <sessao> [<sessao> ...] --csv dataset.csv
  python imitacao.py treinar <sessao> [<sessao> ...] [--saida modelos/imitacao.pkl]

Rótulo de cada linha de estado (10/s): a última tecla de ação apertada até a próxima linha,
ou "nada". Linhas com o jogo fora de foco ficam de fora.

São avaliadas duas tarefas:
  - decisão: só as linhas em que alguma tecla foi apertada -> QUAL tecla. Compara regras × modelo.
  - momento: todas as linhas -> tecla ou "nada" (QUANDO apertar).

As features vêm da classe Contexto, a mesma que o agente vai usar ao vivo, para que treino e
execução calculem tudo igual. Ela só usa a tela (estado) e as próprias teclas que o agente apertou.
"""
import argparse
import json
import pickle
from collections import Counter
from pathlib import Path

ACOES_PADRAO = ["F1", "F2", "F3", "F4", "F6"]
PAPEIS = {"F1": "debuff inicial", "F2": "magia + vulnerabilidade", "F3": "ataque", "F4": "ataque",
          "F6": "próximo alvo"}
NADA = "nada"
CAP_S = 10.0       # teto para "segundos desde ..."
CAP_N = 10         # teto para contagens
SALTO_HP_NOVO = 30.0  # HP do alvo que sobe tanto assim = outro mob
PRE_ALVO_S = 1.0     # apertos até 1 s antes de a janela do alvo mudar contam para o alvo novo
TROCA_S = 1.5        # depois do F6 a janela ainda mostra o alvo morto por ~0,5–1 s


# --- Features --------------------------------------------------------------------------
class Contexto:
    """Histórico curto que vira o vetor de features. Alimentar na ordem do tempo."""

    def __init__(self, acoes=ACOES_PADRAO, mundo=False):
        self.acoes = list(acoes)
        self.mundo = mundo  # usa as features do detector YOLO (gravações feitas com ele ligado)
        self.ultimo = {a: None for a in self.acoes}     # t da última vez que apertou
        self.no_alvo = {a: 0 for a in self.acoes}       # vezes apertada desde que o alvo atual surgiu
        self.recentes = []                              # (t, tecla) dos últimos segundos
        self.t_alvo = None                              # início do alvo atual
        self.nome = None
        self.hp_alvo = []                               # (t, hp) do alvo atual
        self.vitais = {"hp": 100.0, "mp": 100.0, "cp": 100.0}

    def apertou(self, t, tecla):
        if tecla in self.ultimo:
            self.ultimo[tecla] = t
            self.recentes = [(ti, k) for ti, k in self.recentes if t - ti <= PRE_ALVO_S] + [(t, tecla)]
            if self.t_alvo is not None:
                self.no_alvo[tecla] += 1

    def _novo_alvo(self, t):
        # A janela do alvo atualiza com atraso (jogo + 2 confirmações do rastreador): o que foi
        # apertado logo antes já era para este alvo. O F6 é o que trouxe o alvo, não conta.
        self.t_alvo = t
        self.no_alvo = {a: 0 for a in self.acoes}
        for ti, k in self.recentes:
            if t - ti <= PRE_ALVO_S and k != "F6":
                self.no_alvo[k] += 1
        self.hp_alvo = []

    def atualizar(self, t, estado):
        for k in self.vitais:  # mantém a última leitura válida
            if estado.get(k) is not None:
                self.vitais[k] = float(estado[k])

        alvo = estado.get("alvo") or {}
        presente = bool(alvo.get("presente"))
        hp = alvo.get("hp")
        if not presente:
            self.t_alvo, self.nome, self.hp_alvo = None, None, []
        else:
            nome = alvo.get("nome")
            subiu = (hp is not None and self.hp_alvo and hp - self.hp_alvo[-1][1] >= SALTO_HP_NOVO)
            if self.t_alvo is None or subiu or (nome and self.nome and nome != self.nome):
                self._novo_alvo(t)
            self.nome = nome or self.nome
            if hp is not None:
                self.hp_alvo.append((t, float(hp)))
                self.hp_alvo = [p for p in self.hp_alvo if t - p[0] <= 3.0]

        f = {
            "hp": self.vitais["hp"], "mp": self.vitais["mp"], "cp": self.vitais["cp"],
            "alvo_presente": float(presente),
            "alvo_morto": float(bool(alvo.get("morto"))),
            "alvo_hp": float(hp) if presente and hp is not None else -1.0,
            "alvo_ha_s": min(t - self.t_alvo, CAP_S * 3) if self.t_alvo is not None else -1.0,
            "alvo_dhp_1s": self._delta_hp(t, 1.0),
            "buffs": float(len(estado.get("buffs") or [])),
        }
        if self.mundo:
            m = estado.get("mundo")
            f["mundo_ok"] = float(m is not None)
            f["mobs_vivos"] = float(m["mobs_vivos"]) if m else 0.0
            f["mobs_mortos"] = float(m["mobs_mortos"]) if m else 0.0
            f["mob_dist"] = float(m["mob_dist"]) if m else -1.0
            f["mobs_perto"] = float(m["mobs_perto"]) if m else 0.0
            sem = m.get("sem_mob_ha_s") if m else None
            f["sem_mob_ha_s"] = min(float(sem), CAP_S * 3) if sem is not None else -1.0
        for a in self.acoes:
            u = self.ultimo[a]
            f[f"{a}_ha_s"] = min(t - u, CAP_S) if u is not None else CAP_S
            f[f"{a}_no_alvo"] = float(min(self.no_alvo[a], CAP_N))
        return f

    def _delta_hp(self, t, janela):
        if len(self.hp_alvo) < 2:
            return 0.0
        antigo = next((h for (ti, h) in self.hp_alvo if t - ti <= janela), self.hp_alvo[0][1])
        return self.hp_alvo[-1][1] - antigo


# --- Dataset ---------------------------------------------------------------------------
def _ler_jsonl(caminho):
    linhas = []
    with open(caminho, encoding="utf-8") as f:
        for linha in f:
            linha = linha.strip()
            if linha:
                try:
                    linhas.append(json.loads(linha))
                except json.JSONDecodeError:  # última linha cortada se o PC desligou
                    pass
    return linhas


def montar_sessao(pasta, acoes=ACOES_PADRAO, mundo=False):
    """Lista de (features: dict, rótulo: str) de uma sessão."""
    pasta = Path(pasta)
    estados = _ler_jsonl(pasta / "estado.jsonl")
    apertos = [(e["t"], e["tecla"]) for e in _ler_jsonl(pasta / "eventos.jsonl")
               if e.get("tipo") == "desce" and e.get("tecla") in acoes]
    apertos.sort()
    ctx = Contexto(acoes, mundo)
    amostras, j = [], 0
    for i, est in enumerate(estados):
        t = est["t"]
        while j < len(apertos) and apertos[j][0] <= t:  # passado: o agente sabe o que apertou
            ctx.apertou(*apertos[j])
            j += 1
        feats = ctx.atualizar(t, est)
        t_prox = estados[i + 1]["t"] if i + 1 < len(estados) else t + 0.1
        k, rotulo = j, NADA
        while k < len(apertos) and apertos[k][0] <= t_prox:  # futuro imediato: o rótulo
            rotulo = apertos[k][1]
            k += 1
        if est.get("foco") is False:
            continue
        amostras.append((feats, rotulo))
    return amostras


def montar(pastas, acoes=ACOES_PADRAO, mundo=False):
    return {Path(p).name: montar_sessao(p, acoes, mundo) for p in pastas}


def para_matriz(amostras, nomes=None):
    import numpy as np
    nomes = nomes or list(amostras[0][0].keys())
    X = np.array([[f[n] for n in nomes] for f, _ in amostras], dtype=np.float32)
    y = np.array([r for _, r in amostras])
    return X, y, nomes


def dividir(sessoes, frac_teste=0.3):
    """Várias sessões: a última é o teste. Uma só: corte no tempo (nunca embaralhar: linhas
    vizinhas são quase iguais e vazariam do treino para o teste)."""
    nomes = sorted(sessoes)
    if len(nomes) > 1:
        treino = [a for n in nomes[:-1] for a in sessoes[n]]
        return treino, sessoes[nomes[-1]], f"teste = sessão {nomes[-1]}"
    todas = sessoes[nomes[0]]
    corte = int(len(todas) * (1 - frac_teste))
    return todas[:corte], todas[corte:], f"teste = últimos {frac_teste:.0%} da sessão {nomes[0]}"


# --- Baseline de regras ----------------------------------------------------------------
def politica_regras(f):
    """Máquina de estados com a barra atual: sem alvo/morto -> F6 (uma vez: enquanto a troca
    está em andamento, segue atacando); alvo novo -> F1, F2; depois alterna F3/F4 (a que está
    há mais tempo sem uso)."""
    if f["alvo_presente"] < 0.5 or f["alvo_morto"] > 0.5:
        if f["F6_ha_s"] >= TROCA_S:
            return "F6"
        return "F3" if f["F3_ha_s"] >= f["F4_ha_s"] else "F4"
    if f["F1_no_alvo"] == 0:
        return "F1"
    if f["F2_no_alvo"] == 0:
        return "F2"
    return "F3" if f["F3_ha_s"] >= f["F4_ha_s"] else "F4"


# --- Avaliação -------------------------------------------------------------------------
def _relatorio(titulo, y_true, y_pred, classes):
    import warnings
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix
    acc = accuracy_score(y_true, y_pred)
    with warnings.catch_warnings():  # previsão de classe ausente no teste (ex.: F6) é esperada
        warnings.simplefilter("ignore", UserWarning)
        bal = balanced_accuracy_score(y_true, y_pred)
    print(f"  {titulo:<28} acerto {acc:6.1%}   acerto balanceado {bal:6.1%}")
    return acc, bal, confusion_matrix(y_true, y_pred, labels=classes)


def _matriz(m, classes):
    larg = max(6, max(len(c) for c in classes) + 1)
    print("    real \\ previsto " + "".join(f"{c:>{larg}}" for c in classes))
    for c, linha in zip(classes, m):
        print(f"    {c:<17}" + "".join(f"{v:>{larg}}" for v in linha))


def avaliar_tarefa(nome, treino, teste, com_regras):
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.tree import DecisionTreeClassifier, export_text

    Xtr, ytr, feats = para_matriz(treino)
    Xte, yte, _ = para_matriz(teste, feats)
    classes = sorted(set(ytr) | set(yte), key=lambda c: (c == NADA, c))
    print(f"\n== Tarefa {nome}: treino {len(ytr)} · teste {len(yte)}")
    print("  distribuição no treino: " + ", ".join(f"{c}={n}" for c, n in Counter(ytr).most_common()))

    maioria = Counter(ytr).most_common(1)[0][0]
    _relatorio(f"sempre '{maioria}'", yte, [maioria] * len(yte), classes)
    if com_regras:
        _, _, m = _relatorio("regras (máquina de estados)", yte, [politica_regras(f) for f, _ in teste], classes)

    arvore = DecisionTreeClassifier(max_depth=6, min_samples_leaf=5, class_weight="balanced", random_state=0)
    arvore.fit(Xtr, ytr)
    _relatorio("árvore de decisão (prof. 6)", yte, arvore.predict(Xte), classes)

    floresta = RandomForestClassifier(n_estimators=200, min_samples_leaf=3, class_weight="balanced",
                                      random_state=0, n_jobs=-1)
    floresta.fit(Xtr, ytr)
    _, _, m = _relatorio("floresta aleatória", yte, floresta.predict(Xte), classes)
    _matriz(m, classes)

    imp = sorted(zip(floresta.feature_importances_, feats), reverse=True)[:8]
    print("  features mais usadas: " + ", ".join(f"{n} {v:.2f}" for v, n in imp))
    return {"floresta": floresta, "arvore": arvore, "features": feats, "classes": list(floresta.classes_),
            "regras_arvore": export_text(arvore, feature_names=feats, max_depth=4)}


# --- CLI -------------------------------------------------------------------------------
def cmd_dataset(args):
    import csv
    sessoes = montar(args.pastas, args.acoes)
    with open(args.csv, "w", newline="", encoding="utf-8") as f:
        w = None
        for nome, amostras in sessoes.items():
            for feats, rotulo in amostras:
                if w is None:
                    w = csv.DictWriter(f, fieldnames=["sessao", *feats, "rotulo"])
                    w.writeheader()
                w.writerow({"sessao": nome, **feats, "rotulo": rotulo})
    total = sum(len(a) for a in sessoes.values())
    print(f"{total} linhas em {args.csv}")


def cmd_inspecionar(args):
    """Mostra o estado visto pelo agente no instante de cada aperto e o que as regras diriam."""
    sessoes = montar(args.pastas, args.acoes)
    for nome, amostras in sessoes.items():
        apertos = [(f, r) for f, r in amostras if r != NADA]
        print(f"\nsessão {nome}: {len(apertos)} apertos")
        print(f"  {'tecla':<6}{'n':>5}{'com alvo':>10}{'morto':>8}{'hp alvo':>9}"
              f"{'F1 no alvo':>12}{'F2 no alvo':>12}   regras diriam")
        for tecla in args.acoes:
            linhas = [f for f, r in apertos if r == tecla]
            if not linhas:
                continue
            media = lambda k: sum(f[k] for f in linhas) / len(linhas)
            pres = sum(f["alvo_presente"] > 0.5 for f in linhas) / len(linhas)
            morto = sum(f["alvo_morto"] > 0.5 for f in linhas) / len(linhas)
            hps = [f["alvo_hp"] for f in linhas if f["alvo_hp"] >= 0]
            hp = f"{sum(hps) / len(hps):8.1f}" if hps else "       -"
            regras = Counter(politica_regras(f) for f in linhas).most_common(3)
            print(f"  {tecla:<6}{len(linhas):>5}{pres:>10.0%}{morto:>8.0%} {hp}"
                  f"{media('F1_no_alvo'):>12.1f}{media('F2_no_alvo'):>12.1f}   "
                  + ", ".join(f"{k} {v}" for k, v in regras))
        print("  primeiras sequências (tecla @ t_alvo s | hp alvo | morto):")
        seq = [f"{r}@{f['alvo_ha_s']:.1f}|{f['alvo_hp']:.0f}|{int(f['alvo_morto'])}" for f, r in apertos[:args.n]]
        for i in range(0, len(seq), 8):
            print("    " + "  ".join(seq[i:i + 8]))


def cmd_treinar(args):
    sessoes = montar(args.pastas, args.acoes, args.mundo)
    if args.mundo:
        for nome, amostras in sessoes.items():
            ok = sum(f["mundo_ok"] for f, _ in amostras) / max(1, len(amostras))
            print(f"sessão {nome}: detector presente em {ok:.0%} das linhas")
    for nome, amostras in sessoes.items():
        c = Counter(r for _, r in amostras)
        print(f"sessão {nome}: {len(amostras)} linhas em foco · " +
              ", ".join(f"{k}={v}" for k, v in c.most_common()))
    treino, teste, como = dividir(sessoes, args.teste)
    print(f"divisão: {como}")

    so_aperto = lambda amostras: [a for a in amostras if a[1] != NADA]
    decisao = avaliar_tarefa("DECISÃO (qual tecla, só quando apertou)", so_aperto(treino), so_aperto(teste), True)
    momento = avaliar_tarefa("MOMENTO (tecla ou nada, toda linha)", treino, teste, False)

    print("\nRegras aprendidas pela árvore (decisão, até 4 níveis):")
    print(decisao["regras_arvore"])

    saida = Path(args.saida)
    saida.parent.mkdir(parents=True, exist_ok=True)
    with open(saida, "wb") as f:
        pickle.dump({"formato": 1, "acoes": args.acoes, "papeis": PAPEIS, "mundo": args.mundo,
                     "decisao": {k: decisao[k] for k in ("floresta", "features", "classes")},
                     "momento": {k: momento[k] for k in ("floresta", "features", "classes")},
                     "sessoes": sorted(sessoes)}, f)
    print(f"modelos salvos em {saida}")


def main():
    parser = argparse.ArgumentParser(description="Dataset e baseline de imitação.")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("dataset", help="exporta o dataset (features + rótulo) em CSV")
    p.add_argument("pastas", nargs="+")
    p.add_argument("--csv", default="dataset.csv")
    p.set_defaults(func=cmd_dataset)
    p = sub.add_parser("treinar", help="treina e avalia regras × árvore × floresta")
    p.add_argument("pastas", nargs="+")
    p.add_argument("--teste", type=float, default=0.3, help="fração final para teste (1 sessão)")
    p.add_argument("--saida", default="modelos/imitacao.pkl")
    p.add_argument("--mundo", action="store_true",
                   help="usa as features do YOLO (só para sessões gravadas com o detector ligado)")
    p.set_defaults(func=cmd_treinar)
    p = sub.add_parser("inspecionar", help="estado no instante de cada aperto × regras")
    p.add_argument("pastas", nargs="+")
    p.add_argument("-n", type=int, default=40, help="quantos apertos listar em sequência")
    p.set_defaults(func=cmd_inspecionar)
    for p in sub.choices.values():
        p.add_argument("--acoes", nargs="+", default=ACOES_PADRAO)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
