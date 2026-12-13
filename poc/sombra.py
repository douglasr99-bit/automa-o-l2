"""Modo sombra: o agente decide ao vivo, mas NÃO envia nada. Só compara com o jogador.

A cada leitura do painel (10/s), o estado da tela passa pelo mesmo `imitacao.Contexto` usado
no treino, e saem duas sugestões: a do modelo de imitação (floresta treinada por
`python imitacao.py treinar`) e a das regras (`imitacao.politica_regras`). Quando o jogador
aperta uma tecla de ação, ela é comparada com a sugestão feita no tick anterior: é a mesma
definição de rótulo do treino (tecla apertada entre uma leitura e a próxima).

Métricas: concordância modelo × jogador e regras × jogador (geral e por tecla) e latência
(decisão e ponta a ponta, do frame capturado até a sugestão pronta).
"""
import collections
import pickle
import threading
import time
from pathlib import Path

import numpy as np

import gravador
import imitacao

MODELO_PADRAO = Path(__file__).resolve().parent / "modelos" / "imitacao.pkl"


def _pct(v):
    return round(float(np.percentile(v, 50)), 2), round(float(np.percentile(v, 95)), 2)


class Sombra:
    def __init__(self, caminho=MODELO_PADRAO):
        self.lock = threading.Lock()
        self.caminho = Path(caminho)
        self.modelo, self.erro = None, None
        self.carregar()

    # --- modelo --------------------------------------------------------------------
    def carregar(self, caminho=None):
        """(Re)carrega o modelo e zera as estatísticas. Devolve (ok, mensagem)."""
        if caminho:
            self.caminho = Path(caminho)
        modelo, erro = None, None
        if not self.caminho.exists():
            erro = f"modelo não encontrado: {self.caminho} (rode python imitacao.py treinar ...)"
        else:
            try:
                with open(self.caminho, "rb") as f:  # arquivo gerado por você mesmo (pickle)
                    modelo = pickle.load(f)
                ctx = imitacao.Contexto(modelo["acoes"], modelo.get("mundo", False))
                faltando = [n for n in modelo["decisao"]["features"] if n not in ctx.atualizar(0.0, {})]
                if faltando:
                    erro, modelo = f"modelo de outra versão (features {faltando}): treine de novo", None
                else:
                    for tarefa in ("decisao", "momento"):  # 1 amostra por vez: threads só atrasam
                        modelo[tarefa]["floresta"].set_params(n_jobs=1)
            except Exception as e:  # sklearn ausente, arquivo corrompido...
                erro, modelo = f"falha ao carregar o modelo: {e!r}", None
        with self.lock:
            self.modelo, self.erro = modelo, erro
            self._zerar()
        return erro is None, erro or f"modelo carregado ({', '.join(modelo['sessoes'])})"

    def zerar(self):
        with self.lock:
            self._zerar()

    def _zerar(self):
        acoes = self.modelo["acoes"] if self.modelo else imitacao.ACOES_PADRAO
        self.acoes = list(acoes)
        self.ctx = imitacao.Contexto(acoes, self.modelo.get("mundo", False) if self.modelo else False)
        self.pendentes = []         # apertos ainda não processados (thread de entrada)
        self.anterior = None        # sugestão do último tick: (t, modelo, regras)
        self.sugestao = None
        self.n = 0
        self.acerto_modelo = self.acerto_regras = 0
        self.por_tecla = {a: [0, 0, 0] for a in acoes}  # [n, acertos modelo, acertos regras]
        self.ultimas = collections.deque(maxlen=12)
        self.lat_decisao = collections.deque(maxlen=300)
        self.lat_ponta = collections.deque(maxlen=300)
        self.inicio = time.perf_counter()

    # --- entrada (thread de entrada) ----------------------------------------------
    def evento(self, t, tipo, tecla, mouse=None):
        if tipo == "desce" and tecla in self.acoes:
            with self.lock:
                self.pendentes.append((t, tecla))

    # --- decisão (thread de leitura) ----------------------------------------------
    def passo(self, t, jogo, foco=True, t_frame=None):
        """Uma leitura do painel. `t` e os eventos usam o mesmo relógio (perf_counter)."""
        with self.lock:
            if self.modelo is None:
                return
            agora = [p for p in self.pendentes if p[0] <= t]
            self.pendentes = [p for p in self.pendentes if p[0] > t]

            # 1) o que o jogador apertou desde o último tick é o "rótulo" da sugestão anterior
            if agora and self.anterior is not None and foco:
                real = agora[-1][1]
                _, sug_modelo, sug_regras = self.anterior
                self.n += 1
                self.acerto_modelo += sug_modelo == real
                self.acerto_regras += sug_regras == real
                c = self.por_tecla.setdefault(real, [0, 0, 0])
                c[0] += 1
                c[1] += sug_modelo == real
                c[2] += sug_regras == real
                self.ultimas.appendleft({"real": real, "modelo": sug_modelo, "regras": sug_regras})

            # 2) atualiza o histórico com os apertos (passado) e decide o próximo
            for p in agora:
                self.ctx.apertou(*p)
            t0 = time.perf_counter()
            feats = self.ctx.atualizar(t, gravador.compactar(jogo))
            if not foco:
                self.anterior = self.sugestao = None
                return
            dec, mom = self.modelo["decisao"], self.modelo["momento"]
            x = np.array([[feats[n] for n in dec["features"]]], dtype=np.float32)
            prob = dec["floresta"].predict_proba(x)[0]
            ordem = np.argsort(prob)[::-1]
            classes = dec["floresta"].classes_
            sug_modelo = str(classes[ordem[0]])
            xm = np.array([[feats[n] for n in mom["features"]]], dtype=np.float32)
            momento = str(mom["floresta"].predict(xm)[0])
            sug_regras = imitacao.politica_regras(feats)
            fim = time.perf_counter()

            self.lat_decisao.append((fim - t0) * 1000)
            if t_frame is not None:
                self.lat_ponta.append((fim - t_frame) * 1000)
            self.anterior = (t, sug_modelo, sug_regras)
            self.sugestao = {
                "modelo": sug_modelo, "prob": round(float(prob[ordem[0]]), 2),
                "top": [[str(classes[i]), round(float(prob[i]), 2)] for i in ordem[:3]],
                "regras": sug_regras, "momento": momento,
                "papel": imitacao.PAPEIS.get(sug_modelo, ""),
            }

    # --- painel ------------------------------------------------------------------
    def status(self):
        with self.lock:
            if self.modelo is None:
                return {"ativo": False, "erro": self.erro}
            pct = lambda a, n: round(100 * a / n, 1) if n else None
            lat = {}
            if self.lat_decisao:
                lat["decisao_p50"], lat["decisao_p95"] = _pct(self.lat_decisao)
            if self.lat_ponta:
                lat["ponta_p50"], lat["ponta_p95"] = _pct(self.lat_ponta)
            return {
                "ativo": True, "erro": None, "modelo": self.caminho.name,
                "sessoes": self.modelo.get("sessoes", []),
                "sugestao": self.sugestao,
                "n": self.n, "modelo_pct": pct(self.acerto_modelo, self.n),
                "regras_pct": pct(self.acerto_regras, self.n),
                "por_tecla": {k: {"n": v[0], "modelo": pct(v[1], v[0]), "regras": pct(v[2], v[0])}
                              for k, v in self.por_tecla.items() if v[0]},
                "ultimas": list(self.ultimas), "latencia": lat,
                "minutos": round((time.perf_counter() - self.inicio) / 60, 1),
            }


def reproduzir(pasta, caminho=MODELO_PADRAO):
    """Passa uma sessão gravada pelo modo sombra, como se fosse ao vivo (teste offline)."""
    pasta = Path(pasta)
    s = Sombra(caminho)
    if s.modelo is None:
        raise SystemExit(s.erro)
    estados = imitacao._ler_jsonl(pasta / "estado.jsonl")
    eventos = [e for e in imitacao._ler_jsonl(pasta / "eventos.jsonl") if e.get("tipo") == "desce"]
    j = 0
    for est in estados:
        while j < len(eventos) and eventos[j]["t"] <= est["t"]:
            s.evento(eventos[j]["t"], "desce", eventos[j]["tecla"])
            j += 1
        # o estado gravado já é compacto: reconstrói o formato do painel para compactar()
        jogo = _jogo_de_compacto(est)
        s.passo(est["t"], jogo, foco=est.get("foco") is not False)
    return s.status()


def _jogo_de_compacto(est):
    barras = {k: {"pct": est.get(k), "valida": est.get(k) is not None} for k in ("cp", "hp", "mp")}
    numeros = {k: ({"atual": est[k + "_num"][0], "maximo": est[k + "_num"][1], "valido": True}
                   if est.get(k + "_num") else None) for k in ("cp", "hp", "mp")}
    a = est.get("alvo")
    alvo = dict(a, kills=est.get("kills")) if a else None
    buffs = {"ativos": {n: {} for n in est.get("buffs") or []}} if est.get("buffs") is not None else None
    m = est.get("mundo")
    mundo = ({"pronto": True, **m, "deteccoes": [dict(zip(("classe", "conf", "x0", "y0", "x1", "y1"), c))
                                                 for c in m.get("caixas", [])]} if m else None)
    return {"barras": barras, "numeros": numeros, "alvo": alvo, "buffs": buffs, "mundo": mundo,
            "xp": {"xp": est.get("xp")} if est.get("xp") is not None else None}


if __name__ == "__main__":
    import argparse
    import json
    p = argparse.ArgumentParser(description="Reproduz uma sessão gravada no modo sombra.")
    p.add_argument("pasta")
    p.add_argument("--modelo", default=str(MODELO_PADRAO))
    a = p.parse_args()
    r = reproduzir(a.pasta, a.modelo)
    r.pop("ultimas", None)
    print(json.dumps(r, ensure_ascii=False, indent=2))
