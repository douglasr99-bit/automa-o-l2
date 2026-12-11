"""Etapa 1B: medir quanto custa capturar a área do jogo.

Compara dois modos de usar o mss:
    A) cria um MSS() novo a cada captura (como janela.capturar faz hoje)
    B) cria o MSS() uma vez e reaproveita no loop

Uso (jogo aberto e VISÍVEL na tela; não precisa de administrador para capturar):
    python captura_bench.py
    python captura_bench.py -n 500
"""

import argparse
import sys
import time

import numpy as np

from janela import (MSS, eh_janela_principal, listar_janelas_processo,
                    regiao_cliente, tornar_dpi_aware)

AQUECIMENTO = 10  # primeiras capturas descartadas (a 1ª costuma ser bem mais lenta)


def achar_regiao():
    """Região da área cliente do jogo, ou encerra se a janela não for encontrada."""
    janelas = [j for j in listar_janelas_processo() if eh_janela_principal(j)]
    if not janelas:
        sys.exit("Janela do jogo não encontrada (o jogo está aberto?).")
    return regiao_cliente(janelas[0]["hwnd"])


def _frame(sct, regiao):
    """Uma captura já convertida para o formato que o agente usa (BGR, numpy).

    A conversão entra na medição de propósito: o agente sempre paga esse custo.
    """
    return np.asarray(sct.grab(regiao))[:, :, :3]


def medir_modo_a(regiao, n):
    """Modo A: MSS() criado a cada captura. Devolve a lista de tempos em SEGUNDOS."""
    tempos = []
    for _ in range(AQUECIMENTO + n):
        t0 = time.perf_counter()  # relógio monotônico e de alta resolução
        with MSS() as sct:
            _frame(sct, regiao)
        tempos.append(time.perf_counter() - t0)
    return tempos[AQUECIMENTO:]


def medir_modo_b(regiao, n):
    """Modo B: um único MSS() reaproveitado. Devolve a lista de tempos em SEGUNDOS."""
    tempos = []
    with MSS() as sct:  # custo de criação pago uma vez, fora da medição
        for _ in range(AQUECIMENTO + n):
            t0 = time.perf_counter()
            _frame(sct, regiao)
            tempos.append(time.perf_counter() - t0)
    return tempos[AQUECIMENTO:]


def resumo(tempos_s):
    """Converte a lista de tempos (s) em estatísticas (ms) e FPS."""
    ms = np.asarray(tempos_s) * 1000.0
    media = float(ms.mean())
    return {
        "media": media,
        "p50": float(np.percentile(ms, 50)),
        "p95": float(np.percentile(ms, 95)),
        "max": float(ms.max()),
        "fps": 1000.0 / media if media > 0 else float("inf"),
    }


def imprimir_tabela(linhas):
    """linhas: lista de (nome_do_modo, dict_do_resumo)."""
    print(f"\n{'modo':<28}{'média':>9}{'p50':>9}{'p95':>9}{'máx':>9}{'FPS':>9}")
    print("-" * 73)
    for nome, r in linhas:
        print(f"{nome:<28}{r['media']:>8.2f} {r['p50']:>8.2f} {r['p95']:>8.2f} "
              f"{r['max']:>8.2f} {r['fps']:>8.1f}")
    print("(tempos em ms)")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("-n", type=int, default=300, help="capturas medidas por modo")
    args = parser.parse_args()

    tornar_dpi_aware()  # antes de ler coordenadas
    regiao = achar_regiao()
    print(f"Região: {regiao}  |  {args.n} capturas por modo (+{AQUECIMENTO} de aquecimento)")

    linhas = [
        ("A: MSS() a cada captura", resumo(medir_modo_a(regiao, args.n))),
        ("B: MSS() reaproveitado", resumo(medir_modo_b(regiao, args.n))),
    ]
    imprimir_tabela(linhas)


if __name__ == "__main__":
    main()
