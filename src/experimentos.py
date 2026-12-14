"""Rodadas do problema inverso: um caso = (estratégia, nível de ruído, semente).

Cada caso treina uma PINN com Pe e Da desconhecidos (partindo de cfg.Pe_inicial
e cfg.Da_inicial) a partir de 20 medidas, e salva pesos + histórico + resumo.
Casos já rodados são pulados, então dá para interromper e continuar depois.
"""
import json
from pathlib import Path

import numpy as np

from . import amostragem, pinn as P, solver


def nome_caso(estrategia, nivel, semente):
    return f"inverso_{estrategia}_ruido{round(nivel * 100)}pct_s{semente}"


def rodar_inverso(cfg, estrategia, nivel, semente, dir_dados, dir_saida,
                  gabarito=None, verbose=True):
    dir_saida = Path(dir_saida)
    dir_saida.mkdir(parents=True, exist_ok=True)
    nome = nome_caso(estrategia, nivel, semente)
    arq_resumo = dir_saida / f"{nome}.json"
    if arq_resumo.exists():
        return json.loads(arq_resumo.read_text())

    dados = amostragem.carregar_conjunto(
        Path(dir_dados) / amostragem.nome_arquivo(estrategia, nivel, semente))

    avaliar = None
    if gabarito is not None:
        xs, ts, us = gabarito["x"][::8], gabarito["t"][::4], gabarito["u"][::4, ::8]
        avaliar = lambda m: solver.erro_l2_relativo(m.prever(xs, ts), us)

    P.fixar_sementes(semente)
    pontos = P.gerar_pontos(cfg, semente=semente, dados=dados)
    P.fixar_sementes(semente)
    modelo = P.PINN(cfg, Pe=cfg.Pe_inicial, Da=cfg.Da_inicial, inverso=True)
    if verbose:
        print(f"--- {nome}: chute Pe = {cfg.Pe_inicial:g}, Da = {cfg.Da_inicial:g}")
    hist = P.treinar(modelo, pontos, avaliar=avaliar, verbose=verbose)
    P.salvar(modelo, hist, dir_saida / f"{nome}.pt")

    Pe, Da = modelo.fis.valores()
    resumo = dict(caso=nome, estrategia=estrategia, nivel=nivel, semente=semente,
                  Pe=Pe, Da=Da, Pe_verdadeiro=cfg.Pe, Da_verdadeiro=cfg.Da,
                  erro_rel_Pe=abs(Pe - cfg.Pe) / cfg.Pe, erro_rel_Da=abs(Da - cfg.Da) / cfg.Da,
                  erro_l2_campo=float(hist.erro_l2[-1]) if avaliar else None,
                  segundos=hist.segundos)
    arq_resumo.write_text(json.dumps(resumo, indent=2))
    return resumo
