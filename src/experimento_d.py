"""Experimento D: a ordem da reação n como parâmetro aprendido.

A PINN aprende log Pe, log Da e n juntos, a partir de 20 medidas, partindo de
Pe = 30, Da = 0,3 e n = 1,5 (a meio caminho entre as duas verdades, n = 1 e n = 2).
Linha de base: o mesmo problema por mínimos quadrados com o solver (3 parâmetros).
"""
import json
import time
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import least_squares

from . import amostragem, pinn as P, solver

N_INICIAL = 1.5


def nome_caso(verdade_n, estrategia, nivel, semente):
    return f"ordem_verdade{verdade_n}_{estrategia}_ruido{round(nivel * 100)}pct_s{semente}"


def rodar_pinn(cfg, verdade_n, dir_dados, estrategia, nivel, semente, dir_saida,
               gabarito=None, verbose=True):
    dir_saida = Path(dir_saida)
    dir_saida.mkdir(parents=True, exist_ok=True)
    nome = nome_caso(verdade_n, estrategia, nivel, semente)
    arq = dir_saida / f"{nome}.json"
    if arq.exists():
        return json.loads(arq.read_text())

    dados = amostragem.carregar_conjunto(Path(dir_dados) / amostragem.nome_arquivo(estrategia, nivel, semente))
    avaliar = None
    if gabarito is not None:
        xs, ts, us = gabarito["x"][::8], gabarito["t"][::4], gabarito["u"][::4, ::8]
        avaliar = lambda m: solver.erro_l2_relativo(m.prever(xs, ts), us)

    P.fixar_sementes(semente)
    pontos = P.gerar_pontos(cfg, semente=semente, dados=dados)
    P.fixar_sementes(semente)
    modelo = P.PINN(cfg, Pe=cfg.Pe_inicial, Da=cfg.Da_inicial, inverso=True, n_inicial=N_INICIAL)
    if verbose:
        print(f"--- {nome}: chute Pe = {cfg.Pe_inicial:g}, Da = {cfg.Da_inicial:g}, n = {N_INICIAL:g}")
    hist = P.treinar(modelo, pontos, avaliar=avaliar, verbose=verbose)
    P.salvar(modelo, hist, dir_saida / f"{nome}.pt")

    Pe, Da = modelo.fis.valores()
    n = float(modelo.fis.n_ordem.detach())
    r = dict(caso=nome, metodo="PINN", verdade_n=verdade_n, estrategia=estrategia, nivel=nivel, semente=semente,
             Pe=Pe, Da=Da, n=n, erro_l2_campo=float(hist.erro_l2[-1]) if avaliar else None,
             segundos=hist.segundos)
    arq.write_text(json.dumps(r, indent=2))
    return r


def ajustar_classico(cfg, dados, Pe0=30.0, Da0=0.3, n0=N_INICIAL, N=400):
    """Mínimos quadrados em (log Pe, log Da, n) com o solver."""
    x, t, u_obs = dados["x"], dados["t"], dados["u_obs"]
    t_unicos, inv = np.unique(t, return_inverse=True)

    def prever(theta):
        Pe, Da, n = np.exp(theta[0]), np.exp(theta[1]), theta[2]
        r = solver.resolver(Pe, Da, n, cfg.x0, cfg.T, N, t_saida=t_unicos, eps=4.0 / cfg.Pe)
        u = np.empty_like(x, dtype=float)
        for k in range(t_unicos.size):
            m = inv == k
            u[m] = CubicSpline(r.x, r.u[k])(x[m])
        return u

    t0 = time.perf_counter()
    sol = least_squares(lambda th: prever(th) - u_obs, [np.log(Pe0), np.log(Da0), n0],
                        bounds=([np.log(5), np.log(0.01), 0.5], [np.log(700), np.log(10), 3.0]),
                        method="trf", diff_step=1e-4, ftol=1e-12, xtol=1e-12, gtol=1e-12, max_nfev=300)
    Pe, Da, n = np.exp(sol.x[0]), np.exp(sol.x[1]), sol.x[2]
    s2 = 2 * sol.cost / (u_obs.size - 3)
    try:
        cov = s2 * np.linalg.inv(sol.jac.T @ sol.jac)
        dPe, dDa, dn = np.sqrt(np.diag(cov)) * np.array([Pe, Da, 1.0])
    except np.linalg.LinAlgError:
        dPe = dDa = dn = np.nan
    return dict(metodo="clássico", Pe=float(Pe), Da=float(Da), n=float(n),
                dPe=float(dPe), dDa=float(dDa), dn=float(dn), segundos=time.perf_counter() - t0)
