"""Problema inverso clássico: mínimos quadrados com o solver numérico.

Incógnitas: theta = (log Pe, log Da). Para cada theta, resolve-se a EDP e
compara-se com as 20 medidas:

    r(theta) = u_modelo(x_j, t_j; theta) - u_obs_j,     min ||r||^2

O ajuste usa scipy.optimize.least_squares (região de confiança), com o
jacobiano por diferenças finitas (cada avaliação = uma solução da EDP).

"Crime inverso": se o modelo do ajuste for exatamente o mesmo que gerou os
dados (mesma malha), o caso sem ruído fica artificialmente perfeito. Por isso
o ajuste usa por padrão uma malha diferente da do gabarito (N = 400 contra 800).
"""
import time

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import least_squares

from .solver import resolver


def modelo_nos_pontos(Pe, Da, cfg, x, t, N=400):
    """u(x_j, t_j) pelo solver: resolve nos instantes medidos e interpola em x."""
    t_unicos, inv = np.unique(t, return_inverse=True)
    r = resolver(Pe, Da, cfg.n, cfg.x0, cfg.T, N, t_saida=t_unicos, eps=4.0 / cfg.Pe)
    # eps fixo pela condição inicial verdadeira: a condição inicial é dado conhecido,
    # não muda com o Pe testado
    u = np.empty_like(x, dtype=float)
    for k in range(t_unicos.size):
        m = inv == k
        u[m] = CubicSpline(r.x, r.u[k])(x[m])
    return u


def ajustar(cfg, dados, Pe0, Da0, N=400, limites=((5.0, 700.0), (0.01, 10.0))):
    """Ajuste por mínimos quadrados a partir do chute (Pe0, Da0).

    Devolve Pe, Da, desvios-padrão estimados (pela curvatura, J^T J), número de
    soluções da EDP e tempo.
    """
    x, t, u_obs = dados["x"], dados["t"], dados["u_obs"]
    avaliacoes = [0]

    def residuos(theta):
        avaliacoes[0] += 1
        Pe, Da = np.exp(theta)
        return modelo_nos_pontos(Pe, Da, cfg, x, t, N) - u_obs

    lo = np.log([limites[0][0], limites[1][0]])
    hi = np.log([limites[0][1], limites[1][1]])
    t0 = time.perf_counter()
    sol = least_squares(residuos, np.log([Pe0, Da0]), bounds=(lo, hi),
                        method="trf", diff_step=1e-4, x_scale=1.0,
                        ftol=1e-12, xtol=1e-12, gtol=1e-12, max_nfev=200)
    segundos = time.perf_counter() - t0

    Pe, Da = np.exp(sol.x)
    # incerteza: cov(theta) = s^2 (J^T J)^-1, s^2 = variância dos resíduos.
    # Propaga para (Pe, Da) por d exp(theta) = exp(theta) d theta.
    m, p = u_obs.size, 2
    s2 = 2.0 * sol.cost / (m - p)
    try:
        cov = s2 * np.linalg.inv(sol.jac.T @ sol.jac)
        dPe, dDa = np.sqrt(np.diag(cov)) * np.array([Pe, Da])
    except np.linalg.LinAlgError:
        dPe = dDa = np.nan
    return dict(Pe=Pe, Da=Da, dPe=dPe, dDa=dDa, custo=2.0 * sol.cost,
                avaliacoes=avaliacoes[0], segundos=segundos,
                sucesso=bool(sol.success), mensagem=sol.message)


def mapa_custo(cfg, dados, Pes, Das, N=400):
    """||r||^2 numa grade (Pe, Da): mostra se há vale de compensação."""
    C = np.empty((len(Das), len(Pes)))
    for i, Da in enumerate(Das):
        for j, Pe in enumerate(Pes):
            r = modelo_nos_pontos(Pe, Da, cfg, dados["x"], dados["t"], N) - dados["u_obs"]
            C[i, j] = r @ r
    return C
