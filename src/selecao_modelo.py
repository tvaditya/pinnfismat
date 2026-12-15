"""Experimento C: os dados distinguem a estrutura da equação?

Cada modelo candidato é a mesma EDP com um termo de reação diferente:

    M0  sem reação         u_t + u u_x = (1/Pe) u_xx                 parâmetros: Pe
    M1  sumidouro linear   ... - Da u                                 Pe, Da
    M2  sumidouro quadr.   ... - Da u^2                               Pe, Da
    M3  fonte logística    ... + r u (1 - u)                          Pe, r

Ajuste por mínimos quadrados com o solver (como no inverso clássico) e
comparação por critérios de informação, que punem parâmetros a mais:

    AIC = m ln(RSS/m) + 2k            BIC = m ln(RSS/m) + k ln m

m = número de medidas, k = número de parâmetros. Menor é melhor; uma
diferença acima de ~10 é considerada evidência forte.
"""
import time
from dataclasses import dataclass

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import least_squares

from .solver import resolver


@dataclass(frozen=True)
class Modelo:
    nome: str
    rotulo: str
    reacao: str          # "potencia" ou "logistica"
    n: int               # ordem (só para "potencia")
    com_reacao: bool     # M0 não tem o segundo parâmetro


MODELOS = {
    "M0": Modelo("M0", "sem reação", "potencia", 1, False),
    "M1": Modelo("M1", "−Da u", "potencia", 1, True),
    "M2": Modelo("M2", "−Da u²", "potencia", 2, True),
    "M3": Modelo("M3", "+r u(1−u)", "logistica", 1, True),
}


def prever(modelo, Pe, Da, cfg, x, t, N=400):
    """u(x_j, t_j) segundo um modelo candidato (condição inicial e contorno conhecidos)."""
    t_unicos, inv = np.unique(t, return_inverse=True)
    r = resolver(Pe, Da if modelo.com_reacao else 0.0, modelo.n, cfg.x0, cfg.T, N,
                 t_saida=t_unicos, eps=4.0 / cfg.Pe, reacao=modelo.reacao)
    u = np.empty_like(x, dtype=float)
    for k in range(t_unicos.size):
        m = inv == k
        u[m] = CubicSpline(r.x, r.u[k])(x[m])
    return u


def ajustar(modelo, cfg, dados, Pe0=30.0, Da0=0.3, N=400,
            limites=((5.0, 700.0), (0.01, 10.0))):
    x, t, u_obs = dados["x"], dados["t"], dados["u_obs"]
    k = 2 if modelo.com_reacao else 1
    lo = np.log([limites[0][0], limites[1][0]])[:k]
    hi = np.log([limites[0][1], limites[1][1]])[:k]
    theta0 = np.log([Pe0, Da0])[:k]

    def residuos(theta):
        Pe = np.exp(theta[0])
        Da = np.exp(theta[1]) if k == 2 else 0.0
        return prever(modelo, Pe, Da, cfg, x, t, N) - u_obs

    t0 = time.perf_counter()
    sol = least_squares(residuos, theta0, bounds=(lo, hi), method="trf", diff_step=1e-4,
                        ftol=1e-12, xtol=1e-12, gtol=1e-12, max_nfev=200)
    m = u_obs.size
    rss = 2.0 * sol.cost
    rss_eff = max(rss, 1e-30)   # sem ruído, o modelo certo pode ter RSS ~ 0
    Pe = float(np.exp(sol.x[0]))
    Da = float(np.exp(sol.x[1])) if k == 2 else 0.0
    return dict(modelo=modelo.nome, Pe=Pe, Da=Da, k=k, rss=rss,
                aic=m * np.log(rss_eff / m) + 2 * k,
                bic=m * np.log(rss_eff / m) + k * np.log(m),
                segundos=time.perf_counter() - t0, sucesso=bool(sol.success))
