"""Gabarito numérico pelo método das linhas.

Discretização em x (nós x_i = i h, i = 0..N):
  - advecção na forma conservativa, fluxo f(u) = u^2/2, diferença central;
  - difusão por diferença central de segunda ordem;
  - Dirichlet u_0 = 1; Neumann em x = 1 por nó fantasma (u_{N+1} = u_{N-1}).
A integração no tempo usa um método implícito (BDF) do scipy, com a
esparsidade tridiagonal do jacobiano informada.

A diferença central é de segunda ordem e não oscila enquanto o Péclet de
malha h*Pe*max(u) < 2; com u <= 1 basta h*Pe < 2, o que é verificado.
"""
from dataclasses import dataclass

import numpy as np
from scipy.integrate import solve_ivp
from scipy.sparse import diags


def condicao_inicial(x, x0, eps):
    return 0.5 * (1.0 - np.tanh((x - x0) / eps))


def solucao_exata_burgers(x, t, Pe, x0):
    """Onda viajante exata para Da = 0 (Burgers viscosa), na reta inteira.

    u = 1/2 [1 - tanh(Pe/4 (x - t/2 - x0))], velocidade 1/2 (Rankine-Hugoniot).
    Coincide com a condição inicial quando eps = 4/Pe.
    """
    return 0.5 * (1.0 - np.tanh(Pe / 4.0 * (x - 0.5 * t - x0)))


@dataclass
class Resultado:
    x: np.ndarray   # (N+1,)
    t: np.ndarray   # (nt,)
    u: np.ndarray   # (nt, N+1)
    params: dict


REACOES = ("potencia", "logistica")


def resolver(Pe, Da, n, x0, T, N, t_saida=None, eps=None,
             rtol=1e-8, atol=1e-10, reacao="potencia"):
    """reacao="potencia":  termo  -Da u^n  (sumidouro; Da = 0 é Burgers puro)
    reacao="logistica": termo  +Da u (1 - u)  (fonte de Fisher; n é ignorado)"""
    if reacao not in REACOES:
        raise ValueError(f"reacao desconhecida: {reacao!r}; use {REACOES}")
    eps = 4.0 / Pe if eps is None else eps
    h = 1.0 / N
    if h * Pe >= 2.0:
        raise ValueError(f"Péclet de malha h*Pe = {h*Pe:.2f} >= 2: refine a malha.")
    x = np.linspace(0.0, 1.0, N + 1)
    t_saida = np.linspace(0.0, T, 201) if t_saida is None else np.asarray(t_saida)

    ub = np.empty(N + 2)  # buffer com contorno e nó fantasma
    ub[0] = 1.0

    def rhs(_t, v):
        ub[1:N + 1] = v
        ub[N + 1] = ub[N - 1]
        f = 0.5 * ub * ub
        conv = (f[2:] - f[:-2]) / (2.0 * h)
        difu = (ub[2:] - 2.0 * ub[1:-1] + ub[:-2]) / (h * h * Pe)
        if reacao == "potencia":
            if float(n).is_integer():
                return -conv + difu - Da * v ** n
            # n fracionário: u^n só existe para u >= 0
            return -conv + difu - Da * np.maximum(v, 0.0) ** n
        return -conv + difu + Da * v * (1.0 - v)

    esparsidade = diags([1.0, 1.0, 1.0], [-1, 0, 1], shape=(N, N))
    v0 = condicao_inicial(x[1:], x0, eps)
    sol = solve_ivp(rhs, (0.0, T), v0, method="BDF", t_eval=t_saida,
                    jac_sparsity=esparsidade, rtol=rtol, atol=atol)
    if not sol.success:
        raise RuntimeError(sol.message)

    u = np.vstack([np.ones((1, sol.t.size)), sol.y]).T
    params = dict(Pe=Pe, Da=Da, n=n, x0=x0, T=T, N=N, eps=eps, reacao=reacao)
    return Resultado(x=x, t=sol.t, u=u, params=params)


def resolver_cfg(cfg, N=None, **kw):
    """Atalho: resolve com os parâmetros de um Config."""
    return resolver(cfg.Pe, cfg.Da, cfg.n, cfg.x0, cfg.T,
                    N or cfg.N_gabarito,
                    t_saida=np.linspace(0.0, cfg.T, cfg.nt_saida),
                    eps=cfg.eps, **kw)


def erro_l2_relativo(u_aprox, u_ref):
    return np.linalg.norm(u_aprox - u_ref) / np.linalg.norm(u_ref)


def restringir(res, N_grosso):
    """Valores de uma solução fina nos nós de uma malha mais grossa (N_fino múltiplo de N_grosso)."""
    N_fino = res.x.size - 1
    passo = N_fino // N_grosso
    assert passo * N_grosso == N_fino, "N_fino precisa ser múltiplo de N_grosso"
    return res.u[:, ::passo]
