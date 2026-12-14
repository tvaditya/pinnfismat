"""Dados esparsos e ruidosos tirados do gabarito.

Duas estratégias de medição:
  - "espalhados": n pontos (x, t) por hipercubo latino em (0, 1] x (0, T];
  - "sensores":   posições x fixas, cada uma medida em alguns instantes
                  (imita monitoramento em poços).

Ruído: gaussiano ADITIVO, u_obs = u + sigma * z, com sigma = nível (ex.: 0.01).
Como u varia em [0, 1], o nível é uma fração da amplitude do sinal. Não se faz
corte em [0, 1]: medidas negativas perto de u = 0 são o que um sensor real daria.

Duas sementes separadas, de propósito:
  - semente_pontos: decide ONDE se mede (fixa entre repetições);
  - semente_ruido:  decide o ruído (varia entre repetições).
Assim a dispersão entre repetições mede o efeito do ruído, não da geometria.
"""
from pathlib import Path

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.stats import qmc

ESTRATEGIAS = ("espalhados", "sensores")


# --- onde medir -------------------------------------------------------------

def pontos_espalhados(n, T, semente):
    """n pontos (x, t) por hipercubo latino, evitando t = 0 e x = 0 (já conhecidos)."""
    amostrador = qmc.LatinHypercube(d=2, seed=semente)
    p = amostrador.random(n)
    x = p[:, 0]
    t = p[:, 1] * T
    # leva 0 para fora: o hipercubo latino gera em [0, 1); trocamos v por 1 - v
    return 1.0 - x, T - t


def pontos_sensores(sensores_x, sensores_t):
    X, Tt = np.meshgrid(np.asarray(sensores_x, float), np.asarray(sensores_t, float),
                        indexing="ij")
    return X.ravel(), Tt.ravel()


def pontos(cfg, estrategia):
    if estrategia == "espalhados":
        return pontos_espalhados(cfg.n_amostras, cfg.T, cfg.semente_pontos)
    if estrategia == "sensores":
        return pontos_sensores(cfg.sensores_x, cfg.sensores_t)
    raise ValueError(f"estratégia desconhecida: {estrategia!r}; use {ESTRATEGIAS}")


# --- o que se mede ----------------------------------------------------------

def interpolar(res, x, t):
    """u do gabarito em pontos arbitrários (interpolação cúbica na malha (t, x))."""
    f = RegularGridInterpolator((res.t, res.x), res.u, method="cubic")
    return f(np.column_stack([t, x]))


def adicionar_ruido(u, nivel, semente):
    rng = np.random.default_rng(semente)
    return u + nivel * rng.standard_normal(u.shape)


def gerar_conjunto(res, cfg, estrategia, nivel, semente_ruido):
    x, t = pontos(cfg, estrategia)
    u_limpo = interpolar(res, x, t)
    u_obs = adicionar_ruido(u_limpo, nivel, semente_ruido)
    return dict(x=x, t=t, u_limpo=u_limpo, u_obs=u_obs,
                estrategia=estrategia, nivel=nivel,
                semente_pontos=cfg.semente_pontos, semente_ruido=semente_ruido,
                Pe=cfg.Pe, Da=cfg.Da, n=cfg.n)


# --- arquivos ---------------------------------------------------------------

def nome_arquivo(estrategia, nivel, semente_ruido):
    return f"amostras_{estrategia}_ruido{round(nivel * 100)}pct_s{semente_ruido}.npz"


def salvar_conjunto(conj, pasta):
    pasta = Path(pasta)
    pasta.mkdir(parents=True, exist_ok=True)
    caminho = pasta / nome_arquivo(conj["estrategia"], conj["nivel"], conj["semente_ruido"])
    np.savez(caminho, **conj)
    return caminho


def carregar_conjunto(caminho):
    with np.load(caminho) as z:
        conj = {k: z[k] for k in z.files}
    for k in ("estrategia",):
        conj[k] = str(conj[k])
    for k in ("nivel", "Pe", "Da"):
        conj[k] = float(conj[k])
    for k in ("semente_pontos", "semente_ruido", "n"):
        conj[k] = int(conj[k])
    return conj


def gerar_todos(res, cfg, pasta):
    """Todas as combinações estratégia x nível x semente. Devolve a lista de caminhos."""
    caminhos = []
    for estrategia in ESTRATEGIAS:
        for nivel in cfg.niveis_ruido:
            for s in cfg.sementes:
                conj = gerar_conjunto(res, cfg, estrategia, nivel, s)
                caminhos.append(salvar_conjunto(conj, pasta))
    return caminhos
