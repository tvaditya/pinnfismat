"""Estilo único para todas as figuras do trabalho."""
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt

CORES = {
    "gabarito": "#1f2a44",   # azul-escuro: verdade
    "pinn": "#d1495b",       # vermelho: PINN
    "classico": "#00798c",   # verde-azulado: método clássico
    "dados": "#edae49",      # amarelo: medidas
    "neutro": "#8d8d8d",
}
MAPA = "viridis"


def estilo():
    mpl.rcParams.update({
        "figure.dpi": 110,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "legend.frameon": False,
        "mathtext.fontset": "cm",
    })


def salvar(fig, nome, pasta):
    pasta = Path(pasta)
    pasta.mkdir(parents=True, exist_ok=True)
    caminho = pasta / f"{nome}.png"
    fig.savefig(caminho)
    return caminho


def mapa_campo(ax, x, t, u, titulo=None, vmin=0.0, vmax=1.0):
    """u(x, t) como mapa de cores, x na horizontal e t na vertical."""
    im = ax.pcolormesh(x, t, u, shading="auto", cmap=MAPA, vmin=vmin, vmax=vmax,
                       rasterized=True)
    ax.set_xlabel(r"$x$")
    ax.set_ylabel(r"$t$")
    ax.grid(False)
    if titulo:
        ax.set_title(titulo)
    return im
