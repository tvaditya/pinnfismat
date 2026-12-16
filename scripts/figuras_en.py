"""English versions of the figures used in the presentation.

Reads only saved results (dados/ and resultados/); trains nothing.
Run from the project root:  uv run python scripts/figuras_en.py
Output: resultados/figuras/en/*.png
"""
import json
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from config import CFG, DIR_DADOS, DIR_RESULTADOS  # noqa: E402
from src import amostragem, plots, solver  # noqa: E402
from src import pinn as P  # noqa: E402

plots.estilo()
plt.rcParams.update({"font.size": 12, "axes.titlesize": 13, "axes.labelsize": 12, "legend.fontsize": 10})
OUT = DIR_RESULTADOS / "figuras" / "en"
SLIDE = (13.3, 5.6)
NOME = {"espalhados": "scattered", "sensores": "sensors"}
CURTO = {"espalhados": "scat.", "sensores": "sens."}
COR = {"espalhados": plots.CORES["pinn"], "sensores": plots.CORES["classico"]}

g = dict(np.load(DIR_DADOS / "gabarito.npz"))
x_g, t_g, u_g = g["x"], g["t"], g["u"]


def salvar(fig, nome):
    print("  ", plots.salvar(fig, nome, OUT).relative_to(RAIZ))
    plt.close(fig)


# 1. problem and data ---------------------------------------------------------------
def fig_problema():
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=SLIDE, layout="constrained")
    im = plots.mapa_campo(a1, x_g, t_g, u_g, r"Reference $u(x,t)$ (Pe = 100, Da = 1)")
    fig.colorbar(im, ax=a1).ax.set_title(r"$u$")
    for ti, c in zip([0, 0.25, 0.5, 0.75, 1.0], plt.cm.viridis(np.linspace(0.1, 0.9, 5))):
        k = np.argmin(np.abs(t_g - ti))
        a2.plot(x_g, u_g[k], color=c, lw=2, label=fr"$t = {ti:g}$")
    a2.plot(x_g, np.clip(1 - CFG.Da * x_g, 0, None), "k--", lw=1, label=r"$1 - \mathrm{Da}\,x$")
    a2.set_xlabel(r"$x$"); a2.set_ylabel(r"$u$"); a2.set_title("A front that advances and weakens")
    a2.legend(fontsize=9)
    for e, mk in (("espalhados", "o"), ("sensores", "s")):
        d = amostragem.carregar_conjunto(DIR_DADOS / amostragem.nome_arquivo(e, 0.0, 0))
        a3.scatter(d["x"], d["t"], marker=mk, s=45, color=COR[e], edgecolors="k", lw=0.6, label=f"{NOME[e]} (20)")
    a3.contour(x_g, t_g, u_g, levels=[0.05, 0.5], colors="k", linewidths=0.8, linestyles=[":", "-"])
    a3.set_xlim(0, 1); a3.set_ylim(0, 1)
    a3.set_xlabel(r"$x$"); a3.set_ylabel(r"$t$"); a3.set_title("Where we measure (line: front $u = 0.5$)")
    a3.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2, fontsize=9)
    salvar(fig, "slide1_problem")


# 2. forward problem ----------------------------------------------------------------
def fig_direta():
    modelo, hist = P.carregar(CFG, DIR_RESULTADOS / "modelos" / "pinn_direta.pt")
    u_p = modelo.prever(x_g, t_g)
    e_l2 = solver.erro_l2_relativo(u_p, u_g)
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=SLIDE, layout="constrained")
    for ti, c in zip([0, 0.25, 0.5, 0.75, 1.0], plt.cm.viridis(np.linspace(0.1, 0.9, 5))):
        k = np.argmin(np.abs(t_g - ti))
        a1.plot(x_g, u_g[k], color=c, lw=4, alpha=0.4)
        a1.plot(x_g, u_p[k], color=c, lw=1.4, ls="--")
    a1.plot([], [], color="k", lw=4, alpha=0.4, label="reference"); a1.plot([], [], "k--", lw=1.4, label="PINN")
    a1.set_xlabel(r"$x$"); a1.set_ylabel(r"$u$"); a1.set_title("Profiles: PINN vs. reference"); a1.legend()
    im = a2.pcolormesh(x_g, t_g, np.abs(u_p - u_g), shading="auto", cmap="magma", rasterized=True)
    a2.set_xlabel(r"$x$"); a2.set_ylabel(r"$t$"); a2.grid(False)
    a2.set_title(fr"Absolute error (relative L$^2$ = {e_l2:.1e})")
    fig.colorbar(im, ax=a2)
    fim_adam = hist["passo"][hist["fase"] == "adam"].max()
    a3.semilogy(hist["passo"], hist["erro_l2"], color=plots.CORES["pinn"], lw=2)
    a3.axvline(fim_adam, color="k", lw=0.8, ls=":")
    a3.text(fim_adam * 0.97, 0.3, "Adam", ha="right"); a3.text(fim_adam * 1.03, 0.3, "L-BFGS")
    a3.set_xlabel("training step"); a3.set_title(r"L$^2$ error during training")
    salvar(fig, "slide2_forward")


# 3-5. inverse problem ----------------------------------------------------------------
inv = pd.DataFrame([json.loads(p.read_text()) for p in sorted((DIR_RESULTADOS / "inverso").glob("*.json"))])
cl0 = pd.read_csv(DIR_RESULTADOS / "04_classico_semente0.csv")
cl5 = pd.read_csv(DIR_RESULTADOS / "04_classico_sementes.csv")
cl_todas = pd.concat([cl0[cl0["nivel"] == 0.0][["estrategia", "nivel", "semente", "Pe", "dPe", "Da", "dDa"]], cl5],
                     ignore_index=True)
pares = inv.merge(cl5, on=["estrategia", "nivel", "semente"], suffixes=("_pinn", "_cl"))


def fig_inverso():
    fig, (a1, a2) = plt.subplots(1, 2, figsize=SLIDE, layout="constrained")
    grupos = [(e, nv) for nv in CFG.niveis_ruido for e in amostragem.ESTRATEGIAS]
    for ax, par, v in ((a1, "Pe", CFG.Pe), (a2, "Da", CFG.Da)):
        for i, (e, nv) in enumerate(grupos):
            p = inv[(inv["estrategia"] == e) & (inv["nivel"] == nv)][par].to_numpy()
            c = cl_todas[(cl_todas["estrategia"] == e) & (cl_todas["nivel"] == nv)][par].to_numpy()
            xp, xc = i + 0.17, i - 0.17
            ax.scatter(np.full(c.size, xc), c, marker="o", s=55, facecolors="none", edgecolors=COR[e], lw=1.6,
                       label="least squares" if i == 0 else None)
            ax.scatter(np.full(p.size, xp), p, marker="X", s=70, color=COR[e], edgecolors="k", lw=0.5,
                       label="PINN" if i == 0 else None)
            for xx, vals in ((xc, c), (xp, p)):
                ax.plot([xx - 0.12, xx + 0.12], [vals.mean()] * 2, color="k", lw=1.6)
        ax.axhline(v, color="k", lw=0.8, ls=":")
        ax.set_xticks(range(len(grupos)), [f"{CURTO[e]}\n{nv:.0%}" for e, nv in grupos])
        for k in (1.5, 3.5):
            ax.axvline(k, color="#D5D9DF", lw=1)
        ax.set_title(f"Recovered {par} (true = {v:g})")
    a1.set_yscale("log"); a1.set_yticks([90, 100, 150, 200, 250], ["90", "100", "150", "200", "250"])
    a1.yaxis.set_minor_formatter(plt.NullFormatter())
    leg = a1.legend(loc="upper left")
    for h in leg.legend_handles:
        h.set_edgecolor("k")
    fig.suptitle("Red: scattered points  •  blue: sensors  •  Pe axis in log scale", fontsize=11)
    salvar(fig, "slide3_inverse")


def fig_pinn_vs_classico():
    fig, (a1, a2) = plt.subplots(1, 2, figsize=SLIDE, layout="constrained")
    marcas = {0.01: "o", 0.05: "^"}
    for ax, par in ((a1, "Pe"), (a2, "Da")):
        for (e, nv), d in pares.groupby(["estrategia", "nivel"]):
            ax.scatter(d[f"{par}_cl"], d[f"{par}_pinn"], marker=marcas[nv], s=70, color=COR[e], edgecolors="k",
                       lw=0.5, label=f"{NOME[e]}, {nv:.0%}")
        lo = min(pares[f"{par}_cl"].min(), pares[f"{par}_pinn"].min()) * 0.97
        hi = max(pares[f"{par}_cl"].max(), pares[f"{par}_pinn"].max()) * 1.03
        ax.plot([lo, hi], [lo, hi], color="k", lw=1, ls="--")
        ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
        r = np.corrcoef(pares[f"{par}_cl"], pares[f"{par}_pinn"])[0, 1]
        ax.set_xlabel(f"{par}: least squares"); ax.set_ylabel(f"{par}: PINN")
        ax.set_title(f"{par}: correlation {r:.2f} over {len(pares)} realizations")
    a1.set_xscale("log"); a1.set_yscale("log")
    for eixo in (a1.xaxis, a1.yaxis):
        eixo.set_major_formatter(plt.ScalarFormatter()); eixo.set_minor_formatter(plt.NullFormatter())
    a1.set_xticks([100, 150, 200, 250]); a1.set_yticks([100, 150, 200, 250])
    a2.legend(fontsize=9, loc="upper left")
    salvar(fig, "slide4_pinn_vs_least_squares")


def fig_identificabilidade():
    pais = dict(np.load(DIR_RESULTADOS / "04_paisagem_custo.npz"))
    Pes, Das = pais["Pes"], pais["Das"]
    fig, eixos = plt.subplots(1, 3, figsize=SLIDE, layout="constrained", gridspec_kw={"width_ratios": [1, 1, 1.1]})
    for ax, e in zip(eixos[:2], amostragem.ESTRATEGIAS):
        Cm = pais[e]
        ax.contourf(Pes, Das, np.log10(Cm), levels=25, cmap="viridis_r")
        ax.contour(Pes, Das, np.log10(Cm), levels=[np.log10(Cm.min() * 2)], colors="w", linewidths=1.2)
        ax.set_xscale("log"); ax.set_xticks([50, 100, 200, 400], ["50", "100", "200", "400"])
        ax.xaxis.set_minor_formatter(plt.NullFormatter())
        ax.plot(CFG.Pe, CFG.Da, "*", color="w", ms=16, mec="k")
        ax.set_xlabel("Pe"); ax.set_title(f"Cost, {NOME[e]}, 5% noise"); ax.grid(False)
    eixos[0].set_ylabel("Da")
    ax = eixos[2]
    grupos = [(e, nv) for e in amostragem.ESTRATEGIAS for nv in CFG.niveis_ruido[1:]]
    for i, (e, nv) in enumerate(grupos):
        d = cl5[(cl5["estrategia"] == e) & (cl5["nivel"] == nv)]
        ax.scatter(np.full(len(d), i) + np.linspace(-0.15, 0.15, len(d)), d["Pe"], color=COR[e], s=45,
                   edgecolors="k", lw=0.5, label=NOME[e] if nv == CFG.niveis_ruido[1] else None)
    ax.legend(loc="upper left", fontsize=9)
    ax.axhline(CFG.Pe, color="k", lw=1)
    ax.set_xticks(range(len(grupos)), ["scat.\n1%", "scat.\n5%", "sens.\n1%", "sens.\n5%"])
    ax.set_ylabel("estimated Pe"); ax.set_title("Pe over 5 noise realizations")
    salvar(fig, "slide5_identifiability")


# 6. structure: profiles and ΔAIC -------------------------------------------------------
def fig_perfis_estruturas():
    t_ev = np.linspace(0, CFG.T, 201)
    perfis = {
        "−Da u  (n = 1)": solver.resolver(CFG.Pe, CFG.Da, 1, CFG.x0, CFG.T, 800, t_saida=t_ev),
        "−Da u²  (n = 2)": solver.resolver(CFG.Pe, CFG.Da, 2, CFG.x0, CFG.T, 800, t_saida=t_ev),
        "+r u(1−u)": solver.resolver(CFG.Pe, CFG.Da, 1, CFG.x0, CFG.T, 800, t_saida=t_ev, reacao="logistica"),
        "no reaction": solver.resolver(CFG.Pe, 0.0, 1, CFG.x0, CFG.T, 800, t_saida=t_ev),
    }
    cores = [plots.CORES["classico"], plots.CORES["pinn"], plots.CORES["dados"], plots.CORES["neutro"]]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.3), layout="constrained")
    for (rot, r), c in zip(perfis.items(), cores):
        a1.plot(r.x, r.u[-1], color=c, lw=2.2, label=rot)
    x = np.linspace(0, 1, 200)
    a1.plot(x, 1 - CFG.Da * x, "k--", lw=1, label=r"$1 - \mathrm{Da}\,x$")
    a1.plot(x, np.exp(-CFG.Da * x), "k:", lw=1.4, label=r"$e^{-\mathrm{Da}\,x}$")
    a1.set_xlabel(r"$x$"); a1.set_ylabel(r"$u$"); a1.set_title(r"Profiles at $t = 1$ (Pe = 100, Da = $r$ = 1)")
    a1.legend(fontsize=8.5)
    d1 = amostragem.carregar_conjunto(DIR_DADOS / amostragem.nome_arquivo("sensores", 0.0, 0))
    d2 = amostragem.carregar_conjunto(DIR_DADOS / "n2" / amostragem.nome_arquivo("sensores", 0.0, 0))
    a2.scatter(d1["u_limpo"], d2["u_limpo"], color=plots.CORES["dados"], edgecolors="k", lw=0.6, s=45)
    a2.plot([0, 1], [0, 1], "k--", lw=1)
    a2.set_xlabel(r"measured $u$, truth $n = 1$"); a2.set_ylabel(r"measured $u$, truth $n = 2$")
    a2.set_title("The same 20 sensors under both truths (no noise)")
    salvar(fig, "structure_profiles")


def fig_delta_aic():
    res = pd.read_csv(DIR_RESULTADOS / "06_selecao.csv")
    rot_modelo = {"M1": "−Da u", "M2": "−Da u²"}

    def dAIC(gr):
        verdade = gr.name[0]
        gr = gr.set_index("modelo")
        return gr.drop(index=verdade)["aic"].min() - gr.loc[verdade, "aic"]

    pc = (res.groupby(["verdade", "estrategia", "nivel", "semente"]).apply(dAIC, include_groups=False)
          .rename("dAIC").reset_index())
    fig, eixos = plt.subplots(1, 2, figsize=(12, 4.3), sharey=True, layout="constrained")
    for ax, verdade in zip(eixos, ("M1", "M2")):
        grupos = [(e, nv) for nv in CFG.niveis_ruido[1:] for e in amostragem.ESTRATEGIAS]
        for i, (e, nv) in enumerate(grupos):
            d = pc[(pc["verdade"] == verdade) & (pc["estrategia"] == e) & (pc["nivel"] == nv)]
            ax.scatter(np.full(len(d), i) + np.linspace(-0.15, 0.15, len(d)), d["dAIC"], color=COR[e], s=50,
                       edgecolors="k", lw=0.5, zorder=3, label=NOME[e] if nv == CFG.niveis_ruido[1] else None)
        ax.axhspan(-5, 2, color="#E6E9ED", lw=0, zorder=0)
        ax.axhline(10, color="k", lw=0.8, ls="--", zorder=1)
        ax.text(3.45, 9.3, "strong evidence (ΔAIC > 10) ↑", va="top", ha="right", fontsize=9)
        ax.text(-0.45, -4.5, "indistinguishable (ΔAIC < 2)", va="bottom", ha="left", fontsize=9)
        ax.set_xticks(range(len(grupos)), [f"{CURTO[e]}\n{nv:.0%}" for e, nv in grupos])
        ax.set_yscale("symlog", linthresh=10)
        ax.set_yticks([-5, 0, 5, 10, 20, 30, 50], ["−5", "0", "5", "10", "20", "30", "50"])
        ax.yaxis.set_minor_locator(plt.NullLocator())
        ax.set_ylim(-5, 60)
        ax.set_title(f"Truth {verdade} ({rot_modelo[verdade]})")
    eixos[0].set_ylabel("ΔAIC  (best rival − true model)")
    eixos[0].legend(loc="upper right", fontsize=9, framealpha=1)
    salvar(fig, "structure_delta_aic")


# 7. learned reaction order -------------------------------------------------------------------
def fig_trajetorias_ordem():
    dir_ord = DIR_RESULTADOS / "ordem"
    pinn = pd.DataFrame([json.loads(p.read_text()) for p in sorted(dir_ord.glob("*.json"))])
    fig, eixos = plt.subplots(1, 3, figsize=(14, 4), layout="constrained")
    estilos = {0.0: "-", 0.01: "--"}
    cores_v = {1: plots.CORES["classico"], 2: plots.CORES["pinn"]}
    for _, r in pinn.iterrows():
        _, h = P.carregar(CFG, dir_ord / f"{r['caso']}.pt", inverso=True)
        rot = f"truth n = {r['verdade_n']}, noise {r['nivel']:.0%}"
        for ax, chave in zip(eixos, ("n", "Pe", "Da")):
            ax.plot(h["passo"], h[chave], color=cores_v[r["verdade_n"]], ls=estilos[r["nivel"]], lw=1.4, label=rot)
    for ax, chave, refs in zip(eixos, ("n", "Pe", "Da"), ((1, 2), (CFG.Pe,), (CFG.Da,))):
        for v in refs:
            ax.axhline(v, color="k", lw=0.8, ls=":")
        ax.set_xlabel("training step"); ax.set_title(f"Trajectory of {chave}")
    eixos[0].legend(fontsize=8)
    salvar(fig, "order_trajectories")


if __name__ == "__main__":
    print("English figures:")
    for f in (fig_problema, fig_direta, fig_inverso, fig_pinn_vs_classico, fig_identificabilidade,
              fig_perfis_estruturas, fig_delta_aic, fig_trajetorias_ordem):
        f()
