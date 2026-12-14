"""Testes do solver. Rodar com:  python -m pytest tests  (ou  python tests/test_solver.py)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import CFG  # noqa: E402
from src.solver import (erro_l2_relativo, resolver, restringir,  # noqa: E402
                        solucao_exata_burgers)


def test_burgers_exata_segunda_ordem():
    """Da = 0: compara com a onda viajante exata e confere ordem ~2."""
    erros = []
    Ns = (200, 400, 800)
    for N in Ns:
        r = resolver(CFG.Pe, 0.0, 1, CFG.x0, CFG.T, N)
        X, Tt = np.meshgrid(r.x, r.t)
        erros.append(erro_l2_relativo(r.u, solucao_exata_burgers(X, Tt, CFG.Pe, CFG.x0)))
    ordens = np.log2(np.array(erros[:-1]) / np.array(erros[1:]))
    print("Da=0  erros:", ["%.2e" % e for e in erros], " ordens:", np.round(ordens, 2))
    assert erros[-1] < 1e-3
    assert np.all(ordens > 1.8)


def test_autoconvergencia_com_reacao():
    """Da > 0 (sem solução exata): compara com malha 4x mais fina."""
    ref = resolver(CFG.Pe, CFG.Da, CFG.n, CFG.x0, CFG.T, 3200)
    erros = []
    for N in (200, 400, 800):
        r = resolver(CFG.Pe, CFG.Da, CFG.n, CFG.x0, CFG.T, N)
        erros.append(erro_l2_relativo(r.u, restringir(ref, N)))
    ordens = np.log2(np.array(erros[:-1]) / np.array(erros[1:]))
    print("Da=%g erros:" % CFG.Da, ["%.2e" % e for e in erros], " ordens:", np.round(ordens, 2))
    assert erros[-1] < 1e-3


def test_limites_fisicos():
    """Princípio do máximo: 0 <= u <= 1."""
    r = resolver(CFG.Pe, CFG.Da, CFG.n, CFG.x0, CFG.T, CFG.N_gabarito)
    print("min u = %.2e, max u = %.6f" % (r.u.min(), r.u.max()))
    assert r.u.min() > -1e-6 and r.u.max() < 1 + 1e-6


if __name__ == "__main__":
    test_burgers_exata_segunda_ordem()
    test_autoconvergencia_com_reacao()
    test_limites_fisicos()
    print("OK")
