"""Testes da amostragem. Rodar com:  python -m pytest tests -s"""
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import CFG  # noqa: E402
from src.amostragem import (ESTRATEGIAS, carregar_conjunto, gerar_conjunto,  # noqa: E402
                            gerar_todos, interpolar, pontos, salvar_conjunto)
from src.solver import resolver, resolver_cfg  # noqa: E402

RES = resolver_cfg(CFG)


def test_pontos_no_dominio_e_quantidade():
    for e in ESTRATEGIAS:
        x, t = pontos(CFG, e)
        assert x.size == t.size == 20
        assert np.all((x > 0) & (x <= 1)) and np.all((t > 0) & (t <= CFG.T))


def test_espalhados_cobrem_o_dominio():
    """Hipercubo latino: cada faixa 1/n de x e de t recebe exatamente um ponto."""
    x, t = pontos(CFG, "espalhados")
    n = CFG.n_amostras
    assert np.array_equal(np.sort(np.floor((1 - x) * n)), np.arange(n))
    assert np.array_equal(np.sort(np.floor((CFG.T - t) / CFG.T * n)), np.arange(n))


def test_interpolacao_precisa():
    """Interpolar o gabarito ~ resolver diretamente nos instantes das amostras."""
    x, t = pontos(CFG, "espalhados")
    u_interp = interpolar(RES, x, t)
    ordem = np.argsort(t)
    direto = resolver(CFG.Pe, CFG.Da, CFG.n, CFG.x0, CFG.T, CFG.N_gabarito,
                      t_saida=t[ordem], eps=CFG.eps)
    # interpola só em x (malha fina) a solução calculada exatamente nos tempos
    u_dir = np.array([np.interp(xi, direto.x, direto.u[k]) for k, xi in enumerate(x[ordem])])
    erro = np.max(np.abs(u_interp[ordem] - u_dir))
    print("erro máx. da interpolação: %.1e" % erro)
    assert erro < 1e-3  # bem abaixo do menor ruído (0.01)


def test_ruido_reprodutivel_e_na_escala_certa():
    a = gerar_conjunto(RES, CFG, "espalhados", 0.05, semente_ruido=1)
    b = gerar_conjunto(RES, CFG, "espalhados", 0.05, semente_ruido=1)
    c = gerar_conjunto(RES, CFG, "espalhados", 0.05, semente_ruido=2)
    assert np.array_equal(a["u_obs"], b["u_obs"])
    assert np.array_equal(a["x"], c["x"])            # mesmos pontos...
    assert not np.array_equal(a["u_obs"], c["u_obs"])  # ...ruído diferente
    z = gerar_conjunto(RES, CFG, "sensores", 0.0, semente_ruido=0)
    assert np.array_equal(z["u_obs"], z["u_limpo"])


def test_salvar_e_carregar():
    conj = gerar_conjunto(RES, CFG, "sensores", 0.01, semente_ruido=3)
    with tempfile.TemporaryDirectory() as d:
        c2 = carregar_conjunto(salvar_conjunto(conj, d))
        assert c2["estrategia"] == "sensores" and c2["nivel"] == 0.01
        assert c2["semente_ruido"] == 3 and c2["Pe"] == CFG.Pe
        assert np.array_equal(c2["u_obs"], conj["u_obs"])
        n_arq = len(gerar_todos(RES, CFG, d))
        assert n_arq == len(ESTRATEGIAS) * len(CFG.niveis_ruido) * len(CFG.sementes)


if __name__ == "__main__":
    for nome, f in list(globals().items()):
        if nome.startswith("test_"):
            f()
    print("OK")
