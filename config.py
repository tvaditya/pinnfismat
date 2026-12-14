"""Parâmetros do experimento, num lugar só.

Todos os notebooks importam daqui: nenhum número fica solto em notebook.
A equação, em variáveis adimensionais, é

    u_t + u u_x = (1/Pe) u_xx - Da u^n,   x em [0, 1], t em [0, T]
    u(x, 0) = 1/2 [1 - tanh((x - x0)/eps)]
    u(0, t) = 1             (fonte, Dirichlet)
    u_x(1, t) = 0           (saída, Neumann)
"""
from dataclasses import dataclass
from pathlib import Path

RAIZ = Path(__file__).resolve().parent
DIR_DADOS = RAIZ / "dados"
DIR_RESULTADOS = RAIZ / "resultados"


@dataclass(frozen=True)
class Config:
    # Física (valores "verdadeiros" que o problema inverso tentará recuperar)
    Pe: float = 100.0      # número de Péclet
    Da: float = 1.0        # número de Damköhler
    n: int = 1             # ordem da reação de precipitação
    x0: float = 0.2        # posição inicial da frente
    T: float = 1.0         # tempo final adimensional

    # Gabarito numérico
    N_gabarito: int = 800  # intervalos da malha espacial (h = 1/N)
    nt_saida: int = 201    # instantes salvos em [0, T]

    # Dados esparsos
    n_amostras: int = 20                            # estratégia "espalhados"
    sensores_x: tuple = (0.25, 0.40, 0.55, 0.70)    # estratégia "sensores":
    sensores_t: tuple = (0.2, 0.4, 0.6, 0.8, 1.0)   #   4 posições x 5 instantes = 20
    niveis_ruido: tuple = (0.0, 0.01, 0.05)         # desvio-padrão do ruído aditivo
    semente_pontos: int = 0                         # fixa ONDE se mede
    sementes: tuple = (0, 1, 2, 3, 4)               # variam o ruído (e, depois, a rede)

    # PINN: arquitetura
    camadas_ocultas: int = 5
    neuronios: int = 50

    # PINN: pontos de treino
    N_colocacao: int = 6000    # pontos onde se cobra a EDP (hipercubo latino)
    N_inicial: int = 400       # pontos em t = 0
    N_contorno: int = 200      # pontos em x = 0 e em x = 1 (cada)

    # PINN: otimização (Adam e depois L-BFGS)
    passos_adam: int = 6000
    lr_adam: float = 1e-3
    passos_lbfgs: int = 3000

    # Problema inverso: chute inicial (longe dos verdadeiros 100 e 1) e taxa própria
    Pe_inicial: float = 30.0
    Da_inicial: float = 0.3
    lr_fisicos: float = 5e-3   # Adam para log Pe e log Da (a rede usa lr_adam)

    @property
    def eps(self) -> float:
        """Espessura da frente inicial, compatível com a onda viajante: 4/Pe."""
        return 4.0 / self.Pe


CFG = Config()
