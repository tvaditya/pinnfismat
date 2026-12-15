"""PINN para  u_t + u u_x = (1/Pe) u_xx - Da u^n  em [0,1] x [0,T].

Peças:
  - Rede:            MLP (x, t) -> u, tanh, entradas reescaladas para [-1, 1].
  - ParametrosFisicos: guarda log Pe e log Da. No problema direto ficam
                     congelados; no inverso viram parâmetros treináveis
                     (o log mantém Pe e Da positivos e equilibra as escalas).
  - PINN:            junta rede + parâmetros e calcula cada termo da perda.
  - treinar():       Adam e depois L-BFGS, registrando o histórico.

Tudo em float64: o L-BFGS e as derivadas segundas agradecem.
"""
import time
from dataclasses import dataclass, field

import numpy as np
import torch
from scipy.stats import qmc
from torch import nn

torch.set_default_dtype(torch.float64)


def fixar_sementes(s):
    np.random.seed(s)
    torch.manual_seed(s)


# --- rede ---------------------------------------------------------------------

class Rede(nn.Module):
    def __init__(self, camadas_ocultas=5, neuronios=50, T=1.0):
        super().__init__()
        self.T = T
        dims = [2] + [neuronios] * camadas_ocultas + [1]
        self.lineares = nn.ModuleList(nn.Linear(a, b) for a, b in zip(dims[:-1], dims[1:]))
        for L in self.lineares:
            nn.init.xavier_normal_(L.weight)
            nn.init.zeros_(L.bias)

    def forward(self, x, t):
        z = torch.cat([2.0 * x - 1.0, 2.0 * t / self.T - 1.0], dim=1)
        for L in self.lineares[:-1]:
            z = torch.tanh(L(z))
        return self.lineares[-1](z)


class ParametrosFisicos(nn.Module):
    """log Pe e log Da; com n_inicial, também a ordem da reação n (experimento D)."""
    def __init__(self, Pe, Da, treinaveis=False, n_inicial=None):
        super().__init__()
        self.log_Pe = nn.Parameter(torch.tensor(float(np.log(Pe))), requires_grad=treinaveis)
        self.log_Da = nn.Parameter(torch.tensor(float(np.log(Da))), requires_grad=treinaveis)
        if n_inicial is not None:
            self.n_ordem = nn.Parameter(torch.tensor(float(n_inicial)), requires_grad=True)

    @property
    def n_aprendido(self):
        return hasattr(self, "n_ordem")

    @property
    def Pe(self):
        return torch.exp(self.log_Pe)

    @property
    def Da(self):
        return torch.exp(self.log_Da)

    def valores(self):
        return float(self.Pe.detach()), float(self.Da.detach())


# --- pontos de treino -----------------------------------------------------------

@dataclass
class PontosTreino:
    x_f: torch.Tensor   # colocação
    t_f: torch.Tensor
    x_i: torch.Tensor   # condição inicial
    u_i: torch.Tensor
    t_b: torch.Tensor   # contorno (mesmos instantes em x=0 e x=1)
    x_d: torch.Tensor = None   # dados (opcional)
    t_d: torch.Tensor = None
    u_d: torch.Tensor = None


def _col(a):
    return torch.as_tensor(np.asarray(a, dtype=np.float64)).reshape(-1, 1)


def gerar_pontos(cfg, semente=0, dados=None):
    """Pontos de colocação, de condição inicial e de contorno.

    dados: dicionário com x, t, u_obs (saída de amostragem), ou None.
    """
    from .solver import condicao_inicial

    lhs = qmc.LatinHypercube(d=2, seed=semente).random(cfg.N_colocacao)
    rng = np.random.default_rng(semente)
    x_i = np.linspace(0.0, 1.0, cfg.N_inicial)
    t_b = rng.uniform(0.0, cfg.T, cfg.N_contorno)
    p = PontosTreino(
        x_f=_col(lhs[:, 0]), t_f=_col(lhs[:, 1] * cfg.T),
        x_i=_col(x_i), u_i=_col(condicao_inicial(x_i, cfg.x0, cfg.eps)),
        t_b=_col(t_b),
    )
    if dados is not None:
        p.x_d, p.t_d, p.u_d = _col(dados["x"]), _col(dados["t"]), _col(dados["u_obs"])
    return p


# --- PINN ---------------------------------------------------------------------------

def _grad(y, x):
    return torch.autograd.grad(y, x, grad_outputs=torch.ones_like(y), create_graph=True)[0]


class PINN(nn.Module):
    def __init__(self, cfg, Pe=None, Da=None, inverso=False, n_inicial=None):
        """n_inicial: se dado, a ordem da reação vira um parâmetro treinável (experimento D)."""
        super().__init__()
        self.cfg = cfg
        self.n = cfg.n
        self.rede = Rede(cfg.camadas_ocultas, cfg.neuronios, cfg.T)
        self.fis = ParametrosFisicos(Pe or cfg.Pe, Da or cfg.Da, treinaveis=inverso, n_inicial=n_inicial)

    def forward(self, x, t):
        return self.rede(x, t)

    def residuo(self, x, t):
        x = x.clone().requires_grad_(True)
        t = t.clone().requires_grad_(True)
        u = self.rede(x, t)
        u_t = _grad(u, t)
        u_x = _grad(u, x)
        u_xx = _grad(u_x, x)
        if self.fis.n_aprendido:
            # u^n com n contínuo: u >= 1e-8 evita a base negativa e o 0 * log 0 no gradiente em n
            reacao = torch.clamp(u, min=1e-8) ** self.fis.n_ordem
        else:
            reacao = u ** self.n
        return u_t + u * u_x - u_xx / self.fis.Pe + self.fis.Da * reacao

    def perdas(self, p):
        """Cada termo da perda, separado (dicionário de tensores escalares)."""
        L = {}
        L["edp"] = self.residuo(p.x_f, p.t_f).pow(2).mean()
        L["inicial"] = (self.rede(p.x_i, torch.zeros_like(p.x_i)) - p.u_i).pow(2).mean()

        zero, um = torch.zeros_like(p.t_b), torch.ones_like(p.t_b)
        L["dirichlet"] = (self.rede(zero, p.t_b) - 1.0).pow(2).mean()
        x1 = um.clone().requires_grad_(True)
        L["neumann"] = _grad(self.rede(x1, p.t_b), x1).pow(2).mean()

        u_f = self.rede(p.x_f, p.t_f)
        L["positividade"] = (torch.relu(-u_f).pow(2) + torch.relu(u_f - 1.0).pow(2)).mean()

        if p.x_d is not None:
            L["dados"] = (self.rede(p.x_d, p.t_d) - p.u_d).pow(2).mean()
        return L

    @torch.no_grad()
    def prever(self, x, t):
        """u em uma malha: x (Nx,), t (Nt,) em numpy -> array (Nt, Nx)."""
        X, Tt = np.meshgrid(x, t)
        u = self.rede(_col(X.ravel()), _col(Tt.ravel()))
        return u.numpy().reshape(Tt.shape)


# --- treino -----------------------------------------------------------------------------

PESOS_PADRAO = dict(edp=1.0, inicial=10.0, dirichlet=10.0, neumann=1.0,
                    positividade=1.0, dados=10.0)


@dataclass
class Historico:
    passo: list = field(default_factory=list)
    fase: list = field(default_factory=list)
    total: list = field(default_factory=list)
    termos: dict = field(default_factory=dict)
    Pe: list = field(default_factory=list)
    Da: list = field(default_factory=list)
    erro_l2: list = field(default_factory=list)
    n_ordem: list = field(default_factory=list)
    segundos: float = 0.0

    def registrar(self, passo, fase, total, L, fis, erro=np.nan):
        self.passo.append(passo)
        self.fase.append(fase)
        self.total.append(float(total.detach()))
        for k, v in L.items():
            self.termos.setdefault(k, []).append(float(v.detach()))
        Pe, Da = fis.valores()
        self.Pe.append(Pe)
        self.Da.append(Da)
        if fis.n_aprendido:
            self.n_ordem.append(float(fis.n_ordem.detach()))
        self.erro_l2.append(erro)

    def como_dict(self):
        d = dict(passo=np.array(self.passo), fase=np.array(self.fase),
                 total=np.array(self.total), Pe=np.array(self.Pe), Da=np.array(self.Da),
                 erro_l2=np.array(self.erro_l2), segundos=self.segundos)
        d.update({f"perda_{k}": np.array(v) for k, v in self.termos.items()})
        if self.n_ordem:
            d["n"] = np.array(self.n_ordem)
        return d


def treinar(pinn, pontos, pesos=None, passos_adam=None, lr=None, passos_lbfgs=None,
            registrar_cada=100, avaliar=None, verbose=True):
    """Adam e depois L-BFGS.

    avaliar: função opcional pinn -> erro L2 relativo contra o gabarito,
             chamada a cada registro (para acompanhar a convergência).
    """
    cfg = pinn.cfg
    pesos = {**PESOS_PADRAO, **(pesos or {})}
    passos_adam = cfg.passos_adam if passos_adam is None else passos_adam
    lr = cfg.lr_adam if lr is None else lr
    passos_lbfgs = cfg.passos_lbfgs if passos_lbfgs is None else passos_lbfgs
    hist = Historico()
    params = [q for q in pinn.parameters() if q.requires_grad]
    params_rede = [q for q in pinn.rede.parameters() if q.requires_grad]
    params_fis = [q for q in pinn.fis.parameters() if q.requires_grad]

    def perda_total():
        L = pinn.perdas(pontos)
        return sum(pesos[k] * v for k, v in L.items()), L

    def log(passo, fase, total, L):
        erro = avaliar(pinn) if avaliar else np.nan
        hist.registrar(passo, fase, total, L, pinn.fis, erro)
        if verbose and (passo % (10 * registrar_cada) == 0):
            Pe, Da = pinn.fis.valores()
            extra = f"  n {float(pinn.fis.n_ordem.detach()):.3f}" if pinn.fis.n_aprendido else ""
            print(f"[{fase:5s} {passo:6d}] perda {float(total.detach()):.3e}  "
                  f"edp {float(L['edp'].detach()):.2e}  erro L2 {erro:.2e}  Pe {Pe:7.2f}  Da {Da:.3f}{extra}")

    t0 = time.perf_counter()

    # fase 1: Adam, com taxa de aprendizado caindo 10x ao longo da fase
    # no inverso, log Pe e log Da têm taxa própria: precisam andar ~1 unidade de log
    grupos = [{"params": params_rede, "lr": lr}]
    if params_fis:
        grupos.append({"params": params_fis, "lr": getattr(cfg, "lr_fisicos", lr)})
    opt = torch.optim.Adam(grupos)
    sched = torch.optim.lr_scheduler.ExponentialLR(opt, gamma=0.1 ** (1.0 / max(passos_adam, 1)))
    for k in range(passos_adam):
        opt.zero_grad()
        total, L = perda_total()
        total.backward()
        opt.step()
        sched.step()
        if k % registrar_cada == 0:
            log(k, "adam", total, L)

    # fase 2: L-BFGS (cada "passo" do loop externo faz até 50 iterações internas)
    if passos_lbfgs > 0:
        opt = torch.optim.LBFGS(params, lr=1.0, max_iter=50, history_size=50,
                                tolerance_grad=1e-11, tolerance_change=1e-14,
                                line_search_fn="strong_wolfe")
        estado = {}

        def closure():
            opt.zero_grad()
            total, L = perda_total()
            total.backward()
            estado["total"], estado["L"] = total, L
            return total

        externos = max(1, passos_lbfgs // 50)
        for k in range(externos):
            opt.step(closure)
            passo = passos_adam + (k + 1) * 50
            if (k + 1) % max(1, registrar_cada // 50) == 0 or k == externos - 1:
                log(passo, "lbfgs", estado["total"], estado["L"])
            if not torch.isfinite(estado["total"]):
                break

    hist.segundos = time.perf_counter() - t0
    return hist


# --- arquivos -----------------------------------------------------------------------------

def salvar(pinn, hist, caminho):
    torch.save({"estado": pinn.state_dict(), "historico": hist.como_dict()}, caminho)


def carregar(cfg, caminho, inverso=False):
    pacote = torch.load(caminho, weights_only=False)
    n_ini = 1.0 if "fis.n_ordem" in pacote["estado"] else None
    pinn = PINN(cfg, inverso=inverso, n_inicial=n_ini)
    pinn.load_state_dict(pacote["estado"])
    return pinn, pacote["historico"]
