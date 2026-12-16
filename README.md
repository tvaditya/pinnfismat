# pinnfismat

PINNs aplicadas a um modelo toy 1D de transporte reativo (tipo Burgers–Fisher), com dados sintéticos.

Equação adimensional:

$$u_t + u\,u_x = \frac{1}{\mathrm{Pe}}\,u_{xx} - \mathrm{Da}\,u^n,\qquad x\in[0,1],\ t\in[0,T]$$

com $u(x,0)=\tfrac12[1-\tanh((x-x_0)/\epsilon)]$, $u(0,t)=1$ e $u_x(1,t)=0$.

## Estrutura

```
config.py        parâmetros de todos os experimentos
src/solver.py    gabarito numérico (método das linhas, 2ª ordem)
src/amostragem.py  pontos esparsos + ruído, salvar/carregar .npz
src/plots.py     estilo único das figuras
src/pinn.py      rede, resíduo, perdas e treino (Adam + L-BFGS)
src/experimentos.py  rodadas do problema inverso (pula casos já feitos)
src/inverso_classico.py  mínimos quadrados com o solver (linha de base)
src/selecao_modelo.py    experimento C: modelos candidatos de reação, AIC/BIC
src/experimento_d.py     experimento D: ordem da reação n aprendida pela PINN
tests/           testes do solver e da amostragem
notebooks/       01_gabarito: gabarito, convergência e dados sintéticos
                 02_pinn_direta: PINN sem dados vs. gabarito (erro L2 ~3e-4)
                 03_pinn_inversa: recupera Pe e Da de 20 medidas com ruído
                 04_inverso_classico: mesmo problema por mínimos quadrados, paisagem do custo, 5 realizações
                 05_resultados: síntese, tabela final e figuras em formato de slide (não treina nada)
                 06_selecao_modelo: os dados distinguem a estrutura da reação? (experimento C)
                 07_ordem_reacao: a PINN aprende a ordem n da reação (experimento D)
                 08_ler_dados: carrega os dados sintéticos (observações e gabarito) em DataFrames
dados/           dados gerados (.npz)
resultados/      pesos, tabelas e figuras
```

## Instalação do zero (com uv)

O [uv](https://docs.astral.sh/uv/) cuida de tudo: baixa o Python certo se ele não estiver instalado,
cria o ambiente virtual e instala as versões exatas travadas em `uv.lock`. Não é preciso ter Python, conda nem pip antes.

### 1. Instalar o uv (uma vez por computador)

macOS ou Linux:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

No macOS também dá para usar o Homebrew: `brew install uv`.

Windows (PowerShell):

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

Feche e reabra o terminal, e confira com `uv --version`.

### 2. Baixar o projeto e criar o ambiente

```bash
git clone https://github.com/tvaditya/pinnfismat.git
cd pinnfismat
uv sync
```

O `uv sync` cria a pasta `.venv/` dentro do projeto e instala NumPy, SciPy, Matplotlib, pandas, PyTorch,
JupyterLab e pytest. A primeira vez demora alguns minutos, por causa do PyTorch.

### 3. Conferir e abrir

```bash
uv run pytest -s       # os testes do solver e da amostragem devem passar
uv run jupyter lab     # abre os notebooks no navegador
```

Com `uv run` na frente, o comando usa o ambiente do projeto sem precisar ativá-lo.
No VS Code, abra a pasta do projeto e escolha como kernel o Python de `.venv/`.

### Dúvidas comuns

* **Já existe um `.venv` antigo (de pip ou conda) na pasta?** Apague-o antes do `uv sync` (`rm -rf .venv`).
  Só pode haver um ambiente, senão o Jupyter ou o VS Code podem pegar o errado.
* **Ativou o conda (`(base)` no terminal)?** Não atrapalha o `uv run`, mas, se quiser evitar confusão, rode `conda deactivate` antes.
* **Atualizei o repositório (`git pull`) e mudaram as dependências?** Rode `uv sync` de novo.
* **Quero adicionar uma biblioteca:** `uv add nome-da-biblioteca` (atualiza `pyproject.toml` e `uv.lock`; faça commit dos dois).

### Sem uv (pip)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt jupyterlab
python -m pytest tests -s
```

## Ordem dos notebooks

01 → 02 → 03 → 04 → 05. Dados, pesos treinados e resultados já estão no repositório,
então cada notebook roda sozinho; os que treinam (02 e 03) só carregam o que já existe.
Para treinar de novo, apague o arquivo correspondente em `resultados/modelos/` ou `resultados/inverso/`.
