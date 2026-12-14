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
tests/           testes do solver e da amostragem
notebooks/       01_gabarito: gabarito, convergência e dados sintéticos
                 02_pinn_direta: PINN sem dados vs. gabarito (erro L2 ~3e-4)
                 03_pinn_inversa: recupera Pe e Da de 20 medidas com ruído
                 04_inverso_classico: mesmo problema por mínimos quadrados, paisagem do custo, 5 realizações
                 05_resultados: síntese, tabela final e figuras em formato de slide (não treina nada)
dados/           dados gerados (.npz)
resultados/      pesos, tabelas e figuras
```

## Como rodar

### Com uv (recomendado)

```bash
uv sync                      # cria .venv/ e instala tudo (versões travadas em uv.lock)
uv run pytest -s             # testes do solver e da amostragem
uv run jupyter lab           # abre os notebooks
```

No VS Code, escolha como kernel o Python de `.venv/` na raiz do projeto.
Para adicionar uma biblioteca: `uv add nome-da-biblioteca` (atualiza `pyproject.toml` e `uv.lock`).

### Com pip

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m pytest tests -s
```

## Ordem dos notebooks

01 → 02 → 03 → 04 → 05. Dados, pesos treinados e resultados já estão no repositório,
então cada notebook roda sozinho; os que treinam (02 e 03) só carregam o que já existe.
Para treinar de novo, apague o arquivo correspondente em `resultados/modelos/` ou `resultados/inverso/`.
