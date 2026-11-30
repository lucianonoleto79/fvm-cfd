# Instruções para o Claude Code neste repositório

## Fluxo obrigatório antes de qualquer simulação

Toda simulação nova (ou caso novo de um solver existente) segue estas etapas, **nesta ordem**,
cada uma com aprovação explícita do usuário antes de passar à seguinte:

### 1. Planejamento: geometria, domínio e condições de contorno
- Planeje a simulação e gere uma **imagem da geometria/domínio com as condições de contorno**
  indicadas (entrada, saída, paredes, simetria, corpos, dimensões principais).
  Os solvers já produzem `01_dominio.png` antes de simular; use-a ou gere uma figura equivalente.
- Mostre a imagem ao usuário junto com um resumo (equações, parâmetros como Re, domínio,
  condições de contorno, condições iniciais) e **aguarde a aprovação**. Não gere a malha antes.

### 2. Malha: sempre com o gerador `python/mesh2d.py`
- Gere a malha **sempre** com o gerador de malha do repositório, `python/mesh2d.py`
  (estruturada: `estruturada`/`ogrid`; não-estruturada: `nao-estruturada`).
  Se o solver usa uma malha própria (ex.: `PolarGrid`, `CartesianGrid`), reproduza a mesma
  malha no `mesh2d.py` (`structured_rect`, `structured_tfi`, `structured_ogrid`, ou `Mesh2D` com
  os nós do solver) para obter a figura e as métricas.
- Mostre ao usuário:
  - a **imagem da malha** (`results/malha_<nome>/02_malha.png`) e a figura de qualidade
    (`qualidade.png`);
  - a **saída do gerador**: número de **nós**, número de **elementos** e as métricas de
    qualidade — **qualidade ortogonal** (mínimo, média e distribuição por faixa) e
    **dissimetria** (máximo, média e distribuição por faixa), classificadas pelas tabelas dos
    slides 16 e 17 da aula de malha.
- **Aguarde a aprovação da malha** antes de iniciar a simulação. Se houver células nas faixas
  "Ruim" ou "Inaceitável", aponte onde estão e proponha correção antes de pedir a aprovação.

### 3. Simulação
Só depois das duas aprovações acima inicie a simulação.
