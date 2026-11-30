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
  (estruturada: `estruturada`/`ogrid`; não-estruturada: `nao-estruturada`). Os solvers 2D
  não geram malha: recebem a malha do gerador (`cavity_mesh`, `structured_ogrid`,
  `structured_cylinder_box`/`structured_axes`, `cylinder2d_mesh`, `lago_mesh`; tabela no
  README, seção "Malha única para todos os solvers 2D"). Não crie malha com `linspace`/
  `meshgrid` dentro de um solver; malha nova = função nova no `mesh2d.py`.
  Esses solvers só aceitam malha estruturada (arranjo desencontrado). Para malha
  não-estruturada não há solver: avise o usuário antes de propor uma.
- Exceções (o gerador é 2D, em Python): solver 3D (`fvm3d.py`, `pipe.py`) e versão web
  (`web/fvm.js`). Neles, mostre a figura `02_malha.png` e o número de células do próprio solver.
- Mostre ao usuário:
  - a **imagem da malha** (`02_malha.png` e `qualidade.png` na pasta do caso, gerados antes de
    simular; para malha avulsa, `results/malha_<nome>/`);
  - a **saída do gerador**: número de **nós**, número de **elementos** e as métricas de
    qualidade — **qualidade ortogonal** (mínimo, média e distribuição por faixa) e
    **dissimetria** (máximo, média e distribuição por faixa), classificadas pelas tabelas dos
    slides 16 e 17 da aula de malha.
- **Aguarde a aprovação da malha** antes de iniciar a simulação. Se houver células nas faixas
  "Ruim" ou "Inaceitável", aponte onde estão e proponha correção antes de pedir a aprovação.

### 3. Simulação
Só depois das duas aprovações acima inicie a simulação.
