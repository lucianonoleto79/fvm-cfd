# Instruções para o Claude Code neste repositório

## Escopo do projeto

Código para aplicações de **disciplinas de mecânica dos fluidos**: um **único solver 2D**
(`python/solver2d.py`, volumes finitos, incompressível, malha cartesiana uniforme
desencontrada) e casos 2D simples (`python/cavidade.py`, `python/cilindro.py`,
`python/lago_paranoa.py`). Não há 3D. Caso novo = script novo que monta o `Solver2D`
(malha + contornos + corpo/escalar) e faz o pós-processamento; não crie outro solver.
O código antigo está congelado em `legado/` (não editar, não testar); os resultados antigos
em `results/` não devem ser alterados.

## Fluxo obrigatório antes de qualquer simulação

Toda simulação nova (ou caso novo) segue estas etapas, **nesta ordem**, cada uma com
aprovação explícita do usuário antes de passar à seguinte:

### 1. Planejamento: geometria, domínio e condições de contorno
- Planeje a simulação e gere uma **imagem da geometria/domínio com as condições de contorno**
  indicadas (entrada, saída, paredes, simetria, corpos, dimensões principais).
  Os scripts dos casos geram `01_dominio.png` com `--apenas-dominio`.
- Mostre a imagem ao usuário junto com um resumo (equações, parâmetros como Re, domínio,
  condições de contorno, condições iniciais) e **aguarde a aprovação**. Não gere a malha antes.

### 2. Malha: sempre com o gerador `python/mesh2d.py`
- Gere a malha **sempre** com o gerador de malha do repositório, `python/mesh2d.py`. O
  `Solver2D` recebe a malha pronta (`structured_rect`, `uniform_rect`) e só aceita malha
  **cartesiana uniforme** (células quadradas); domínios irregulares usam a máscara `fluido`.
  Não crie malha com `linspace`/`meshgrid` dentro de um script; malha nova = função nova no
  `mesh2d.py`. Malhas não-estruturadas, O ou esticadas servem para estudar qualidade, mas não
  têm solver: avise o usuário antes de propor uma.
- Os scripts dos casos geram, com `--apenas-malha`, `02_malha.png`, `qualidade.png` e
  `malha.json` na pasta do caso (para malha avulsa: `python python/mesh2d.py ...`, em
  `results/malha_<nome>/`). Mostre ao usuário:
  - a **imagem da malha** (`02_malha.png` e `qualidade.png`);
  - a **saída do gerador**: número de **nós**, número de **elementos** (e de células ativas,
    se houver máscara) e as métricas de qualidade — **qualidade ortogonal** (mínimo, média e
    distribuição por faixa) e **dissimetria** (máximo, média e distribuição por faixa),
    classificadas pelas tabelas dos slides 16 e 17 da aula de malha.
- **Aguarde a aprovação da malha** antes de iniciar a simulação. Se houver células nas faixas
  "Ruim" ou "Inaceitável", aponte onde estão e proponha correção antes de pedir a aprovação.

### 3. Simulação
Só depois das duas aprovações acima inicie a simulação, em pasta nova de `results/`.
