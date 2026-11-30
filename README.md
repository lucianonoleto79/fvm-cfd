# fvm-cfd — um solver de volumes finitos 2D para disciplinas de mecânica dos fluidos

[![testes](https://github.com/lucianonoleto79/fvm-cfd/actions/workflows/testes.yml/badge.svg)](https://github.com/lucianonoleto79/fvm-cfd/actions/workflows/testes.yml)
[![Abrir no Codespaces](https://github.com/codespaces/badge.svg)](https://codespaces.new/lucianonoleto79/fvm-cfd)

Um **único solver** de volumes finitos, curto e legível, para escoamentos **2D
incompressíveis** (`python/solver2d.py`). A malha é cartesiana uniforme desencontrada, gerada
pelo gerador de malha do repositório (`python/mesh2d.py`), e o método é o passo fracionário de
2ª ordem. Cada caso é um script pequeno que monta o solver (malha, condições de contorno, corpo
imerso ou escalar) e faz o pós-processamento:

| Caso (script) | O que mostra | Referência |
|---|---|---|
| Cavidade com tampa deslizante (`python/cavidade.py`), Re = 100, 400, 1000 | regime permanente, vórtice primário, perfis nas linhas centrais | Ghia, Ghia & Shin (1982) |
| Cilindro isotérmico (`python/cilindro.py`), Re = 100 | esteira de von Kármán: Cd, Cl, Strouhal, Cp na parede | Williamson (1996); Park et al. (1998); Henderson (1995) |
| Lago Paranoá (`python/lago_paranoa.py`), 7 e 365 dias | domínio irregular, vazões prescritas e transporte de um poluente (escalar) | caso `paranoa` do [Cordel](https://github.com/lucianonoleto79/cordel) |

O código anterior (solvers SIMPLEC, malha O, domínio retangular esticado, 3D e a versão web)
está congelado em [`legado/`](legado/); os resultados que ele gerou continuam em `results/`
(seção [Resultados anteriores](#resultados-anteriores-código-em-legado)).

## Estrutura

```
fvm-cfd/
├── python/
│   ├── solver2d.py      o solver único (Solver2D) e as condições de contorno
│   ├── mesh2d.py        gerador de malha 2D (estruturada / não-estruturada) + qualidade da malha
│   ├── cavidade.py      caso: cavidade com tampa deslizante (validação contra Ghia et al.)
│   ├── cilindro.py      caso: cilindro isotérmico, Re = 100 (Cd, Cl, St, Cp)
│   ├── lago_paranoa.py  caso: Lago Paranoá, poluente lançado pelo Riacho Fundo
│   ├── ghia.py          dados de referência de Ghia et al. (1982)
│   ├── monitor.py       resíduos no terminal + curva de convergência durante a simulação
│   ├── control.py       pausar / salvar parciais / interromper, checkpoints e --resume
│   ├── casefiles.py     pastas de caso e tabela automática de casos no README
│   └── dados/           contorno do Lago Paranoá (OpenStreetMap)
├── tests/               testes rápidos (pytest, ~30 s)
├── legado/              solvers antigos (congelados) e a versão JavaScript
├── results/             resultados (figuras, métricas, logs)
├── docs/                figuras de referência
├── .github/workflows/   testes a cada push, validação sob demanda, Pages (versão web antiga)
├── .devcontainer/       ambiente pronto para GitHub Codespaces
├── requirements.txt     numpy, scipy, matplotlib
└── requirements-dev.txt + pytest
```

## Fluxo de trabalho: domínio → malha → simulação

Toda simulação segue três etapas, cada uma conferida antes da seguinte (regra do projeto,
também em [`CLAUDE.md`](CLAUDE.md)):

```bash
python python/cilindro.py --apenas-dominio   # 1. 01_dominio.png: domínio e condições de contorno
python python/cilindro.py --apenas-malha     # 2. 02_malha.png, qualidade.png, malha.json (mesh2d)
python python/cilindro.py                    # 3. simulação
```

A etapa 2 imprime o número de **nós**, de **elementos** e as métricas de **qualidade ortogonal** e
**dissimetria** da malha (seção [Gerador de malha](#gerador-de-malha-2d-e-qualidade-da-malha)).

## O solver único (`python/solver2d.py`)

**Equações** (ρ = 1, ν constante):

```
div u = 0
∂u/∂t + div(u u) = −grad p + ν lap u   (+ força da fronteira imersa)
∂C/∂t + div(u C) = κ lap C             (escalar passivo opcional)
```

**Malha:** cartesiana **uniforme** (células quadradas de lado h), sempre do gerador
(`mesh2d.structured_rect`, `mesh2d.uniform_rect`), com arranjo desencontrado: p e C nos centros,
u nas faces verticais, v nas horizontais. Uma máscara `fluido` recorta domínios irregulares (o
lago); fora dela não há incógnitas.

**Método — passo fracionário (projeção incremental):**

1. preditor: convecção explícita (Adams–Bashforth 2, QUICK ou central) e difusão implícita
   (Crank–Nicolson; matrizes fatoradas uma vez com LU esparso), com o gradiente de p^n;
2. corpo imerso por **fração de volume** (Kajishima et al., 2001): u ← (1 − α) u, com α a fração
   sólida da célula de cada componente; a força no corpo é Σ α u*/Δt h²;
3. projeção: lap φ = div u*/Δt; u ← u* − Δt grad φ; p ← p + φ. A divergência fica na precisão de
   máquina (~10⁻¹⁵).

Regime permanente (cavidade): marcha no tempo até max|Δu|/Δt < tol.

**Condições de contorno** — um objeto por lado (`esquerda`, `direita`, `inferior`, `superior`):

| Classe | Significado |
|---|---|
| `Parede(ut=0)` | não deslizamento; `ut` = velocidade da parede (tampa móvel) |
| `Simetria()` | deslizamento livre: normal nula, ∂(tangencial)/∂n = 0 |
| `Entrada(un, ut=0, C=0)` | velocidade prescrita (un > 0 entrando) e escalar que entra |
| `Saida(Uc=1)` | saída convectiva ∂u/∂t + Uc ∂u/∂n = 0, com p = 0 |
| `Abertura(fu, fv, un, C)` | vazão prescrita em faces da borda da máscara (fozes, barragem) |

Exemplo completo — cavidade com tampa deslizante, Re = 100:

```python
from mesh2d import structured_rect
from solver2d import Solver2D, Parede

malha = structured_rect(0, 1, 0, 1, 64, 64)                  # malha do gerador
s = Solver2D(malha, nu=1 / 100, dt=0.5 / 64, tol=1e-6,
             contornos={'superior': Parede(ut=1.0)})         # demais lados: Parede()
s.run(100000)                                                # até o regime permanente
psi = s.stream_function()
```

Outros recursos: `corpo=Cilindro(R)`, `kappa=` (escalar), `rampa=f(t)` (partida suave),
`history_fn`/`callbacks` (grandezas monitoradas pelo caso), `get_state`/`set_state`
(checkpoints). Verificação em `tests/test_solver2d.py`: Poiseuille com erro de 2ª ordem e
dp/dx exato, divergência na precisão de máquina, cavidade contra Ghia, simetria do cilindro,
retomada exata, conservação do escalar no lago.

## Resultados

### Cavidade com tampa deslizante (Re = 100, 400, 1000)

Ghia, U., Ghia, K. N., Shin, C. T. *High-Re solutions for incompressible flow using the
Navier–Stokes equations and a multigrid method.* J. Comput. Phys. 48 (1982) 387–411.

Malha 128 × 128 (16 384 elementos, qualidade ortogonal 1, dissimetria 0), QUICK, Δt = 0,5 h/U,
marcha no tempo até max|Δu|/Δt < 10⁻⁶:

| Re   | ψ_min solver2d | ψ_min Ghia | Δψ | centro solver2d (x, y) | centro Ghia (x, y) | erro máx. u / v | t até o permanente |
|------|---------|----------|---------|------------------|------------------|-----------------|------|
| 100  | −0,10345 | −0,10342 | 0,03 % | (0,6152; 0,7375) | (0,6172; 0,7344) | 0,0050 / 0,0091 | 22 |
| 400  | −0,11361 | −0,11391 | 0,26 % | (0,5549; 0,6058) | (0,5547; 0,6055) | 0,0022 / 0,0047* | 50 |
| 1000 | −0,11794 | −0,11793 | 0,01 % | (0,5306; 0,5657) | (0,5313; 0,5625) | 0,0040 / 0,0115 | 110 |

Erros de u e v nos 17 pontos tabelados por Ghia. \* Sem o ponto de Re = 400, x = 0,9063, apontado
na literatura como erro tipográfico de Ghia. O solver único fica igual ou melhor que o SIMPLEC
antigo (0,05 / 0,42 / 0,56 %); as diferenças estão dentro da incerteza do próprio Ghia (soluções
espectrais de Botella & Peyret, 1998, dão ψ_min = −0,11894 em Re = 1000).

<p align="center">
  <img src="results/solver2d_cavidade_Re1000_N128/04_resultados.png" width="700" alt="Cavidade Re = 1000 — solver único">
</p>


### Cilindro isotérmico, Re = 100

Cilindro D = 1 na origem, domínio [−6, 16] × [−7, 7] D (bloqueio D/H = 7 %), malha uniforme do
gerador com h = D/25 (550 × 350 = 192 500 elementos, qualidade ortogonal 1, dissimetria 0);
cilindro por fração de volume; entrada u = 1, saída convectiva, simetria em cima e embaixo;
partida impulsiva com pequena perturbação em v; QUICK, Δt = 0,01; t = 200 (20 000 passos,
1,7 h); médias em t ≥ 100 (17 ciclos).

| | solver único (h = D/25) | solver antigo, mesma malha (`cylinder2d.py`) | malha O antiga (256 × 256) | literatura |
|---|---:|---:|---:|---:|
| Cd médio | 1,446 | 1,451 | 1,334 | 1,33–1,35 |
| Cl′ RMS | 0,257 | 0,258 | 0,23 | 0,23–0,25 |
| St | 0,1750 | 0,1749 | 0,1643 | 0,164–0,167 |
| Cp no ponto de estagnação | 1,221 | 1,218 | | ≈ 1,1–1,2 |
| Cp mínimo (ângulo) | −1,236 (84°) | −1,226 (84°) | | |
| Cp na base | −0,727 | | | ≈ −0,7 |

Literatura: Williamson (1996), Park et al. (1998), Henderson (1995). O solver único reproduz
o resultado do solver antigo de mesma formulação (diferenças < 0,5 %). Cd e St ficam 7–8 % acima
da literatura e da malha O pelos mesmos motivos já vistos antes: bloqueio de 7 % do domínio
e parede de 1ª ordem da fronteira imersa em malha uniforme (o círculo entra por frações de
célula). Para uma aula, `python python/cilindro.py --h 0.08 --tmax 100` mostra a mesma esteira
em ~5 min.

Na curva de convergência, os resíduos max|Δu|/Δt não caem a zero: o escoamento é periódico
(não há regime permanente); max|div u| fica em ~10⁻¹⁴ em todos os passos.

<p align="center">
  <img src="results/solver2d_cilindro_Re100_h0.04/04_resultados.png" width="800" alt="Cilindro Re = 100 — solver único">
</p>
<p align="center">
  <img src="results/solver2d_cilindro_Re100_h0.04/03_convergencia.png" width="560" alt="Convergência do cilindro: resíduos, Cd e Cl">
</p>


### Lago Paranoá — dispersão de um poluente (caso do Cordel, ilustrativo)

O caso `paranoa` do [Cordel](https://github.com/lucianonoleto79/cordel) (`casos/paranoa.py`):
Navier–Stokes 2D no plano horizontal (profundidade uniforme H = 12 m) + advecção-difusão de C/C0,
no contorno do OpenStreetMap (`python/dados/paranoa_contorno.json`, © OpenStreetMap
contributors, ODbL). Malha uniforme de 80 m do gerador (170 × 191; 5 947 células no lago, pela
máscara `fluido`); cinco fozes e a barragem como `Abertura` (8,5 m³/s, rampa de 1 dia);
ν = κ = 0,1 m²/s; C/C0 = 1 na foz do Riacho Fundo; convecção central, Δt = 1 800 s; escalar com
limitador TVD de van Leer.

| | 7 dias (336 passos, ~3 s) | 365 dias (17 520 passos, ~3 min) |
|---|---|---|
| C/C0 média no lago | 0,0056 | 0,1758 |
| braço do Riacho Fundo | 0,0020 | 1,000 |
| Braço Sul / corpo central / barragem / Braço Norte | 0 / 0 / 0 / 0 | 0,220 / 0,128 / 0,024 / 0 |
| vazão na barragem | 8,50 m³/s | 8,50 m³/s |
| massa do poluente (lago + saída − entrada)/entrada | −1×10⁻¹⁶ | 7×10⁻¹⁵ |

Os valores coincidem com os do solver antigo (`results/paranoa_*_h80`) e com o Cordel. A
comparação de 1 ano com o Cordel e com o modelo de água rasa
([paranoa_agua_rasa](https://github.com/lucianonoleto79/paranoa_agua_rasa)) está em
[`results/estudo_comparacao_paranoa_365d/`](results/estudo_comparacao_paranoa_365d/); o enunciado
do trabalho de disciplina, em `trabalho/enunciado.pdf` do
[Cordel](https://github.com/lucianonoleto79/cordel/blob/main/trabalho/enunciado.pdf).
**Parâmetros ilustrativos, não calibrados.**

<p align="center">
  <img src="results/solver2d_paranoa_7d_h80/04_resultados.png" width="900" alt="Poluente no Lago Paranoá — solver único, 7 dias">
</p>


## Organização dos resultados

Cada caso tem sua pasta em `results/` (mude com `--out`), sempre com os mesmos nomes. Os casos
do solver único começam com `solver2d_`:

```
results/<caso>/
├── 01_dominio.png        domínio e condições de contorno               (--apenas-dominio)
├── 02_malha.png          malha                                          (--apenas-malha)
├── malha.json            nós, elementos, qualidade ortogonal e dissimetria (mesh2d)
├── qualidade.png         malha colorida pelas métricas + distribuição por faixa
├── 03_convergencia.png   resíduos a cada iteração (+ Cd, Cl ou sondas), durante a simulação
├── 04_resultados.png     resultados e comparação com a referência
├── resultados.json       métricas
├── simulacao.log         saída do terminal (uma linha por iteração)
├── campos.npz            campos finais           (não versionado)
└── parcial.npz           checkpoint p/ --resume  (não versionado)
results/estudo_<nome>/    resumos de estudos com vários casos
```

### Casos simulados

Tabela mantida automaticamente: cada script, ao terminar (ou interromper) um caso em
`results/`, regenera esta lista a partir de todas as pastas de caso
(`python python/casefiles.py` faz o mesmo à mão).

<!-- casos:inicio (tabela gerada por python/casefiles.py; não edite à mão) -->
_28 casos em `results/`, atualizado em 2026-11-30 13:05._

| caso | tipo | malha | resultados principais | situação | tempo | data | figuras |
|---|---|---|---|---|---:|---|---|
| [`cavidade_Re1000_N128`](results/cavidade_Re1000_N128/) | Cavidade, Re = 1000 | 128 × 128 | ψ_min = −0,11727 (Ghia −0,11793, erro 0,56 %); 1570 iterações | convergiu | 4 min | — | [domínio](results/cavidade_Re1000_N128/01_dominio.png) · [malha](results/cavidade_Re1000_N128/02_malha.png) · [convergência](results/cavidade_Re1000_N128/03_convergencia.png) · [resultados](results/cavidade_Re1000_N128/04_resultados.png) |
| [`cavidade_Re100_N128`](results/cavidade_Re100_N128/) | Cavidade, Re = 100 | 128 × 128 | ψ_min = −0,10337 (Ghia −0,10342, erro 0,05 %); 2048 iterações | convergiu | 6 min | — | [domínio](results/cavidade_Re100_N128/01_dominio.png) · [malha](results/cavidade_Re100_N128/02_malha.png) · [convergência](results/cavidade_Re100_N128/03_convergencia.png) · [resultados](results/cavidade_Re100_N128/04_resultados.png) |
| [`cavidade_Re400_N128`](results/cavidade_Re400_N128/) | Cavidade, Re = 400 | 128 × 128 | ψ_min = −0,11343 (Ghia −0,11391, erro 0,42 %); 1583 iterações | convergiu | 4 min | — | [domínio](results/cavidade_Re400_N128/01_dominio.png) · [malha](results/cavidade_Re400_N128/02_malha.png) · [convergência](results/cavidade_Re400_N128/03_convergencia.png) · [resultados](results/cavidade_Re400_N128/04_resultados.png) |
| [`cilindro_mac_Re100_h0.04`](results/cilindro_mac_Re100_h0.04/) | Cilindro, malha uniforme + fronteira imersa, Re = 100, [-6, 16] × [-7, 7] D | 550 × 350, h = D/25 (192.500 volumes) | Cd = 1,4507, Cl' RMS = 0,2584, St = 0,1749, Lw/D = 1,63 | concluído | 1,8 h | 2026-11-27 17:12 | [resultados](results/cilindro_mac_Re100_h0.04/04_resultados.png) |
| [`cilindro_mac_Re100_h0.05`](results/cilindro_mac_Re100_h0.05/) | Cilindro, malha uniforme + fronteira imersa, Re = 100, [-6, 16] × [-7, 7] D | 440 × 280, h = D/20 (123.200 volumes) | Cd = 1,3982, Cl' RMS = 0,2221, St = 0,1762, Lw/D = 1,25 | concluído | 32 min | 2026-11-27 17:12 | [resultados](results/cilindro_mac_Re100_h0.05/04_resultados.png) |
| [`cilindro_mac_Re100_h0.08`](results/cilindro_mac_Re100_h0.08/) | Cilindro, malha uniforme + fronteira imersa, Re = 100, [-6, 16] × [-7, 7] D | 275 × 175, h = D/12.5 (48.125 volumes) | Cd = 1,4557, Cl' RMS = 0,2441, St = 0,1725, Lw/D = 1,72 | concluído | 5 min | 2026-11-27 17:12 | [resultados](results/cilindro_mac_Re100_h0.08/04_resultados.png) |
| [`cilindro_mac_Re40_h0.04`](results/cilindro_mac_Re40_h0.04/) | Cilindro, malha uniforme + fronteira imersa, Re = 40, [-6, 16] × [-7, 7] D | 550 × 350, h = D/25 (192.500 volumes) | Cd = 1,6949, Cl' RMS = 0,0003, St = —, Lw/D = 2,24 | concluído | 81 min | 2026-11-27 17:12 | [resultados](results/cilindro_mac_Re40_h0.04/04_resultados.png) |
| [`cilindro_O_Re100_NT128_R10`](results/cilindro_O_Re100_NT128_R10/) | Cilindro, malha O, Re = 100, R_ext = 10 D | 88 × 128 (11.264 volumes) | Cd = 1,3744, Cl = ±0,3450, St = 0,1660 (12 ciclos) | concluído | 3 min | — | [domínio](results/cilindro_O_Re100_NT128_R10/01_dominio.png) · [malha](results/cilindro_O_Re100_NT128_R10/02_malha.png) · [convergência](results/cilindro_O_Re100_NT128_R10/03_convergencia.png) · [resultados](results/cilindro_O_Re100_NT128_R10/04_resultados.png) |
| [`cilindro_O_Re100_NT128_R20`](results/cilindro_O_Re100_NT128_R20/) | Cilindro, malha O, Re = 100, R_ext = 20 D | 108 × 128 (13.824 volumes) | Cd = 1,3506, Cl = ±0,3269, St = 0,1646 (11 ciclos) | concluído | 4 min | — | [domínio](results/cilindro_O_Re100_NT128_R20/01_dominio.png) · [malha](results/cilindro_O_Re100_NT128_R20/02_malha.png) · [convergência](results/cilindro_O_Re100_NT128_R20/03_convergencia.png) · [resultados](results/cilindro_O_Re100_NT128_R20/04_resultados.png) |
| [`cilindro_O_Re100_NT128_R40`](results/cilindro_O_Re100_NT128_R40/) | Cilindro, malha O, Re = 100, R_ext = 40 D | 128 × 128 (16.384 volumes) | Cd = 1,3385, Cl = ±0,3226, St = 0,1637 (11 ciclos) | concluído | 17 min | 2026-11-27 17:28 | [domínio](results/cilindro_O_Re100_NT128_R40/01_dominio.png) · [malha](results/cilindro_O_Re100_NT128_R40/02_malha.png) · [convergência](results/cilindro_O_Re100_NT128_R40/03_convergencia.png) · [resultados](results/cilindro_O_Re100_NT128_R40/04_resultados.png) |
| [`cilindro_O_Re100_NT128_R80`](results/cilindro_O_Re100_NT128_R80/) | Cilindro, malha O, Re = 100, R_ext = 80 D | 148 × 128 (18.944 volumes) | Cd = 1,3345, Cl = ±0,3206, St = 0,1634 (11 ciclos) | concluído | 5 min | — | [domínio](results/cilindro_O_Re100_NT128_R80/01_dominio.png) · [malha](results/cilindro_O_Re100_NT128_R80/02_malha.png) · [convergência](results/cilindro_O_Re100_NT128_R80/03_convergencia.png) · [resultados](results/cilindro_O_Re100_NT128_R80/04_resultados.png) |
| [`cilindro_O_Re100_NT192_R40`](results/cilindro_O_Re100_NT192_R40/) | Cilindro, malha O, Re = 100, R_ext = 40 D | 192 × 192 (36.864 volumes) | Cd = 1,3353, Cl = ±0,3234, St = 0,1641 (11 ciclos) | concluído | 24 min | — | [domínio](results/cilindro_O_Re100_NT192_R40/01_dominio.png) · [malha](results/cilindro_O_Re100_NT192_R40/02_malha.png) · [convergência](results/cilindro_O_Re100_NT192_R40/03_convergencia.png) · [resultados](results/cilindro_O_Re100_NT192_R40/04_resultados.png) |
| [`cilindro_O_Re100_NT256_R40`](results/cilindro_O_Re100_NT256_R40/) | Cilindro, malha O, Re = 100, R_ext = 40 D | 256 × 256 (65.536 volumes) | Cd = 1,3336, Cl = ±0,3234, St = 0,1643 (11 ciclos) | concluído | 63 min | — | [domínio](results/cilindro_O_Re100_NT256_R40/01_dominio.png) · [malha](results/cilindro_O_Re100_NT256_R40/02_malha.png) · [convergência](results/cilindro_O_Re100_NT256_R40/03_convergencia.png) · [resultados](results/cilindro_O_Re100_NT256_R40/04_resultados.png) |
| [`cilindro_ret_Re100_G_h0.025`](results/cilindro_ret_Re100_G_h0.025/) | Cilindro, retangular G, Re = 100, [−40, 80] × [±40] D | 447 × 308, h = D/40 (137.676 volumes) | Cd = 1,3009, Cl = ±0,3106, St = 0,1657 (12 ciclos) | concluído | 76 min | — | [domínio](results/cilindro_ret_Re100_G_h0.025/01_dominio.png) · [malha](results/cilindro_ret_Re100_G_h0.025/02_malha.png) · [convergência](results/cilindro_ret_Re100_G_h0.025/03_convergencia.png) · [resultados](results/cilindro_ret_Re100_G_h0.025/04_resultados.png) |
| [`cilindro_ret_Re100_M_h0.025`](results/cilindro_ret_Re100_M_h0.025/) | Cilindro, retangular M, Re = 100, [−20, 40] × [±20] D | 387 × 268, h = D/40 (103.716 volumes) | Cd = 1,3168, Cl = ±0,3167, St = 0,1671 (12 ciclos) | concluído | 55 min | — | [domínio](results/cilindro_ret_Re100_M_h0.025/01_dominio.png) · [malha](results/cilindro_ret_Re100_M_h0.025/02_malha.png) · [convergência](results/cilindro_ret_Re100_M_h0.025/03_convergencia.png) · [resultados](results/cilindro_ret_Re100_M_h0.025/04_resultados.png) |
| [`cilindro_ret_Re100_M_h0.03333`](results/cilindro_ret_Re100_M_h0.03333/) | Cilindro, retangular M, Re = 100, [−20, 40] × [±20] D | 341 × 226, h = D/30 (77.066 volumes) | Cd = 1,2863, Cl = ±0,3020, St = 0,1679 (12 ciclos) | concluído | 29 min | — | [domínio](results/cilindro_ret_Re100_M_h0.03333/01_dominio.png) · [malha](results/cilindro_ret_Re100_M_h0.03333/02_malha.png) · [convergência](results/cilindro_ret_Re100_M_h0.03333/03_convergencia.png) · [resultados](results/cilindro_ret_Re100_M_h0.03333/04_resultados.png) |
| [`cilindro_ret_Re100_P_h0.025`](results/cilindro_ret_Re100_P_h0.025/) | Cilindro, retangular P, Re = 100, [−10, 20] × [±10] D | 347 × 236, h = D/40 (81.892 volumes) | Cd = 1,3536, Cl = ±0,3257, St = 0,1706 (12 ciclos) | concluído | 41 min | — | [domínio](results/cilindro_ret_Re100_P_h0.025/01_dominio.png) · [malha](results/cilindro_ret_Re100_P_h0.025/02_malha.png) · [convergência](results/cilindro_ret_Re100_P_h0.025/03_convergencia.png) · [resultados](results/cilindro_ret_Re100_P_h0.025/04_resultados.png) |
| [`paranoa_365d_h80`](results/paranoa_365d_h80/) | Lago Paranoá: poluente (escalar), 365 dias (ilustrativo) | 170 × 191, h = 80 m (5.947 no lago) | C/C0 média = 0,1758; sonda do braço do Riacho Fundo 1,0000; Q na barragem 8,50 m³/s; massa fecha a -2e-16 | concluído | 3 min | 2026-11-25 18:03 | [domínio](results/paranoa_365d_h80/01_dominio.png) · [malha](results/paranoa_365d_h80/02_malha.png) · [convergência](results/paranoa_365d_h80/03_convergencia.png) · [resultados](results/paranoa_365d_h80/04_resultados.png) |
| [`paranoa_7d_h80`](results/paranoa_7d_h80/) | Lago Paranoá: poluente (escalar), 7 dias (ilustrativo) | 170 × 191, h = 80 m (5.947 no lago) | C/C0 média = 0,0056; sonda do braço do Riacho Fundo 0,0020; Q na barragem 8,50 m³/s; massa fecha a -4e-16 | concluído | 3 s | 2026-11-25 13:10 | [domínio](results/paranoa_7d_h80/01_dominio.png) · [malha](results/paranoa_7d_h80/02_malha.png) · [convergência](results/paranoa_7d_h80/03_convergencia.png) · [resultados](results/paranoa_7d_h80/04_resultados.png) |
| [`solver2d_cavidade_Re1000_N128`](results/solver2d_cavidade_Re1000_N128/) | Cavidade, Re = 1000 (solver único) | 128 × 128 | ψ_min = −0,11794 (Ghia −0,11793, erro −0,01 %); 28240 passos até t = 110,3 | convergiu | 10 min | 2026-11-30 11:37 | [domínio](results/solver2d_cavidade_Re1000_N128/01_dominio.png) · [malha](results/solver2d_cavidade_Re1000_N128/02_malha.png) · [convergência](results/solver2d_cavidade_Re1000_N128/03_convergencia.png) · [resultados](results/solver2d_cavidade_Re1000_N128/04_resultados.png) |
| [`solver2d_cavidade_Re100_N128`](results/solver2d_cavidade_Re100_N128/) | Cavidade, Re = 100 (solver único) | 128 × 128 | ψ_min = −0,10345 (Ghia −0,10342, erro −0,03 %); 5652 passos até t = 22,1 | convergiu | 2 min | 2026-11-30 11:06 | [domínio](results/solver2d_cavidade_Re100_N128/01_dominio.png) · [malha](results/solver2d_cavidade_Re100_N128/02_malha.png) · [convergência](results/solver2d_cavidade_Re100_N128/03_convergencia.png) · [resultados](results/solver2d_cavidade_Re100_N128/04_resultados.png) |
| [`solver2d_cavidade_Re400_N128`](results/solver2d_cavidade_Re400_N128/) | Cavidade, Re = 400 (solver único) | 128 × 128 | ψ_min = −0,11361 (Ghia −0,11391, erro 0,26 %); 12823 passos até t = 50,1 | convergiu | 5 min | 2026-11-30 11:11 | [domínio](results/solver2d_cavidade_Re400_N128/01_dominio.png) · [malha](results/solver2d_cavidade_Re400_N128/02_malha.png) · [convergência](results/solver2d_cavidade_Re400_N128/03_convergencia.png) · [resultados](results/solver2d_cavidade_Re400_N128/04_resultados.png) |
| [`solver2d_cilindro_Re100_h0.04`](results/solver2d_cilindro_Re100_h0.04/) | Cilindro isotérmico, Re = 100, [-6, 16] × [-7, 7] D (solver único) | 550 × 350, h = D/25 (192.500 volumes) | Cd = 1,4455, Cl' RMS = 0,2575, St = 0,1750 (17 ciclos) | concluído | 1,7 h | 2026-11-30 13:04 | [domínio](results/solver2d_cilindro_Re100_h0.04/01_dominio.png) · [malha](results/solver2d_cilindro_Re100_h0.04/02_malha.png) · [convergência](results/solver2d_cilindro_Re100_h0.04/03_convergencia.png) · [resultados](results/solver2d_cilindro_Re100_h0.04/04_resultados.png) |
| [`solver2d_paranoa_365d_h80`](results/solver2d_paranoa_365d_h80/) | Lago Paranoá: poluente (escalar), 365 dias (ilustrativo) (solver único) | 170 × 191, h = 80 m (5.947 no lago) | C/C0 média = 0,1758; sonda do braço do Riacho Fundo 1,0000; Q na barragem 8,50 m³/s; massa fecha a 7e-15 | concluído | 4 min | 2026-11-30 11:26 | [domínio](results/solver2d_paranoa_365d_h80/01_dominio.png) · [malha](results/solver2d_paranoa_365d_h80/02_malha.png) · [convergência](results/solver2d_paranoa_365d_h80/03_convergencia.png) · [resultados](results/solver2d_paranoa_365d_h80/04_resultados.png) |
| [`solver2d_paranoa_7d_h80`](results/solver2d_paranoa_7d_h80/) | Lago Paranoá: poluente (escalar), 7 dias (ilustrativo) (solver único) | 170 × 191, h = 80 m (5.947 no lago) | C/C0 média = 0,0056; sonda do braço do Riacho Fundo 0,0020; Q na barragem 8,50 m³/s; massa fecha a -1e-16 | concluído | 6 s | 2026-11-30 11:21 | [domínio](results/solver2d_paranoa_7d_h80/01_dominio.png) · [malha](results/solver2d_paranoa_7d_h80/02_malha.png) · [convergência](results/solver2d_paranoa_7d_h80/03_convergencia.png) · [resultados](results/solver2d_paranoa_7d_h80/04_resultados.png) |
| [`tubo_Re100_n11`](results/tubo_Re100_n11/) | Tubo 3D, Re = 100 | 11 células no D (33.800 volumes) | f·Re = 63,16 (erro −1,32 %); L/D = 6,15 (Durst 5,77) | convergiu | 11 s | — | [domínio](results/tubo_Re100_n11/01_dominio.png) · [malha](results/tubo_Re100_n11/02_malha.png) · [convergência](results/tubo_Re100_n11/03_convergencia.png) · [resultados](results/tubo_Re100_n11/04_resultados.png) |
| [`tubo_Re100_n15`](results/tubo_Re100_n15/) | Tubo 3D, Re = 100 | 15 células no D (57.800 volumes) | f·Re = 63,52 (erro −0,74 %); L/D = 5,97 (Durst 5,77) | convergiu | 25 s | — | [domínio](results/tubo_Re100_n15/01_dominio.png) · [malha](results/tubo_Re100_n15/02_malha.png) · [convergência](results/tubo_Re100_n15/03_convergencia.png) · [resultados](results/tubo_Re100_n15/04_resultados.png) |
| [`tubo_Re100_n21`](results/tubo_Re100_n21/) | Tubo 3D, Re = 100 | 21 células no D (105.800 volumes) | f·Re = 63,80 (erro −0,32 %); L/D = 5,88 (Durst 5,77) | convergiu | 1 min | — | [domínio](results/tubo_Re100_n21/01_dominio.png) · [malha](results/tubo_Re100_n21/02_malha.png) · [convergência](results/tubo_Re100_n21/03_convergencia.png) · [resultados](results/tubo_Re100_n21/04_resultados.png) |
<!-- casos:fim -->

As figuras, métricas e logs de `results/` são versionados no git; os campos (`.npz`) não —
regenere-os rodando os scripts.

## Como rodar

```bash
pip install -r requirements-dev.txt
pytest                                               # testes rápidos (~30 s)
python python/cavidade.py                            # Re = 100, 400, 1000 em 128 x 128 (~15 min)
python python/cavidade.py --Re 100 --N 64            # um caso, outra malha
python python/cilindro.py                            # Re = 100, h = D/25, t = 200 (~1,5–2 h)
python python/cilindro.py --h 0.08 --tmax 100        # versão rápida para aula (~5 min)
python python/lago_paranoa.py --dias 7               # 1 semana (segundos)
python python/lago_paranoa.py --dias 365             # 1 ano (~3 min)
python python/mesh2d.py nao-estruturada --h 0.1      # gerador de malha + qualidade (segundos)
```

**Na nuvem:** no **GitHub Codespaces** (botão **Code → Codespaces**) as dependências se
instalam sozinhas. Em **Actions → validacao → Run workflow** a cavidade e o lago rodam
nos runners do GitHub, e os resultados ficam em **Artifacts**. Os testes rodam a cada push.

### Monitor de convergência

O terminal mostra **uma linha por iteração** (`--report N` muda para a cada N) com os resíduos
max|Δu|/Δt, max|Δv|/Δt e max|div u| — e, nos casos transientes, as grandezas do caso (Cd e Cl
no cilindro; concentração e massa no lago). A curva `03_convergencia.png` é regravada a cada
poucos segundos com um ponto por iteração: resíduos em escala log e, abaixo, as grandezas do
caso.

```
    iter        t         Cd         Cl      Δu/dt      Δv/dt   max|div|    it/s    tempo
    1406   14.060    1.25735   -0.02227  1.411e-01  8.871e-02  5.551e-15     2.9   488.6s
```

| Opção | Efeito |
|---|---|
| `--report N` | imprime a cada N iterações (padrão 1; 0 desliga) |
| `--refresh S` | atualiza a curva a cada S segundos (cavidade; padrão 5) |
| `--live` | janela do matplotlib que se atualiza (precisa de tela) |

### Pausar, salvar resultados parciais e interromper

Com a simulação rodando (`python/control.py`):

| Ação | Teclado (terminal) | Arquivo na pasta de saída | Efeito |
|---|---|---|---|
| Pausar / continuar | `p` | criar / apagar `PAUSAR` | congela o cálculo; a pausa não entra no tempo |
| Salvar parciais | `s` | criar `SALVAR` | grava o checkpoint `parcial.npz` e a curva de convergência |
| Interromper | `q` ou `Ctrl+C` | criar `PARAR` | termina o passo atual, salva e gera figuras e métricas parciais |
| Abortar | `Ctrl+C` duas vezes | — | sai na hora, mantendo o último checkpoint |

Um checkpoint é gravado a cada `--checkpoint S` segundos (padrão 300). Para continuar de onde
parou, rode o mesmo comando com `--resume`: o resultado é idêntico ao de uma rodada sem
interrupção (verificado em `tests/test_controle.py` e `tests/test_solver2d.py`). Os arquivos de
comando servem para rodadas em segundo plano: `touch results/PAUSAR` (PowerShell:
`ni results\PAUSAR`).

## Gerador de malha 2D e qualidade da malha

`python/mesh2d.py` gera malhas 2D **estruturadas** (quadriláteros, ou triângulos com
`--triangular`) e **não-estruturadas** (triângulos) e, para cada malha, informa o número de nós
e de elementos e as duas métricas de qualidade da aula de malha (slides 16 e 17), com as
definições da ANSYS Fluent/Meshing:

* **Qualidade ortogonal** (por célula, mínimo sobre as faces *i*):
  OQ = min( **A**ᵢ·**f**ᵢ / (|**A**ᵢ||**f**ᵢ|), **A**ᵢ·**c**ᵢ / (|**A**ᵢ||**c**ᵢ|) ), em que **A**ᵢ é o vetor
  área da face, **f**ᵢ vai do centroide da célula ao da face e **c**ᵢ vai do centroide da célula ao
  da vizinha (ignorado nas faces de contorno). Com `--oq ansys`, os triângulos usam também
  min(OQ, 1 − dissimetria), como a ANSYS faz em tetraedros.
* **Dissimetria** (equiangular normalizada):
  S = max( (θmax − θe)/(180 − θe), (θe − θmin)/θe ), com θe = 60° (triângulo) ou 90° (quadrilátero).
  Em malhas com triângulos também se reporta a dissimetria por volume equilátero
  (área do equilátero de mesmo circunraio).

| classe | qualidade ortogonal | dissimetria |
|---|---|---|
| Excelente | 0,95–1 | 0–0,25 |
| Muito bom | 0,70–0,95 | 0,25–0,50 |
| Bom | 0,20–0,69 | 0,50–0,80 |
| Aceitável | 0,15–0,20 | 0,80–0,94 |
| Ruim | 0,001–0,14 | 0,95–0,97 |
| Inaceitável | 0–0,001 | 0,98–1 |

```bash
python python/mesh2d.py estruturada --nx 40 --ny 20 --gy 1.1        # retângulo (estiramento em y)
python python/mesh2d.py estruturada --dominio rampa --nx 60 --ny 20  # canal com lombada (interpolação transfinita)
python python/mesh2d.py ogrid --nr 40 --nt 128                       # malha O em volta do cilindro
python python/mesh2d.py nao-estruturada --dominio cilindro --h 0.1   # triângulos (Delaunay + suavização)
python python/mesh2d.py nao-estruturada --dominio poligono --poligono contorno.json --h 0.05
```

O relatório sai no terminal (nós, elementos, mínimo/média/máximo das métricas e quantas células
caem em cada faixa) e em `results/malha_<nome>/`: `02_malha.png`, `qualidade.png` (malha
colorida por OQ e por dissimetria e histogramas por faixa), `malha.json` e `malha.npz`.

<p align="center">
  <img src="docs/figures/malha_qualidade.png" width="900" alt="Qualidade de uma malha não-estruturada em volta de um cilindro">
</p>

## Resultados anteriores (código em `legado/`)

Antes do solver único, cada caso tinha seu próprio solver (hoje em [`legado/`](legado/), para
reproduzir use o commit `755732e`). Os resultados deles continuam em `results/` e na tabela
acima, sem alteração:

| Caso | Solver antigo | Principais resultados | Pastas |
|---|---|---|---|
| Cavidade, 128 × 128 | SIMPLEC (`cavity.py`) e JavaScript (`web/`) | ψ_min com erro de 0,05 / 0,42 / 0,56 % (Re = 100 / 400 / 1000) | `cavidade_Re*_N128` |
| Cilindro, Re = 100, malha O | coordenadas polares (`polar.py`) | NT = 256, R_ext = 40 D: Cd = 1,334, St = 0,1643 | `cilindro_O_*`, `estudo_cilindro_O_Re100` |
| Cilindro, domínio retangular esticado | fronteira imersa ghost-cell (`cartesian.py`) | efeito do tamanho do domínio (P, M, G) | `cilindro_ret_*`, `estudo_dominio_cilindro_Re100` |
| Cilindro, malha uniforme | fração de volume, AB2 explícito (`cylinder2d.py`) | h = D/25: Cd = 1,451, St = 0,1749; Re = 40: Lw/D = 2,24 | `cilindro_mac_*`, `estudo_cilindro_mac_Re100` |
| Lago Paranoá | `paranoa.py` | 7 d: C média 0,0056; 365 d: 0,1758 | `paranoa_*`, `estudo_comparacao_paranoa*` |
| Tubo circular 3D, Re = 100 (retirado) | SIMPLEC 3D (`fvm3d.py`, `pipe.py`) | f·Re = 63,80 (erro −0,32 %) com 21 células no D | `tubo_Re100_*`, `estudo_malha_tubo_Re100` |

## Limitações

* Só 2D, incompressível, propriedades constantes e malha cartesiana **uniforme**: o refino
  junto a uma parede custa no domínio todo.
* Corpos e margens curvos entram por fração de volume (cilindro) ou em "escada" (lago): a
  representação da parede é de 1ª ordem, e as métricas de qualidade da malha (sempre ideais em
  malha uniforme) não captam esse erro.
* Convecção explícita: Δt limitado pelo CFL (difusão implícita, sem limite de Δt viscoso).
* O lago é ilustrativo: parâmetros não calibrados; sem vento, Coriolis, atrito de fundo,
  batimetria nem estratificação.
