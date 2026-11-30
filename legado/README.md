# legado/ — solvers anteriores ao solver único (congelados)

Este diretório guarda o código que gerou os resultados antigos de `results/` antes de o
projeto ser unificado no solver único 2D (`python/solver2d.py`). Ele **não é mais mantido**
nem testado (`pytest` só roda `tests/`).

| arquivo | o que fazia | resultados em `results/` |
|---|---|---|
| `python/cavity.py` | cavidade com tampa deslizante, SIMPLEC | `cavidade_Re*_N128`, `estudo_cavidade_N128` |
| `python/polar.py`, `python/cylinder.py` | cilindro em malha O (coordenadas polares) | `cilindro_O_*`, `estudo_cilindro_O_Re100` |
| `python/cartesian.py`, `python/cylinder_rect.py`, `python/compare_domains.py` | cilindro em domínio retangular esticado, fronteira imersa ghost-cell; efeito do domínio | `cilindro_ret_*`, `estudo_cilindro_ret_Re100`, `estudo_dominio_cilindro_Re100` |
| `python/cylinder2d.py` | cilindro em malha uniforme, fronteira imersa por fração de volume | `cilindro_mac_*`, `estudo_cilindro_mac_Re100` |
| `python/paranoa.py` | Lago Paranoá, poluente (escalar) | `paranoa_7d_h80`, `paranoa_365d_h80`, `estudo_comparacao_paranoa*` |
| `web/` | cavidade em JavaScript no navegador (GitHub Pages, workflow `pages`) | — |
| `tests/` | testes desses solvers | — |

O solver 3D (`fvm3d.py`, `pipe.py`, resultados `tubo_Re100_*` e `estudo_malha_tubo_Re100`)
foi retirado do projeto; os resultados continuam em `results/`.

**Para reproduzir os resultados antigos**, use o código na versão em que eles rodavam:

```bash
git checkout 755732e        # último commit com estes solvers em python/ (e o 3D)
python python/cavity.py --Re 100 --N 128
```
