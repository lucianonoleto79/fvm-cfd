"""Testes do solver único (solver2d.py) e dos três casos (cavidade, cilindro, lago)."""
import numpy as np
import pytest

import ghia
from control import RunControl, load_checkpoint, run_loop
from mesh2d import uniform_rect
from monitor import ConvergenceMonitor
from solver2d import Entrada, Parede, Saida, Simetria, Solver2D


def quiet(n=3):
    return ConvergenceMonitor(['a', 'b', 'c'][:n], report=0, logy=False)


def poiseuille(n, Re=10.0):
    """Canal [0, 6] x [0, 1], entrada uniforme, saída convectiva: escoamento desenvolvido."""
    s = Solver2D(uniform_rect(0, 0, 1 / n, 6 * n, n), nu=1 / Re, dt=0.25 / n, tol=1e-7,
                 contornos={'esquerda': Entrada(1.0), 'direita': Saida(1.0)})
    run_loop(s, 20000, quiet())
    return s


def test_poiseuille_segunda_ordem_e_gradiente_de_pressao():
    erros = []
    for n in (16, 32):
        s = poiseuille(n)
        assert s.converged
        exato = 6 * s.yc * (1 - s.yc)                   # perfil parabólico de vazão 1
        erros.append(np.abs(s.u[5 * n] - exato).max())
        dpdx = (s.p[5 * n] - s.p[4 * n]).mean()
        assert abs(dpdx + 12 / 10) < 0.02               # dp/dx = -12 ν U / H²
    assert erros[1] < 2e-3 and erros[0] / erros[1] > 3.5
    assert np.abs(s.divergence()).max() < 1e-12


def test_cavidade_re100_contra_ghia():
    from cavidade import comparar_ghia, montar
    s = montar(100, 32)
    run_loop(s, 5000, quiet())
    assert s.converged
    r = comparar_ghia(s)
    assert abs(r['psi_err_pct']) < 2.0
    assert r['u_max'] < 0.03 and r['v_max'] < 0.03
    vx = r['vortex']
    assert abs(vx['x'] - ghia.VORTEX[100]['x']) < 0.02 and abs(vx['y'] - ghia.VORTEX[100]['y']) < 0.02
    assert np.abs(s.divergence()).max() < 1e-12


def test_cilindro_simetrico_sem_perturbacao():
    from cilindro import montar
    s = montar(Re=100, h=0.1, dominio=(-4.0, 8.0, -4.0, 4.0), perturbacao=0.0, t_media=1.0)
    for _ in range(100):
        s.iterate()
    cd, cl = s.history[-1][1:]
    assert abs(cl) < 1e-8 and 1.0 < cd < 3.5
    assert np.abs(s.divergence()).max() < 1e-11


def test_cilindro_retomada_exata(tmp_path):
    from cilindro import montar
    novo = lambda: montar(Re=100, h=0.2, dominio=(-3.0, 6.0, -3.0, 3.0), t_media=0.5)
    ref = novo()
    run_loop(ref, 60, quiet(2))
    a = novo()
    run_loop(a, 30, quiet(2), RunControl(tmp_path / 'ck.npz', 0, None, keyboard=False, verbose=False))
    b = load_checkpoint(novo(), tmp_path / 'ck.npz')
    run_loop(b, 60, quiet(2))
    np.testing.assert_allclose(b.u, ref.u, rtol=0, atol=1e-12)
    np.testing.assert_allclose(np.array(b.history), np.array(ref.history), rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(b.cp_sum, ref.cp_sum, rtol=1e-10, atol=1e-12)


def test_lago_vazao_massa_e_escalar_limitado():
    from lago_paranoa import DIA, VAZOES, montar, vazao_saida
    s = montar(h=160.0, dt=3600.0)
    s.dias = (1,)
    run_loop(s, int(1.5 * DIA / s.dt), quiet())
    assert abs(vazao_saida(s) - sum(VAZOES.values())) < 1e-9           # rampa concluída
    assert np.abs(s.divergence()[s.fluido]).max() * s.dt < 1e-8
    b = s.balanco
    assert b['entrada'] > 0 and abs(s.massa() + b['saida'] - b['entrada']) / b['entrada'] < 1e-10
    C = s.C[s.fluido]
    assert C.min() >= -1e-12 and C.max() <= 1 + 1e-12                  # TVD: sem over/undershoot
    assert 1 in s.snaps


def test_tampa_e_simetria_definem_celulas_fantasmas():
    s = Solver2D(uniform_rect(0, 0, 0.25, 4, 4), nu=0.1, dt=0.01,
                 contornos={'superior': Parede(ut=1.0), 'inferior': Simetria()})
    # u numa face aberta da última linha: vizinho de cima é a tampa (fantasma 2 - u_P)
    assert np.isclose(s.btu.max() * 1, 2.0)
    assert s.pin == 0                                  # domínio fechado: φ fixado numa célula
    with pytest.raises(ValueError):
        Solver2D(uniform_rect(0, 0, 0.25, 4, 4), nu=0.1, dt=0.01, contornos={'cima': Parede()})
