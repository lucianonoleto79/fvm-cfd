"""Gerador de malha 2D e métricas de qualidade (slides 16 e 17 da aula de malha)."""
import json

import numpy as np
import pytest

from mesh2d import (OQ_CLASSES, SKEW_CLASSES, Mesh2D, circle, classify, main, orthogonal_quality,
                    quality_report, rectangle, skewness, skewness_equivolume, structured_cylinder_box,
                    structured_ogrid, structured_rect, structured_tfi, unstructured)


def test_retangulo_uniforme_ideal():
    m = structured_rect(0, 3, 0, 1, nx=12, ny=5)
    assert m.n_nodes == 13 * 6 and m.n_cells == 12 * 5
    assert m.n_faces == 12 * 6 + 13 * 5
    assert np.isclose(m.areas.sum(), 3.0)
    assert np.allclose(orthogonal_quality(m), 1.0)
    assert np.allclose(skewness(m), 0.0)


def test_retangulo_esticado_continua_ortogonal():
    # células retangulares de tamanhos diferentes: ângulos retos, mas centroides vizinhos
    # alinhados com a normal -> OQ = 1 e dissimetria = 0
    m = structured_rect(0, 1, 0, 1, nx=10, ny=10, gx=1.2, gy=0.9)
    assert np.allclose(orthogonal_quality(m), 1.0)
    assert np.allclose(skewness(m), 0.0, atol=1e-12)


def test_triangulos_padrao():
    eq = Mesh2D([[0, 0], [1, 0], [0.5, np.sqrt(3) / 2]], [[0, 1, 2]])
    assert np.isclose(skewness(eq)[0], 0.0, atol=1e-12)
    assert np.isclose(skewness_equivolume(eq)[0], 0.0, atol=1e-12)
    assert np.isclose(orthogonal_quality(eq)[0], 1.0)

    ret = Mesh2D([[0, 0], [1, 0], [0, 1]], [[0, 1, 2]])          # retângulo isósceles
    assert np.isclose(skewness(ret)[0], 0.25)                     # max(30/120, 15/60)
    assert np.isclose(skewness_equivolume(ret)[0], 1 - 0.5 / (3 * np.sqrt(3) / 4 * 0.5))

    chato = Mesh2D([[0, 0], [1, 0], [0.5, 1e-4]], [[0, 1, 2]])    # quase degenerado
    assert skewness(chato)[0] > 0.99
    assert skewness_equivolume(chato)[0] > 0.99


@pytest.mark.parametrize('alpha', [80.0, 60.0, 45.0, 20.0])
def test_paralelogramos(alpha):
    a = np.radians(alpha)
    X, Y = np.meshgrid(np.arange(5.0), np.arange(4.0), indexing='ij')
    nodes_x, nodes_y = X + Y * np.cos(a), Y * np.sin(a)
    from mesh2d import _from_grid
    m = _from_grid(nodes_x, nodes_y)
    assert np.allclose(skewness(m), (90 - alpha) / 90)
    assert np.allclose(orthogonal_quality(m), np.sin(a))


def test_ordem_horaria_e_corrigida():
    m = Mesh2D([[0, 0], [0, 1], [1, 1], [1, 0]], [[0, 1, 2, 3]])  # nós em sentido horário
    assert m.areas[0] > 0
    assert np.isclose(orthogonal_quality(m)[0], 1.0)


def test_classificacao_faixas_dos_slides():
    oq = classify([0.0, 0.0005, 0.1, 0.17, 0.5, 0.8, 0.96, 1.0], OQ_CLASSES)
    assert oq == {'Excelente': 2, 'Muito bom': 1, 'Bom': 1, 'Aceitável': 1, 'Ruim': 1, 'Inaceitável': 2}
    sk = classify([0.0, 0.3, 0.6, 0.9, 0.96, 0.99, 1.0], SKEW_CLASSES)
    assert sk == {'Excelente': 1, 'Muito bom': 1, 'Bom': 1, 'Aceitável': 1, 'Ruim': 1, 'Inaceitável': 2}


def test_tfi_reproduz_retangulo_e_dobra_com_lombada():
    x, y = np.linspace(0, 2, 9), np.linspace(0, 1, 5)
    r = structured_tfi(np.c_[x, 0 * x], np.c_[2 + 0 * y, y], np.c_[x, 1 + 0 * x], np.c_[0 * y, y])
    assert np.allclose(orthogonal_quality(r), 1.0) and np.isclose(r.areas.sum(), 2.0)
    yb = 0.3 * np.sin(np.pi * x / 2) ** 2
    b = structured_tfi(np.c_[x, yb], np.c_[2 + 0 * y, y], np.c_[x, 1 + 0 * x], np.c_[0 * y, y])
    assert b.n_cells == 32 and (b.areas > 0).all()
    assert orthogonal_quality(b).min() < 0.99 and skewness(b).max() > 0.01


def test_ogrid():
    m = structured_ogrid(0.5, 10.0, nr=30, nt=64)
    assert m.n_nodes == 31 * 64 and m.n_cells == 30 * 64
    assert np.isclose(m.areas.sum(), np.pi * (10 ** 2 - 0.5 ** 2), rtol=2e-3)
    assert len(m.boundary_faces) == 2 * 64                        # parede + contorno externo
    assert orthogonal_quality(m).min() > 0.95 and skewness(m).max() < 0.05


def test_triangulacao_de_estruturada():
    m = structured_rect(0, 1, 0, 1, nx=4, ny=4, triangulate=True)
    assert m.n_cells == 32 and m.cell_types() == {'triângulos': 32}
    assert np.allclose(skewness(m), 0.25)                         # triângulos retângulos isósceles


def test_nao_estruturada_com_furo():
    R, h = 0.5, 0.1
    m = unstructured(rectangle(-2, 2, -2, 2), [circle(0, 0, R, int(np.ceil(2 * np.pi * R / h)))], h=h)
    assert (m.areas > 0).all() and m.cell_types() == {'triângulos': m.n_cells}
    assert np.isclose(m.areas.sum(), 16 - np.pi * R ** 2, rtol=2e-3)
    rep, q = quality_report(m)
    assert rep['qualidade_ortogonal']['faixas']['Inaceitável']['n'] == 0
    assert rep['dissimetria']['faixas']['Inaceitável']['n'] == 0
    assert rep['dissimetria']['media'] < 0.25
    # contorno: 4·(4/h) arestas externas + arestas do furo
    assert len(m.boundary_faces) == 160 + 32


def test_relatorio_e_cli(tmp_path):
    out = tmp_path / 'm'
    mesh, rep = main(['estruturada', '--nx', '6', '--ny', '3', '--out', str(out), '--sem-figuras'])
    assert rep['nos'] == 28 and rep['elementos'] == 18
    d = json.load(open(out / 'malha.json', encoding='utf-8'))
    assert d['qualidade_ortogonal']['faixas']['Excelente']['%'] == 100.0
    m2 = Mesh2D.load(out / 'malha.npz')
    assert m2.n_cells == 18 and np.allclose(m2.nodes, mesh.nodes)


def test_variante_ansys_em_triangulos():
    m = Mesh2D([[0, 0], [1, 0], [0, 1]], [[0, 1, 2]])
    assert orthogonal_quality(m, 'ansys')[0] <= 1 - skewness_equivolume(m)[0] + 1e-12
    q = structured_rect(nx=3, ny=3)
    assert np.allclose(orthogonal_quality(q, 'ansys'), orthogonal_quality(q))


def test_solvers_aceitam_so_malha_estruturada_do_gerador():
    from cartesian import CartesianGrid
    from cavity import CavitySolver, cavity_mesh
    from cylinder2d import Cylinder2D
    from polar import PolarGrid
    tri = structured_rect(0, 1, 0, 1, 8, 8, triangulate=True)
    nao = unstructured(rectangle(0, 1, 0, 1), h=0.2)
    for build in (lambda m: CavitySolver(m), PolarGrid, CartesianGrid, lambda m: Cylinder2D(m)):
        for m in (tri, nao):
            with pytest.raises(TypeError):
                build(m)
    with pytest.raises(ValueError):                    # O-grid não serve ao solver cartesiano
        CartesianGrid(structured_ogrid(0.5, 5.0, nt=16))
    with pytest.raises(ValueError):                    # cavidade exige malha uniforme
        CavitySolver(structured_rect(0, 1, 0, 1, 8, 8, gx=1.1))
    with pytest.raises(ValueError):
        PolarGrid(cavity_mesh(8))


def test_ogrid_do_gerador_tem_as_metricas_do_solver_polar():
    from polar import PolarGrid
    m = structured_ogrid(R0=0.5, Rout=40, nt=128, aspect=0.7)
    g = PolarGrid(m)
    assert g.NR == m.NR and g.NT == 128 and np.array_equal(g.rf, m.rf)
    assert m.n_cells == g.cells and np.allclose(np.hypot(*m.nodes.T).max(), 40)


def test_relatorio_na_pasta_do_caso(tmp_path):
    from mesh2d import report_to_case
    rep = report_to_case(structured_cylinder_box(4, 8, 4, h=0.2), tmp_path, plot=False)
    assert (tmp_path / 'malha.json').exists() and rep['elementos'] > 0
