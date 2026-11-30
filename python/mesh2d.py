"""
Gerador de malha 2D — estruturada e não-estruturada — e métricas de qualidade.

Malhas
    Estruturadas (quadriláteros; com --triangular cada quad vira 2 triângulos):
        structured_rect   retângulo com estiramento geométrico opcional em x e y
        structured_tfi    interpolação transfinita entre 4 curvas de contorno (domínio curvo)
        structured_ogrid  malha O em volta de um cilindro, espaçamento radial logarítmico
                          (mesma lei de PolarGrid em polar.py)
    Não-estruturada (triângulos):
        unstructured      contorno externo + furos discretizados com passo h, pontos internos
                          em rede triangular (equilátera) de passo h, triangulação de Delaunay,
                          remoção dos triângulos fora do domínio e suavização laplaciana.

Métricas de qualidade (aula de malha, slides 16 e 17; definições da ANSYS Fluent/Meshing)
    Qualidade ortogonal (slide 16), por célula, mínimo sobre as faces i:
        OQ = min( A_i·f_i / (|A_i||f_i|) ,  A_i·c_i / (|A_i||c_i|) )
        A_i  vetor área da face (normal externa; em 2D |A_i| = comprimento da aresta)
        f_i  centroide da célula -> centroide da face
        c_i  centroide da célula -> centroide da célula vizinha (ignorado em face de contorno)
        variant='ansys': em triângulos (análogo 2D do tetraedro) a ANSYS usa
        min(ortogonalidade, 1 - dissimetria); em quadriláteros, só a ortogonalidade.
    Dissimetria equiangular normalizada (slide 17):
        S = max( (θmax - θe)/(180 - θe) ,  (θe - θmin)/θe ),
        θe = 60° (triângulo), 90° (quadrilátero); θe = 180(n-2)/n para n lados.
    Dissimetria por volume equilátero (métrica secundária, só triângulos; figura do slide 17):
        S = (A_ótima - A)/A_ótima, A_ótima = área do triângulo equilátero de mesmo circunraio R
        (3√3/4·R²).
    Faixas de classificação: tabelas dos slides 16 e 17 (OQ_CLASSES, SKEW_CLASSES).

Uso
    python python/mesh2d.py estruturada --nx 40 --ny 20
    python python/mesh2d.py estruturada --dominio rampa --nx 60 --ny 20 --triangular
    python python/mesh2d.py ogrid --nr 40 --nt 128
    python python/mesh2d.py nao-estruturada --dominio cilindro --h 0.1

Saída em results/malha_<nome>/ (mude com --out): 02_malha.png, qualidade.png, malha.json
(relatório) e malha.npz (nós e conectividade). O relatório usa malha.json, e não
resultados.json, para não entrar na tabela de casos simulados do README (casefiles.py).
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial import Delaunay, cKDTree

REPO = Path(__file__).resolve().parent.parent
RESULTS = REPO / 'results'

# Faixas dos slides 16 e 17: (rótulo, limite superior EXCLUSIVO da faixa). Os slides deixam
# pequenos vãos entre faixas (ex.: OQ 0,69–0,70); aqui cada faixa vai até o início da seguinte.
OQ_CLASSES = [('Inaceitável', 0.001), ('Ruim', 0.15), ('Aceitável', 0.20),
              ('Bom', 0.70), ('Muito bom', 0.95), ('Excelente', np.inf)]
OQ_RANGES = {'Inaceitável': '0–0,001', 'Ruim': '0,001–0,14', 'Aceitável': '0,15–0,20',
             'Bom': '0,20–0,69', 'Muito bom': '0,70–0,95', 'Excelente': '0,95–1'}
SKEW_CLASSES = [('Excelente', 0.25), ('Muito bom', 0.50), ('Bom', 0.80),
                ('Aceitável', 0.95), ('Ruim', 0.98), ('Inaceitável', np.inf)]
SKEW_RANGES = {'Excelente': '0–0,25', 'Muito bom': '0,25–0,50', 'Bom': '0,50–0,80',
               'Aceitável': '0,80–0,94', 'Ruim': '0,95–0,97', 'Inaceitável': '0,98–1'}
CLASS_ORDER = ['Excelente', 'Muito bom', 'Bom', 'Aceitável', 'Ruim', 'Inaceitável']
TYPE_NAMES = {3: 'triângulos', 4: 'quadriláteros'}


# ======================================================================= estrutura
class Mesh2D:
    """Malha 2D de polígonos (triângulos e quadriláteros, podem estar misturados).

    nodes : (N, 2) coordenadas dos nós
    cells : lista de sequências de índices de nós (reordenadas para sentido anti-horário)
    """

    def __init__(self, nodes, cells, name='malha'):
        self.nodes = np.asarray(nodes, dtype=float)
        self.name = name
        cells = [np.asarray(c, dtype=int) for c in cells]
        for c in cells:
            if len(c) < 3:
                raise ValueError('célula com menos de 3 nós')
        self.cells = [c if _signed_area(self.nodes[c]) >= 0 else c[::-1] for c in cells]
        self.nsides = np.array([len(c) for c in self.cells], dtype=int)
        # conectividade agrupada por número de lados, para cálculos vetorizados
        self._groups = {k: (np.flatnonzero(self.nsides == k),
                            np.array([self.cells[i] for i in np.flatnonzero(self.nsides == k)]))
                        for k in np.unique(self.nsides)}
        self._geometry()
        self._faces()

    # ----------------------------------------------------------------- contagens
    @property
    def n_nodes(self):
        return len(self.nodes)

    @property
    def n_cells(self):
        return len(self.cells)

    @property
    def n_faces(self):
        return len(self.face_nodes)

    def cell_types(self):
        return {TYPE_NAMES.get(int(k), f'{k}-ágonos'): int(len(ids)) for k, (ids, _) in self._groups.items()}

    # ----------------------------------------------------------------- geometria
    def _geometry(self):
        self.areas = np.empty(self.n_cells)
        self.centroids = np.empty((self.n_cells, 2))
        for ids, conn in self._groups.values():
            P = self.nodes[conn]                         # (m, k, 2)
            Q = np.roll(P, -1, axis=1)
            cr = P[..., 0] * Q[..., 1] - Q[..., 0] * P[..., 1]
            A = 0.5 * cr.sum(axis=1)
            self.areas[ids] = A
            safe = np.where(A > 0, A, 1.0)
            self.centroids[ids] = ((P + Q) * cr[..., None]).sum(axis=1) / (6 * safe[:, None])
            deg = A <= 0                                 # célula degenerada: média dos nós
            self.centroids[ids[deg]] = P[deg].mean(axis=1)

    def _faces(self):
        """Arestas únicas (faces) e as células de cada lado."""
        cell_of, local, a, b = [], [], [], []
        for ids, conn in self._groups.values():
            m, k = conn.shape
            cell_of.append(np.repeat(ids, k))
            local.append(np.tile(np.arange(k), m))
            a.append(conn.ravel())
            b.append(np.roll(conn, -1, axis=1).ravel())
        self._e_cell = np.concatenate(cell_of)           # uma entrada por (célula, aresta)
        self._e_a, self._e_b = np.concatenate(a), np.concatenate(b)
        lo, hi = np.minimum(self._e_a, self._e_b), np.maximum(self._e_a, self._e_b)
        key = lo.astype(np.int64) * self.n_nodes + hi
        uniq, first, inv, cnt = np.unique(key, return_index=True, return_inverse=True, return_counts=True)
        if cnt.max() > 2:
            raise ValueError('malha não-manifold: aresta compartilhada por mais de 2 células')
        self._e_face = inv
        nf = len(uniq)
        self.face_nodes = np.c_[lo[first], hi[first]]
        self.face_cells = -np.ones((nf, 2), dtype=int)
        order = np.argsort(inv, kind='stable')
        fo = inv[order]
        start = np.r_[0, np.flatnonzero(np.diff(fo)) + 1]
        self.face_cells[fo[start], 0] = self._e_cell[order[start]]
        two = cnt[fo[start]] == 2
        self.face_cells[fo[start[two]], 1] = self._e_cell[order[start[two] + 1]]
        # vizinha do outro lado de cada (célula, aresta); -1 no contorno
        fc = self.face_cells[inv]
        self._e_other = np.where(fc[:, 0] == self._e_cell, fc[:, 1], fc[:, 0])
        self.boundary_faces = np.flatnonzero(self.face_cells[:, 1] < 0)

    # ------------------------------------------------------------- persistência
    def save(self, path):
        kmax = int(self.nsides.max())
        conn = -np.ones((self.n_cells, kmax), dtype=int)
        for i, c in enumerate(self.cells):
            conn[i, :len(c)] = c
        np.savez(path, nodes=self.nodes, cells=conn)

    @classmethod
    def load(cls, path, name='malha'):
        d = np.load(path)
        return cls(d['nodes'], [r[r >= 0] for r in d['cells']], name=name)


class StructuredMesh2D(Mesh2D):
    """Malha estruturada de quadriláteros com a topologia i x j preservada.

    kind = 'cartesiana'  eixos 1D xf (nx+1), yf (ny+1): produto tensorial (retângulos)
           'polar'       rf (nr+1) e NT divisões angulares uniformes (malha O, periódica em θ)
           'curvilinea'  só os nós X, Y (interpolação transfinita)
    É o formato que os solvers de malha desencontrada (cavity, polar, cartesian, cylinder2d,
    paranoa) recebem: eles leem daqui as coordenadas e não geram malha própria.
    """

    def __init__(self, X, Y, kind, periodic_j=False, name='malha', **axes):
        ni, nj = X.shape[0] - 1, X.shape[1] - (0 if periodic_j else 1)
        super().__init__(np.c_[X.ravel(), Y.ravel()], _quads_from_grid(ni, nj, periodic_j), name=name)
        self.kind, self.X, self.Y, self.shape = kind, X, Y, (ni, nj)
        for k, v in axes.items():
            setattr(self, k, v)

    @property
    def uniform(self):
        """Cartesiana com espaçamento único h nas duas direções (células quadradas iguais)."""
        if self.kind != 'cartesiana':
            return False
        d = np.r_[np.diff(self.xf), np.diff(self.yf)]
        return bool(np.allclose(d, d[0], rtol=1e-9, atol=0))


def require_structured(mesh, kind='cartesiana', uniform=False, who='este solver'):
    """Garante que `mesh` veio do gerador como malha estruturada do tipo pedido."""
    if not isinstance(mesh, StructuredMesh2D):
        raise TypeError(f'{who} usa malha estruturada (arranjo desencontrado): gere-a com mesh2d '
                        '(structured_rect, structured_axes, uniform_rect, structured_cylinder_box '
                        'ou structured_ogrid); malhas não-estruturadas ou trianguladas não são aceitas')
    if mesh.kind != kind:
        raise ValueError(f"{who} precisa de malha '{kind}', recebeu '{mesh.kind}'")
    if uniform and not mesh.uniform:
        raise ValueError(f'{who} precisa de malha cartesiana uniforme com células quadradas')
    return mesh


def _signed_area(P):
    x, y = P[:, 0], P[:, 1]
    return 0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)


# ======================================================================= qualidade
def _cos(u, v):
    nu, nv = np.linalg.norm(u, axis=1), np.linalg.norm(v, axis=1)
    return np.sum(u * v, axis=1) / np.maximum(nu * nv, 1e-300)


def orthogonal_quality(mesh, variant='slide'):
    """Qualidade ortogonal por célula (slide 16). variant='ansys' acrescenta, em triângulos,
    o mínimo com (1 - dissimetria por volume equilátero), como a ANSYS faz em tetraedros."""
    P, Q = mesh.nodes[mesh._e_a], mesh.nodes[mesh._e_b]
    d = Q - P
    A = np.c_[d[:, 1], -d[:, 0]]                       # normal externa (célula anti-horária)
    C = mesh.centroids[mesh._e_cell]
    f = 0.5 * (P + Q) - C
    val = _cos(A, f)
    inner = mesh._e_other >= 0
    c = mesh.centroids[mesh._e_other[inner]] - C[inner]
    val[inner] = np.minimum(val[inner], _cos(A[inner], c))
    oq = np.full(mesh.n_cells, np.inf)
    np.minimum.at(oq, mesh._e_cell, val)
    oq = np.clip(oq, 0.0, 1.0)
    if variant == 'ansys':
        tri = mesh.nsides == 3
        oq[tri] = np.minimum(oq[tri], 1.0 - skewness_equivolume(mesh)[tri])
    elif variant != 'slide':
        raise ValueError("variant deve ser 'slide' ou 'ansys'")
    return oq


def interior_angles(P):
    """Ângulos internos (graus) de polígonos anti-horários P (m, k, 2) -> (m, k)."""
    a = np.roll(P, 1, axis=1) - P                      # para o nó anterior
    b = np.roll(P, -1, axis=1) - P                     # para o nó seguinte
    cr = b[..., 0] * a[..., 1] - b[..., 1] * a[..., 0]
    dt = np.sum(a * b, axis=-1)
    return np.degrees(np.mod(np.arctan2(cr, dt), 2 * np.pi))


def skewness(mesh):
    """Dissimetria equiangular normalizada por célula (slide 17)."""
    s = np.empty(mesh.n_cells)
    for k, (ids, conn) in mesh._groups.items():
        th = interior_angles(mesh.nodes[conn])
        te = 180.0 * (k - 2) / k                       # 60° triângulo, 90° quadrilátero
        s[ids] = np.maximum((th.max(axis=1) - te) / (180.0 - te), (te - th.min(axis=1)) / te)
    return np.clip(s, 0.0, 1.0)


def skewness_equivolume(mesh):
    """Dissimetria por volume (área) equilátero; NaN em células que não são triângulos."""
    s = np.full(mesh.n_cells, np.nan)
    if 3 in mesh._groups:
        ids, conn = mesh._groups[3]
        P = mesh.nodes[conn]
        la = np.linalg.norm(P[:, 1] - P[:, 0], axis=1)
        lb = np.linalg.norm(P[:, 2] - P[:, 1], axis=1)
        lc = np.linalg.norm(P[:, 0] - P[:, 2], axis=1)
        A = mesh.areas[ids]
        with np.errstate(divide='ignore', invalid='ignore'):
            R = la * lb * lc / (4 * A)
            Aopt = 3 * np.sqrt(3) / 4 * R ** 2
            v = (Aopt - A) / Aopt
        s[ids] = np.where(A > 0, np.clip(v, 0.0, 1.0), 1.0)
    return s


def classify(values, classes):
    """Contagem de células por faixa (tabelas dos slides). Retorna {rótulo: n} na ordem
    Excelente -> Inaceitável."""
    labels = [c[0] for c in classes]
    edges = np.array([c[1] for c in classes])
    idx = np.searchsorted(edges, np.asarray(values), side='right')
    idx = np.minimum(idx, len(classes) - 1)
    n = np.bincount(idx, minlength=len(classes))
    out = {lab: int(n[i]) for i, lab in enumerate(labels)}
    return {lab: out[lab] for lab in CLASS_ORDER}


def class_of(value, classes):
    edges = np.array([c[1] for c in classes])
    return classes[min(int(np.searchsorted(edges, value, side='right')), len(classes) - 1)][0]


def _stats(v):
    v = v[np.isfinite(v)]
    return {'min': float(v.min()), 'media': float(v.mean()), 'max': float(v.max())}


def quality_report(mesh, oq_variant='slide'):
    oq = orthogonal_quality(mesh, oq_variant)
    sk = skewness(mesh)
    ev = skewness_equivolume(mesh)
    n = mesh.n_cells
    pct = lambda d: {k: {'n': v, '%': round(100.0 * v / n, 2)} for k, v in d.items()}
    iw, jw = int(np.argmin(oq)), int(np.argmax(sk))
    rep = {
        'nome': mesh.name,
        'nos': mesh.n_nodes,
        'elementos': n,
        'tipos': mesh.cell_types(),
        'faces': mesh.n_faces,
        'faces_contorno': int(len(mesh.boundary_faces)),
        'area_total': float(mesh.areas.sum()),
        'qualidade_ortogonal': {'definicao': oq_variant, **_stats(oq),
                                'classe_minimo': class_of(oq.min(), OQ_CLASSES),
                                'faixas': pct(classify(oq, OQ_CLASSES)),
                                'pior_celula': {'indice': iw, 'centroide': mesh.centroids[iw].tolist()}},
        'dissimetria': {'definicao': 'equiangular normalizada', **_stats(sk),
                        'classe_maximo': class_of(sk.max(), SKEW_CLASSES),
                        'faixas': pct(classify(sk, SKEW_CLASSES)),
                        'pior_celula': {'indice': jw, 'centroide': mesh.centroids[jw].tolist()}},
    }
    if np.isfinite(ev).any():
        rep['dissimetria_volume_equilatero'] = {**_stats(ev),
                                                'faixas': pct(classify(ev[np.isfinite(ev)], SKEW_CLASSES))}
    return rep, {'oq': oq, 'skew': sk, 'skew_eqv': ev}


def format_report(rep):
    q, s = rep['qualidade_ortogonal'], rep['dissimetria']
    tipos = ', '.join(f'{v} {k}' for k, v in rep['tipos'].items())
    L = [f"Malha '{rep['nome']}'",
         f"  nós:        {rep['nos']}",
         f"  elementos:  {rep['elementos']}  ({tipos})",
         f"  faces:      {rep['faces']}  ({rep['faces_contorno']} no contorno)",
         f"  área total: {rep['area_total']:.6g}",
         '',
         f"  Qualidade ortogonal ({q['definicao']}):  mín = {q['min']:.4f} ({q['classe_minimo']}),"
         f"  média = {q['media']:.4f}",
         f"  Dissimetria (equiangular):    máx = {s['max']:.4f} ({s['classe_maximo']}),"
         f"  média = {s['media']:.4f}"]
    if 'dissimetria_volume_equilatero' in rep:
        e = rep['dissimetria_volume_equilatero']
        L.append(f"  Dissimetria (vol. equilátero, triângulos): máx = {e['max']:.4f},  média = {e['media']:.4f}")
    L += ['', f"  {'classe':<12} {'OQ (faixa)':>12} {'células':>9} {'%':>7}   "
              f"{'dissimetria (faixa)':>20} {'células':>9} {'%':>7}"]
    for c in CLASS_ORDER:
        a, b = q['faixas'][c], s['faixas'][c]
        L.append(f"  {c:<12} {OQ_RANGES[c]:>12} {a['n']:>9} {a['%']:>6.2f}%   "
                 f"{SKEW_RANGES[c]:>20} {b['n']:>9} {b['%']:>6.2f}%")
    return '\n'.join(L)


# ======================================================================= estruturadas
def stretched(a, b, n, ratio=1.0):
    """n+1 pontos de a a b; razão geométrica `ratio` entre células consecutivas."""
    if abs(ratio - 1.0) < 1e-12:
        return np.linspace(a, b, n + 1)
    w = ratio ** np.arange(n)
    return a + (b - a) * np.r_[0.0, np.cumsum(w)] / w.sum()


def _quads_from_grid(ni, nj, periodic_j=False):
    """Conectividade de quads de uma grade de nós (ni+1) x (nj+1) indexada i*(nj1)+j."""
    nj1 = nj if periodic_j else nj + 1
    I, J = np.meshgrid(np.arange(ni), np.arange(nj), indexing='ij')
    I, J = I.ravel(), J.ravel()
    Jp = (J + 1) % nj1 if periodic_j else J + 1
    return np.c_[I * nj1 + J, (I + 1) * nj1 + J, (I + 1) * nj1 + Jp, I * nj1 + Jp]


def _split_quads(Q):
    """Cada quad em 2 triângulos, alternando a diagonal (padrão "union jack")."""
    alt = (np.arange(len(Q)) % 2).astype(bool)
    t1 = np.where(alt[:, None], Q[:, [0, 1, 2]], Q[:, [0, 1, 3]])
    t2 = np.where(alt[:, None], Q[:, [0, 2, 3]], Q[:, [1, 2, 3]])
    return np.r_[t1, t2]


def _from_grid(X, Y, triangulate=False, periodic_j=False, name='malha', kind='curvilinea', **axes):
    """Quads da grade de nós X, Y -> StructuredMesh2D; com triangulate, Mesh2D de triângulos
    (perde a estrutura i x j e não serve aos solvers de malha desencontrada)."""
    if not triangulate:
        return StructuredMesh2D(X, Y, kind, periodic_j, name=name, **axes)
    ni, nj = X.shape[0] - 1, X.shape[1] - (0 if periodic_j else 1)
    return Mesh2D(np.c_[X.ravel(), Y.ravel()], _split_quads(_quads_from_grid(ni, nj, periodic_j)), name=name)


def structured_axes(xf, yf, triangulate=False, name='cartesiana', **extra):
    """Malha cartesiana (produto tensorial) com faces xf em x e yf em y."""
    xf, yf = np.asarray(xf, dtype=float), np.asarray(yf, dtype=float)
    if np.any(np.diff(xf) <= 0) or np.any(np.diff(yf) <= 0):
        raise ValueError('as faces xf e yf devem ser estritamente crescentes')
    X, Y = np.meshgrid(xf, yf, indexing='ij')
    return _from_grid(X, Y, triangulate, name=name, kind='cartesiana', xf=xf, yf=yf, **extra)


def structured_rect(x0=0.0, x1=1.0, y0=0.0, y1=1.0, nx=20, ny=20, gx=1.0, gy=1.0,
                    triangulate=False, name='retangulo'):
    """Retângulo [x0,x1]x[y0,y1] com nx x ny quads; gx, gy = razão geométrica entre células."""
    return structured_axes(stretched(x0, x1, nx, gx), stretched(y0, y1, ny, gy), triangulate, name=name)


def uniform_rect(x0, y0, h, nx, ny, name='uniforme', **extra):
    """Malha cartesiana uniforme de passo h a partir de (x0, y0): faces x0 + i h, y0 + j h
    (mesma aritmética dos solvers de malha uniforme, para resultados idênticos)."""
    return structured_axes(x0 + np.arange(nx + 1) * h, y0 + np.arange(ny + 1) * h, name=name,
                           h=h, x0=x0, y0=y0, **extra)


# ---- eixo esticado em volta de um corpo (núcleo uniforme + crescimento geométrico)
def _grow(start, end, d0, growth, hmax, wake=None):
    """Faces de `start` até `end` (end > start), espaçamento crescendo de d0.
    wake = (x_fim, h_esteira, crescimento): até x_fim o espaçamento não passa de h_esteira."""
    f, d, faces = start, d0, []
    while True:
        if wake is not None and f < wake[0]:
            d = min(d * wake[2], wake[1])
        else:
            d = min(d * growth, hmax)
        f += d
        if f >= end - 1e-12:
            break
        faces.append(f)
    faces.append(end)
    if len(faces) >= 2 and (faces[-1] - faces[-2]) < 0.5 * (faces[-2] - (faces[-3] if len(faces) > 2 else start)):
        faces.pop(-2)                                  # última célula pequena demais: funde
    return faces


def cartesian_axis(lo, hi, core=(-1.5, 1.5), h=0.025, growth=1.05, hmax=1.0, wake=None):
    """Faces de lo a hi: núcleo uniforme de passo h em `core`, crescimento geométrico até os
    contornos (limitado a hmax) e, opcionalmente, refino de esteira à direita."""
    n = int(round((core[1] - core[0]) / h))
    mid = list(np.linspace(core[0], core[1], n + 1))
    right = _grow(core[1], hi, h, growth, hmax, wake)
    left = [-x for x in _grow(-core[0], -lo, h, growth, hmax)]
    return np.array(left[::-1] + mid + right)


def structured_cylinder_box(Lu=20, Ld=40, H=20, h=0.025, core=1.5, growth=1.05, hmax=1.0,
                            wake=(12.0, 0.1, 1.02), name='cilindro_retangular'):
    """Domínio [-Lu, Ld] x [-H, H] (em D) para cilindro de diâmetro 1 na origem: núcleo
    uniforme h em [-core, core]², refino na esteira e crescimento até os contornos."""
    return structured_axes(cartesian_axis(-Lu, Ld, (-core, core), h, growth, hmax, wake),
                           cartesian_axis(-H, H, (-core, core), h, growth, hmax),
                           name=name, Lu=Lu, Ld=Ld, H=H, h=h)


def structured_tfi(bottom, right, top, left, triangulate=False, name='tfi'):
    """Interpolação transfinita (Gordon–Hall) entre 4 curvas de contorno.
    bottom, top: (nx+1, 2) da esquerda para a direita; left, right: (ny+1, 2) de baixo para
    cima. Os cantos devem coincidir."""
    B, R, T, L = (np.asarray(c, dtype=float) for c in (bottom, right, top, left))
    nx, ny = len(B) - 1, len(L) - 1
    if len(T) != nx + 1 or len(R) != ny + 1:
        raise ValueError('curvas opostas precisam ter o mesmo número de pontos')
    for p, q in ((B[0], L[0]), (B[-1], R[0]), (T[0], L[-1]), (T[-1], R[-1])):
        if not np.allclose(p, q):
            raise ValueError('os cantos das curvas de contorno não coincidem')
    xi = _arclength(B)[:, None, None] * 0.5 + _arclength(T)[:, None, None] * 0.5   # (nx+1,1,1)
    et = _arclength(L)[None, :, None] * 0.5 + _arclength(R)[None, :, None] * 0.5   # (1,ny+1,1)
    Bp, Tp = B[:, None, :], T[:, None, :]
    Lp, Rp = L[None, :, :], R[None, :, :]
    P = ((1 - et) * Bp + et * Tp + (1 - xi) * Lp + xi * Rp
         - ((1 - xi) * (1 - et) * B[0] + xi * (1 - et) * B[-1] + (1 - xi) * et * T[0] + xi * et * T[-1]))
    return _from_grid(P[..., 0], P[..., 1], triangulate, name=name, kind='curvilinea')


def _arclength(C):
    s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))]
    return s / s[-1]


def structured_ogrid(R0=0.5, Rout=10.0, nr=None, nt=128, aspect=0.7, triangulate=False, name='ogrid'):
    """Malha O em volta do cilindro de raio R0: nt divisões angulares uniformes e nr radiais
    com espaçamento logarítmico r_k = R0 exp(k ln(Rout/R0)/nr) (células semelhantes); sem nr,
    nr vem da razão de aspecto `aspect` = Δr/(r Δθ) das células. É a malha do solver polar
    (polar.PolarGrid lê rf e NT daqui)."""
    dth = 2 * np.pi / nt
    if nr is None:
        nr = int(np.ceil(np.log(Rout / R0) / (aspect * dth)))
    dxi = np.log(Rout / R0) / nr
    rf = R0 * np.exp(dxi * np.arange(nr + 1))
    th = np.arange(nt) * dth
    Rg, Tg = np.meshgrid(rf, th, indexing='ij')
    return _from_grid(Rg * np.cos(Tg), Rg * np.sin(Tg), triangulate, periodic_j=True, name=name,
                      kind='polar', rf=rf, NT=nt, NR=nr, R0=R0, Rout=Rout)


# ======================================================================= não-estruturada
def circle(xc, yc, R, n=64):
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.c_[xc + R * np.cos(t), yc + R * np.sin(t)]


def rectangle(x0, x1, y0, y1):
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=float)


def resample_loop(P, h):
    """Rediscretiza o polígono fechado P com arestas de comprimento <= h, mantendo os vértices."""
    P = np.asarray(P, dtype=float)
    out = []
    for p, q in zip(P, np.roll(P, -1, axis=0)):
        m = max(1, int(np.ceil(np.linalg.norm(q - p) / h - 1e-9)))
        t = np.arange(m)[:, None] / m
        out.append(p + t * (q - p))
    return np.vstack(out)


def _inside(P, loop):
    from matplotlib.path import Path as MPath
    return MPath(loop).contains_points(P)


def unstructured(outer, holes=(), h=0.1, smooth=5, name='nao_estruturada'):
    """Malha triangular não-estruturada de passo ~h no domínio limitado por `outer` (polígono
    fechado) menos os `holes` (polígonos fechados; círculos: use circle())."""
    loops = [resample_loop(outer, h)] + [resample_loop(H, h) for H in holes]
    bnd = np.vstack(loops)
    lo, hi = bnd.min(axis=0), bnd.max(axis=0)
    # rede triangular (equilátera) de passo h
    dy = h * np.sqrt(3) / 2
    ys = np.arange(lo[1], hi[1] + dy, dy)
    rows = []
    for k, y in enumerate(ys):
        xs = np.arange(lo[0] + (0.5 * h if k % 2 else 0.0), hi[0] + h, h)
        rows.append(np.c_[xs, np.full_like(xs, y)])
    G = np.vstack(rows)

    def in_domain(X):
        ok = _inside(X, loops[0])
        for H in loops[1:]:
            ok &= ~_inside(X, H)
        return ok

    G = G[in_domain(G)]
    dist, _ = cKDTree(bnd).query(G)
    G = G[dist > 0.6 * h]
    nb = len(bnd)
    X = np.vstack([bnd, G])

    def triangulate(X):
        T = Delaunay(X).simplices
        P = X[T]
        cen = P.mean(axis=1)
        u, v = P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]
        a = 0.5 * np.abs(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0])
        keep = in_domain(cen) & (a > 1e-12 * h * h)
        return T[keep]

    T = triangulate(X)
    for _ in range(smooth):                            # suavização laplaciana (nós internos)
        e = np.r_[T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]
        e = np.r_[e, e[:, ::-1]]
        S = np.zeros_like(X)
        np.add.at(S, e[:, 0], X[e[:, 1]])
        deg = np.bincount(e[:, 0], minlength=len(X)).astype(float)
        mov = np.arange(len(X)) >= nb
        mov &= deg > 0
        X[mov] = S[mov] / deg[mov, None]
        T = triangulate(X)
    used = np.unique(T)
    remap = -np.ones(len(X), dtype=int)
    remap[used] = np.arange(len(used))
    return Mesh2D(X[used], remap[T], name=name)


# ======================================================================= figuras
def _polys(mesh):
    return [mesh.nodes[c] for c in mesh.cells]


def plot_mesh(mesh, path):
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection
    fig, ax = plt.subplots(figsize=(9, 6))
    lw = 0.6 if mesh.n_cells < 5000 else 0.25
    ax.add_collection(PolyCollection(_polys(mesh), facecolors='none', edgecolors='0.15', linewidths=lw))
    b = mesh.face_nodes[mesh.boundary_faces]
    from matplotlib.collections import LineCollection
    ax.add_collection(LineCollection(mesh.nodes[b], colors='C3', linewidths=1.4))
    ax.autoscale()
    ax.set_aspect('equal')
    tipos = ', '.join(f'{v} {k}' for k, v in mesh.cell_types().items())
    ax.set_title(f"{mesh.name}: {mesh.n_nodes} nós, {mesh.n_cells} elementos ({tipos})")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_quality(mesh, rep, q, path):
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection
    fig, axs = plt.subplots(2, 2, figsize=(13, 9), gridspec_kw={'height_ratios': [1.4, 1]})
    polys = _polys(mesh)
    lw = 0.3 if mesh.n_cells < 5000 else 0.0
    for ax, key, title, cmap in ((axs[0, 0], 'oq', 'Qualidade ortogonal (1 = ideal)', 'RdYlGn'),
                                 (axs[0, 1], 'skew', 'Dissimetria equiangular (0 = ideal)', 'RdYlGn_r')):
        pc = PolyCollection(polys, array=q[key], cmap=cmap, edgecolors='0.3', linewidths=lw)
        pc.set_clim(0, 1)
        ax.add_collection(pc)
        ax.autoscale()
        ax.set_aspect('equal')
        ax.set_title(title)
        fig.colorbar(pc, ax=ax, shrink=0.8)
    for ax, key, classes, ranges, info, title in (
            (axs[1, 0], 'oq', OQ_CLASSES, OQ_RANGES, rep['qualidade_ortogonal'], 'Qualidade ortogonal — slide 16'),
            (axs[1, 1], 'skew', SKEW_CLASSES, SKEW_RANGES, rep['dissimetria'], 'Dissimetria — slide 17')):
        n = [info['faixas'][c]['%'] for c in CLASS_ORDER]
        cols = ['#1a9850', '#91cf60', '#d9ef8b', '#fee08b', '#fc8d59', '#d73027']
        bars = ax.bar(range(6), n, color=cols, edgecolor='0.3')
        ax.set_xticks(range(6), [f'{c}\n{ranges[c]}' for c in CLASS_ORDER], fontsize=8)
        ax.set_ylabel('% das células')
        ax.set_ylim(0, 110)
        for bar, v in zip(bars, n):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 1.5, f'{v:.1f}%', ha='center', fontsize=8)
        ax.set_title(f"{title}: mín {info['min']:.3f} · média {info['media']:.3f} · máx {info['max']:.3f}")
    fig.suptitle(f"{mesh.name}: {rep['nos']} nós, {rep['elementos']} elementos")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def report_to_case(mesh, root, plot=True, oq_variant='slide', active=None, active_label='ativas'):
    """Relatório de qualidade da malha de um caso de simulação: imprime nós, elementos,
    qualidade ortogonal e dissimetria e grava malha.json e qualidade.png na pasta do caso.
    active: máscara (por célula, na ordem da malha) das células que o solver de fato usa
    (ex.: células molhadas do lago); entra no relatório como elementos/nós ativos."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    rep, q = quality_report(mesh, oq_variant)
    print(format_report(rep), flush=True)
    if active is not None:
        active = np.asarray(active, dtype=bool).ravel()
        nos = np.unique(np.concatenate([mesh.cells[i] for i in np.flatnonzero(active)]))
        rep['elementos_ativos'] = {'descricao': active_label, 'elementos': int(active.sum()), 'nos': int(len(nos))}
        print(f'  células {active_label}: {int(active.sum())} elementos, {len(nos)} nós', flush=True)
    with open(root / 'malha.json', 'w', encoding='utf-8') as f:
        json.dump(rep, f, ensure_ascii=False, indent=2)
    if plot:
        import matplotlib
        matplotlib.use('Agg')
        plot_quality(mesh, rep, q, root / 'qualidade.png')
    print(f'  qualidade da malha: {root / "malha.json"}' + (f', {root / "qualidade.png"}' if plot else ''),
          flush=True)
    return rep


# ======================================================================= CLI
def build(args):
    tri = getattr(args, 'triangular', False)
    if args.modo == 'estruturada':
        if args.dominio == 'retangulo':
            m = structured_rect(*args.caixa, args.nx, args.ny, args.gx, args.gy, tri, name='retangulo')
        else:                                           # rampa: canal com lombada senoidal (TFI)
            x0, x1, y0, y1 = args.caixa
            xb = stretched(x0, x1, args.nx, args.gx)
            L = x1 - x0
            bump = args.altura * (y1 - y0) * np.where(
                (xb > x0 + L / 3) & (xb < x0 + 2 * L / 3), np.sin(3 * np.pi * (xb - x0 - L / 3) / L) ** 2, 0.0)
            yl = stretched(y0, y1, args.ny, args.gy)
            m = structured_tfi(np.c_[xb, y0 + bump], np.c_[np.full_like(yl, x1), yl],
                               np.c_[xb, np.full_like(xb, y1)], np.c_[np.full_like(yl, x0), yl],
                               tri, name='rampa')
        tag = f"{m.name}{'_tri' if tri else ''}_{args.nx}x{args.ny}"
    elif args.modo == 'ogrid':
        m = structured_ogrid(args.R0, args.Rext, args.nr, args.nt, triangulate=tri, name='ogrid')
        tag = f"ogrid{'_tri' if tri else ''}_NT{args.nt}"
    else:
        x0, x1, y0, y1 = args.caixa
        if args.dominio == 'retangulo':
            outer, holes = rectangle(x0, x1, y0, y1), []
        elif args.dominio == 'cilindro':
            outer = rectangle(x0, x1, y0, y1)
            holes = [circle(args.xc, args.yc, args.R, max(16, int(np.ceil(2 * np.pi * args.R / args.h))))]
        elif args.dominio == 'anel':
            outer = circle(0, 0, args.Rext, max(16, int(np.ceil(2 * np.pi * args.Rext / args.h))))
            holes = [circle(0, 0, args.R, max(16, int(np.ceil(2 * np.pi * args.R / args.h))))]
        else:
            d = json.load(open(args.poligono, encoding='utf-8'))
            outer = np.asarray(d['contorno'] if isinstance(d, dict) else d, dtype=float)
            holes = [np.asarray(H, dtype=float) for H in (d.get('furos', []) if isinstance(d, dict) else [])]
        m = unstructured(outer, holes, args.h, smooth=args.suavizar, name=f'nao_estruturada_{args.dominio}')
        tag = f"nao_estruturada_{args.dominio}_h{args.h:g}"
    return m, tag


def main(argv=None):
    ap = argparse.ArgumentParser(description='Gerador de malha 2D (estruturada / não-estruturada) '
                                             'com qualidade ortogonal e dissimetria')
    sub = ap.add_subparsers(dest='modo', required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument('--out', default=None, help='pasta de saída (padrão: results/malha_<nome>)')
    common.add_argument('--oq', choices=['slide', 'ansys'], default='slide',
                        help='definição da qualidade ortogonal (padrão: fórmula do slide 16)')
    common.add_argument('--sem-figuras', action='store_true')

    e = sub.add_parser('estruturada', parents=[common], help='quadriláteros em retângulo ou canal com lombada (TFI)')
    e.add_argument('--dominio', choices=['retangulo', 'rampa'], default='retangulo')
    e.add_argument('--caixa', type=float, nargs=4, default=[0.0, 3.0, 0.0, 1.0], metavar=('X0', 'X1', 'Y0', 'Y1'))
    e.add_argument('--nx', type=int, default=30)
    e.add_argument('--ny', type=int, default=10)
    e.add_argument('--gx', type=float, default=1.0, help='razão geométrica entre células em x')
    e.add_argument('--gy', type=float, default=1.0, help='razão geométrica entre células em y')
    e.add_argument('--altura', type=float, default=0.25, help='altura da lombada (fração de Y1-Y0), domínio rampa')
    e.add_argument('--triangular', action='store_true', help='divide cada quad em 2 triângulos')

    o = sub.add_parser('ogrid', parents=[common], help='malha O em volta de cilindro')
    o.add_argument('--R0', type=float, default=0.5)
    o.add_argument('--Rext', type=float, default=10.0)
    o.add_argument('--nr', type=int, default=None, help='padrão: regra de PolarGrid (células com aspecto ~0,7)')
    o.add_argument('--nt', type=int, default=128)
    o.add_argument('--triangular', action='store_true')

    u = sub.add_parser('nao-estruturada', parents=[common], help='triângulos (Delaunay + suavização)')
    u.add_argument('--dominio', choices=['retangulo', 'cilindro', 'anel', 'poligono'], default='cilindro')
    u.add_argument('--caixa', type=float, nargs=4, default=[-2.0, 6.0, -2.0, 2.0], metavar=('X0', 'X1', 'Y0', 'Y1'))
    u.add_argument('--h', type=float, default=0.1, help='tamanho dos elementos')
    u.add_argument('--R', type=float, default=0.5, help='raio do cilindro / raio interno do anel')
    u.add_argument('--Rext', type=float, default=1.5, help='raio externo do anel')
    u.add_argument('--xc', type=float, default=0.0)
    u.add_argument('--yc', type=float, default=0.0)
    u.add_argument('--poligono', help='JSON: lista de pontos [[x,y],...] ou {"contorno": [...], "furos": [[...]]}')
    u.add_argument('--suavizar', type=int, default=5, help='iterações de suavização laplaciana')

    args = ap.parse_args(argv)
    if args.modo == 'nao-estruturada' and args.dominio == 'poligono' and not args.poligono:
        ap.error('--dominio poligono exige --poligono arquivo.json')
    mesh, tag = build(args)
    rep, q = quality_report(mesh, args.oq)
    print(format_report(rep))
    out = Path(args.out) if args.out else RESULTS / f'malha_{tag}'
    out.mkdir(parents=True, exist_ok=True)
    with open(out / 'malha.json', 'w', encoding='utf-8') as f:
        json.dump(rep, f, ensure_ascii=False, indent=2)
    mesh.save(out / 'malha.npz')
    if not args.sem_figuras:
        import matplotlib
        matplotlib.use('Agg')
        plot_mesh(mesh, out / '02_malha.png')
        plot_quality(mesh, rep, q, out / 'qualidade.png')
    print(f'\n  arquivos em {out}')
    return mesh, rep


if __name__ == '__main__':
    main()
