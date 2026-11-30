"""
solver2d.py — solver único de volumes finitos para escoamentos 2D incompressíveis
==================================================================================
Feito para aplicações de disciplinas de mecânica dos fluidos: um só código, curto e legível,
que resolve casos 2D simples (cavidade, cilindro, canal, lago...) mudando apenas a malha, as
condições de contorno e, se houver, o corpo imerso e o escalar transportado.

Equações (fluido newtoniano incompressível, ρ = 1, ν constante):
    div u = 0
    du/dt + div(u u) = -grad p + ν lap u  (+ força da fronteira imersa)
    dC/dt + div(u C) = κ lap C            (escalar passivo opcional: poluente, corante)

Malha: cartesiana UNIFORME (células quadradas de lado h), gerada pelo gerador do repositório
(mesh2d: structured_rect, uniform_rect...). Arranjo desencontrado (Harlow & Welch 1965):
    p, C : (nx,   ny)    centros das células
    u    : (nx+1, ny)    faces verticais    (x0 + i h,      y0 + (j+½) h)
    v    : (nx,   ny+1)  faces horizontais  (x0 + (i+½) h,  y0 + j h)
Uma máscara `fluido` (nx, ny) recorta domínios irregulares (ex.: o contorno de um lago).

Método — passo fracionário (projeção incremental), 2ª ordem no espaço:
  1. preditor: (u* - u^n)/dt = AB2[-div(u u)] - grad p^n + ν/2 lap(u* + u^n)
     convecção explícita (Adams–Bashforth 2, QUICK ou central);
     difusão implícita (Crank–Nicolson, matrizes fatoradas uma vez com LU esparso);
  2. corpo imerso (fração de volume, Kajishima et al. 2001): u** = (1 - α) u*;
     α = fração da célula de cada componente ocupada pelo sólido; F = Σ α u*/dt h²;
  3. projeção: lap φ = div(u**)/dt;  u^{n+1} = u** - dt grad φ;  p^{n+1} = p^n + φ.
Regime permanente (ex.: cavidade): marcha no tempo até max|u^{n+1} - u^n|/dt < tol.

Condições de contorno (um objeto por lado: 'esquerda', 'direita', 'inferior', 'superior'):
    Parede(ut=0)          não deslizamento; ut = velocidade tangencial da parede (tampa móvel)
    Simetria()            deslizamento livre: normal nula, d(tangencial)/dn = 0
    Entrada(un, ut=0, C)  velocidade prescrita (un > 0 entrando); C = escalar que entra
    Saida(Uc=1)           convectiva du/dt + Uc du/dn = 0, com p = 0 na face
Faces na borda da máscara são paredes, exceto as `aberturas` (Abertura: vazão prescrita).

Uso mínimo (cavidade com tampa deslizante, Re = 100):
    from mesh2d import structured_rect
    from solver2d import Solver2D, Parede
    s = Solver2D(structured_rect(0, 1, 0, 1, 64, 64), nu=1 / 100, dt=0.005, tol=1e-6,
                 contornos={'superior': Parede(ut=1.0)})
    s.run(100000)
"""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from control import run_loop
from mesh2d import require_structured

LADOS = ('esquerda', 'direita', 'inferior', 'superior')
RESIDUOS = ('Δu/dt', 'Δv/dt', 'max|div|')         # resíduos gravados em toda iteração


# ===================================================================== contornos
class Parede:
    """Parede sólida: velocidade normal nula; tangencial = ut (positiva no sentido +x nas
    paredes horizontais e +y nas verticais)."""

    def __init__(self, ut=0.0):
        self.ut = float(ut)

    def __repr__(self):
        return f'Parede(ut={self.ut:g})'


class Simetria:
    """Deslizamento livre (plano de simetria): normal nula, derivada normal da tangencial nula."""

    def __repr__(self):
        return 'Simetria()'


class Entrada:
    """Velocidade prescrita: un = componente normal ENTRANDO no domínio, ut = tangencial;
    C = valor do escalar que entra."""

    def __init__(self, un, ut=0.0, C=0.0):
        self.un, self.ut, self.C = float(un), float(ut), C

    def __repr__(self):
        return f'Entrada(un={self.un:g}, ut={self.ut:g})'


class Saida:
    """Saída convectiva: du/dt + Uc du/dn = 0 para a velocidade normal, derivada normal nula
    para a tangencial e pressão (correção φ) nula na face."""

    def __init__(self, Uc=1.0):
        self.Uc = float(Uc)

    def __repr__(self):
        return f'Saida(Uc={self.Uc:g})'


class Abertura:
    """Faces na borda da máscara de fluido com velocidade normal prescrita un (> 0 entrando,
    < 0 saindo). fu, fv: índices (i, j) das faces u e v. C: escalar que entra (None = 0)."""

    def __init__(self, fu, fv, un, C=None, nome=''):
        self.fu = np.asarray(fu, dtype=int).reshape(-1, 2)
        self.fv = np.asarray(fv, dtype=int).reshape(-1, 2)
        self.un, self.C, self.nome = float(un), C, nome


class Cilindro:
    """Cilindro circular imerso (fronteira imersa por fração de volume)."""

    def __init__(self, R=0.5, xc=0.0, yc=0.0, nsub=10):
        self.R, self.xc, self.yc, self.nsub = R, xc, yc, nsub

    def fracao(self, X, Y, h):
        """Fração de área de cada célula h x h (centrada em X, Y) dentro do círculo;
        subamostragem nsub x nsub só na faixa da interface."""
        X, Y = X - self.xc, Y - self.yc
        r = np.hypot(X, Y)
        alpha = (r < self.R).astype(float)
        band = np.abs(r - self.R) < h
        s = ((np.arange(self.nsub) + 0.5) / self.nsub - 0.5) * h
        ox, oy = np.meshgrid(s, s, indexing='ij')
        xb, yb = X[band][:, None], Y[band][:, None]
        alpha[band] = (np.hypot(xb + ox.ravel(), yb + oy.ravel()) < self.R).mean(1)
        return alpha


def _tangencial(bc):
    """Célula fantasma da componente tangencial: u_g = a u_P + b."""
    if isinstance(bc, (Parede, Entrada)):
        return -1.0, 2.0 * bc.ut
    return 1.0, 0.0                                     # Simetria, Saida


def _quick(L, R, LL, RR, a, esquema):
    if esquema == 'central':
        return 0.5 * (L + R)
    return np.where(a >= 0, 0.75 * L + 0.375 * R - 0.125 * LL, 0.75 * R + 0.375 * L - 0.125 * RR)


# ======================================================================= solver
class Solver2D:
    """Navier–Stokes 2D incompressível em malha cartesiana uniforme desencontrada.

    mesh       malha estruturada cartesiana uniforme do gerador (mesh2d)
    nu         viscosidade cinemática (adimensional: 1/Re)
    dt         passo de tempo
    contornos  {lado: Parede | Simetria | Entrada | Saida}; lados omitidos são Parede()
    fluido     máscara (nx, ny) das células de fluido (padrão: todas)
    aberturas  lista de Abertura (vazão prescrita na borda da máscara)
    corpo      corpo imerso (ex.: Cilindro) ou None
    kappa      difusividade do escalar C (None: sem escalar)
    esquema    'quick' ou 'central' para a convecção da velocidade
    rampa      função f(t) que multiplica as velocidades prescritas (partida suave) ou None
    tol        regime permanente: para quando max|Δu|/dt < tol (None: transiente)
    """

    transient = True

    def __init__(self, mesh, nu, dt, contornos=None, fluido=None, aberturas=(), corpo=None,
                 kappa=None, esquema='quick', rampa=None, tol=None):
        require_structured(mesh, 'cartesiana', uniform=True, who='Solver2D')
        if esquema not in ('quick', 'central'):
            raise ValueError("esquema deve ser 'quick' ou 'central'")
        self.mesh = mesh
        self.nx, self.ny = nx, ny = mesh.shape
        self.h = h = float(mesh.xf[1] - mesh.xf[0])
        self.x0, self.y0 = float(mesh.xf[0]), float(mesh.yf[0])
        self.xf, self.yf = np.asarray(mesh.xf, float), np.asarray(mesh.yf, float)
        self.xc, self.yc = 0.5 * (self.xf[1:] + self.xf[:-1]), 0.5 * (self.yf[1:] + self.yf[:-1])
        self.nu, self.dt, self.kappa, self.esquema, self.tol = nu, dt, kappa, esquema, tol
        self.rampa = rampa or (lambda t: 1.0)
        self.bc = {lado: Parede() for lado in LADOS}
        for lado, bc in (contornos or {}).items():
            if lado not in LADOS:
                raise ValueError(f'lado desconhecido: {lado} (use {LADOS})')
            self.bc[lado] = bc
        self.fluido = w = np.ones((nx, ny), bool) if fluido is None else np.asarray(fluido, bool)
        if w.shape != (nx, ny):
            raise ValueError(f'máscara de fluido {w.shape} != malha {(nx, ny)}')
        self.aberturas = list(aberturas)
        self.corpo = corpo

        # campos
        self.u = np.zeros((nx + 1, ny))
        self.v = np.zeros((nx, ny + 1))
        self.p = np.zeros((nx, ny))
        self.C = np.zeros((nx, ny))
        self.t, self.iter, self.converged, self.history = 0.0, 0, False, []
        self.prev = None                              # termos convectivos do passo anterior (AB2)
        self.forca = (0.0, 0.0)
        self.history_fn, self.history_names = None, list(RESIDUOS)
        self.residuos = []                            # (iter, max|Δu|/dt, max|Δv|/dt, max|div u|) a cada passo
        self.callbacks = []
        self.balanco = dict(entrada=0.0, saida=0.0)  # ∫ fluxo do escalar pelo contorno

        self._classify()
        self._build()
        if corpo is not None:
            Xu, Yu = np.meshgrid(self.xf, self.yc, indexing='ij')
            Xv, Yv = np.meshgrid(self.xc, self.yf, indexing='ij')
            self.au, self.av = corpo.fracao(Xu, Yu, h), corpo.fracao(Xv, Yv, h)

    # ------------------------------------------------------------ classificação
    def _classify(self):
        """Faces abertas (fluido dos dois lados: incógnitas) e de contorno (fluido de um lado
        só), com o tipo de cada face de contorno: 0 parede, 1 velocidade prescrita, 2 saída."""
        nx, ny, w = self.nx, self.ny, self.fluido
        wl = np.zeros((nx + 1, ny), bool); wr = np.zeros_like(wl)
        wl[1:], wr[:-1] = w, w
        self.uo, self.ub = wl & wr, wl ^ wr
        self.uout = np.where(wl & ~wr, 1.0, np.where(wr & ~wl, -1.0, 0.0))   # normal externa
        ws = np.zeros((nx, ny + 1), bool); wn = np.zeros_like(ws)
        ws[:, 1:], wn[:, :-1] = w, w
        self.vo, self.vb = ws & wn, ws ^ wn
        self.vout = np.where(ws & ~wn, 1.0, np.where(wn & ~ws, -1.0, 0.0))
        self.ukind = np.where(self.ub, 0, -1); self.vkind = np.where(self.vb, 0, -1)
        self.ubase = np.zeros_like(self.u); self.vbase = np.zeros_like(self.v)
        self.uUc = np.zeros_like(self.u); self.vUc = np.zeros_like(self.v)
        self.uC = np.full(self.u.shape, np.nan); self.vC = np.full(self.v.shape, np.nan)
        lados = {'esquerda': ('u', (0, slice(None))), 'direita': ('u', (nx, slice(None))),
                 'inferior': ('v', (slice(None), 0)), 'superior': ('v', (slice(None), ny))}
        for lado, (comp, sl) in lados.items():
            bc = self.bc[lado]
            kind, base, Uc, Cin, out, b = ((self.ukind, self.ubase, self.uUc, self.uC, self.uout, self.ub)
                                           if comp == 'u' else
                                           (self.vkind, self.vbase, self.vUc, self.vC, self.vout, self.vb))
            m = b[sl]
            if isinstance(bc, Entrada):
                kind[sl] = np.where(m, 1, kind[sl])
                base[sl] = np.where(m, -out[sl] * bc.un, 0.0)
                Cin[sl] = np.where(m, 0.0 if bc.C is None else bc.C, np.nan)
            elif isinstance(bc, Saida):
                kind[sl] = np.where(m, 2, kind[sl])
                Uc[sl] = bc.Uc
        for a in self.aberturas:
            for f, kind, base, Cin, out, b in ((a.fu, self.ukind, self.ubase, self.uC, self.uout, self.ub),
                                               (a.fv, self.vkind, self.vbase, self.vC, self.vout, self.vb)):
                if len(f) == 0:
                    continue
                i, j = f[:, 0], f[:, 1]
                if not b[i, j].all():
                    raise ValueError(f'abertura {a.nome!r}: há faces que não estão na borda do fluido')
                kind[i, j] = 1
                base[i, j] = -out[i, j] * a.un
                if a.un > 0:
                    Cin[i, j] = 0.0 if a.C is None else a.C
        # vizinho interno das faces de saída (para a condição convectiva)
        self._out_u = np.argwhere(self.ukind == 2)
        self._out_v = np.argwhere(self.vkind == 2)

    # ----------------------------------------------------------------- matrizes
    def _lap(self, comp):
        """Laplaciano (vezes h²) nas faces abertas de uma componente. Vizinho na direção normal
        fora das faces abertas = face de contorno (valor conhecido); vizinho tangencial fechado =
        célula fantasma u_g = a u_P + b (parede, simetria...) — bordas internas da máscara são
        paredes paradas."""
        if comp == 'u':
            open_, axis_n = self.uo, 0
            tang = {-1: _tangencial(self.bc['inferior']), 1: _tangencial(self.bc['superior'])}
        else:
            open_, axis_n = self.vo, 1
            tang = {-1: _tangencial(self.bc['esquerda']), 1: _tangencial(self.bc['direita'])}
        idx = -np.ones(open_.shape, int)
        idx[open_] = np.arange(open_.sum())
        P = np.argwhere(open_)
        n = len(P)
        rows, cols, vals = [], [], []
        diag, bt = np.zeros(n), np.zeros(n)
        known = []
        for ax in (0, 1):
            for s in (-1, 1):
                Q = P.copy(); Q[:, ax] += s
                inside = (Q[:, ax] >= 0) & (Q[:, ax] < open_.shape[ax])
                k = np.full(n, -1); k[inside] = idx[Q[inside, 0], Q[inside, 1]]
                inner = k >= 0
                rows.append(np.nonzero(inner)[0]); cols.append(k[inner]); vals.append(np.ones(inner.sum()))
                diag -= 1.0
                if ax == axis_n:                       # face de contorno: valor conhecido
                    r = np.nonzero(~inner)[0]
                    known.append(np.c_[r, Q[r]])
                else:
                    a, b = tang[s]
                    edge, interior = ~inside, ~inner & inside
                    diag[edge] += a; bt[edge] += b
                    diag[interior] -= 1.0              # borda da máscara: parede parada
        A = sp.csr_matrix((np.concatenate(vals + [diag]),
                           (np.concatenate(rows + [np.arange(n)]), np.concatenate(cols + [np.arange(n)]))),
                          shape=(n, n)) / self.h ** 2
        kn = np.vstack(known) if known else np.zeros((0, 3), int)
        return A, kn[:, 0], (kn[:, 1], kn[:, 2]), bt

    def _build(self):
        dt, nu, h, w = self.dt, self.nu, self.h, self.fluido
        self.Au, self.kru, self.kiu, self.btu = self._lap('u')
        self.Av, self.krv, self.kiv, self.btv = self._lap('v')
        I = sp.identity
        self.lu_u = spla.splu((I(self.Au.shape[0]) - 0.5 * dt * nu * self.Au).tocsc())
        self.lu_v = spla.splu((I(self.Av.shape[0]) - 0.5 * dt * nu * self.Av).tocsc())
        # Poisson de φ nas células de fluido: Neumann nas faces de contorno com velocidade
        # conhecida, Dirichlet (φ = 0 na face) nas saídas
        idx = -np.ones(w.shape, int); idx[w] = np.arange(w.sum())
        cells = np.argwhere(w)
        ci, cj = cells[:, 0], cells[:, 1]
        rows, cols, vals, diag = [], [], [], np.zeros(len(cells))
        for di, dj, op, kd in ((1, 0, self.uo[1:], self.ukind[1:]), (-1, 0, self.uo[:-1], self.ukind[:-1]),
                               (0, 1, self.vo[:, 1:], self.vkind[:, 1:]), (0, -1, self.vo[:, :-1], self.vkind[:, :-1])):
            o = op[ci, cj]
            r = np.nonzero(o)[0]
            rows.append(r); cols.append(idx[ci[r] + di, cj[r] + dj]); vals.append(np.ones(len(r)))
            diag[o] -= 1.0
            diag[kd[ci, cj] == 2] -= 2.0
        n = len(cells)
        M = sp.csr_matrix((np.concatenate(vals + [diag]),
                           (np.concatenate(rows + [np.arange(n)]), np.concatenate(cols + [np.arange(n)]))),
                          shape=(n, n)).tolil()
        self.pin = None
        if not ((self.ukind == 2).any() or (self.vkind == 2).any()):
            self.pin = 0                               # domínio fechado: fixa φ numa célula
            M.rows[0] = [0]; M.data[0] = [1.0]
        self.lu_p = spla.splu(M.tocsc())
        self.cidx = idx

    # --------------------------------------------------------------- contorno
    def _known(self, comp, t):
        """Contribuição dos valores de contorno conhecidos ao laplaciano (vezes 1/h²)."""
        if comp == 'u':
            K = np.zeros(self.Au.shape[0]); np.add.at(K, self.kru, self.u[self.kiu]); K += self.rampa(t) * self.btu
        else:
            K = np.zeros(self.Av.shape[0]); np.add.at(K, self.krv, self.v[self.kiv]); K += self.rampa(t) * self.btv
        return K / self.h ** 2

    def _contorno(self, t):
        """Valores das faces de contorno no instante t (prescritas e saídas convectivas)."""
        r, dt, h = self.rampa(t), self.dt, self.h
        m = self.ukind == 1; self.u[m] = r * self.ubase[m]
        m = self.vkind == 1; self.v[m] = r * self.vbase[m]
        if len(self._out_u):
            i, j = self._out_u.T
            ii = i - self.uout[i, j].astype(int)       # face interna vizinha
            self.u[i, j] -= dt * self.uUc[i, j] * (self.u[i, j] - self.u[ii, j]) / h
        if len(self._out_v):
            i, j = self._out_v.T
            jj = j - self.vout[i, j].astype(int)
            self.v[i, j] -= dt * self.vUc[i, j] * (self.v[i, j] - self.v[i, jj]) / h

    # --------------------------------------------------------------- convecção
    def _estendidos(self, t):
        """u e v com 2 camadas de células fantasmas em volta (só para a convecção)."""
        nx, ny, r = self.nx, self.ny, self.rampa(t)
        E = np.zeros((nx + 5, ny + 4)); E[2:-2, 2:-2] = self.u
        F = np.zeros((nx + 4, ny + 5)); F[2:-2, 2:-2] = self.v
        # direção normal: antes da face de contorno, extrapola (entrada/saída) ou espelha (parede)
        for lado, a0, a1, src0, src1 in (('esquerda', 1, 0, 3, 4), ('direita', -2, -1, -4, -5)):
            if isinstance(self.bc[lado], (Entrada, Saida)):
                E[a0, 2:-2] = E[a1, 2:-2] = E[2 if a0 > 0 else -3, 2:-2]
            else:
                E[a0, 2:-2], E[a1, 2:-2] = -E[src0, 2:-2], -E[src1, 2:-2]
        for lado, a0, a1, src0, src1 in (('inferior', 1, 0, 3, 4), ('superior', -2, -1, -4, -5)):
            if isinstance(self.bc[lado], (Entrada, Saida)):
                F[2:-2, a0] = F[2:-2, a1] = F[2:-2, 2 if a0 > 0 else -3]
            else:
                F[2:-2, a0], F[2:-2, a1] = -F[2:-2, src0], -F[2:-2, src1]
        # direção tangencial: u_g = a u_P + b (espelhado em relação à face)
        for lado, a0, a1, src0, src1 in (('inferior', 1, 0, 2, 3), ('superior', -2, -1, -3, -4)):
            a, b = _tangencial(self.bc[lado]); b *= r
            E[:, a0], E[:, a1] = a * E[:, src0] + b, a * E[:, src1] + b
        for lado, a0, a1, src0, src1 in (('esquerda', 1, 0, 2, 3), ('direita', -2, -1, -3, -4)):
            a, b = _tangencial(self.bc[lado]); b *= r
            F[a0], F[a1] = a * F[src0] + b, a * F[src1] + b
        return E, F

    def _conv(self, t):
        """-div(u u) nas faces u abertas e -div(u v) nas faces v abertas (forma conservativa)."""
        nx, ny, h, sc = self.nx, self.ny, self.h, self.esquema
        E, F = self._estendidos(t)
        # --- momento x: fluxos em x nos centros das células e em y nos cantos
        L, R, LL, RR = E[2:nx + 2, 2:-2], E[3:nx + 3, 2:-2], E[1:nx + 1, 2:-2], E[4:nx + 4, 2:-2]
        a = 0.5 * (L + R)
        Fx = a * _quick(L, R, LL, RR, a, sc)                                   # (nx, ny)
        L, R, LL, RR = E[2:-2, 1:ny + 2], E[2:-2, 2:ny + 3], E[2:-2, 0:ny + 1], E[2:-2, 3:ny + 4]
        a = 0.5 * (F[1:nx + 2, 2:ny + 3] + F[2:nx + 3, 2:ny + 3])               # v nos cantos
        q = _quick(L, R, LL, RR, a, sc)
        q[:, [0, -1]] = 0.5 * (L + R)[:, [0, -1]]                              # cantos na borda
        Fy = a * q                                                            # (nx+1, ny+1)
        Cu = -((Fx[1:] - Fx[:-1]) + (Fy[:, 1:] - Fy[:, :-1])[1:-1]) / h        # faces 1..nx-1
        # --- momento y
        L, R, LL, RR = F[2:-2, 2:ny + 2], F[2:-2, 3:ny + 3], F[2:-2, 1:ny + 1], F[2:-2, 4:ny + 4]
        a = 0.5 * (L + R)
        Gy = a * _quick(L, R, LL, RR, a, sc)                                   # (nx, ny)
        L, R, LL, RR = F[1:nx + 2, 2:-2], F[2:nx + 3, 2:-2], F[0:nx + 1, 2:-2], F[3:nx + 4, 2:-2]
        a = 0.5 * (E[2:nx + 3, 1:ny + 2] + E[2:nx + 3, 2:ny + 3])               # u nos cantos
        q = _quick(L, R, LL, RR, a, sc)
        q[[0, -1]] = 0.5 * (L + R)[[0, -1]]
        Gx = a * q                                                            # (nx+1, ny+1)
        Cv = -((Gx[1:] - Gx[:-1])[:, 1:-1] + (Gy[:, 1:] - Gy[:, :-1])) / h     # faces 1..ny-1
        return Cu[self.uo[1:-1]], Cv[self.vo[:, 1:-1]]

    # ------------------------------------------------------------------- passo
    def iterate(self):
        """Um passo de tempo (nome exigido por control.run_loop)."""
        dt, h, nu, t = self.dt, self.h, self.nu, self.t
        Cu, Cv = self._conv(t)
        if self.prev is None:
            self.prev = (Cu, Cv)                      # Euler no 1º passo
        Au_, Av_ = 1.5 * Cu - 0.5 * self.prev[0], 1.5 * Cv - 0.5 * self.prev[1]
        self.prev = (Cu, Cv)
        u0, v0 = self.u.copy(), self.v.copy()
        uo_n, vo_n = self.u[self.uo], self.v[self.vo]
        Lu0 = self.Au @ uo_n + self._known('u', t)
        Lv0 = self.Av @ vo_n + self._known('v', t)
        self._contorno(t + dt)
        gpx = ((self.p[1:] - self.p[:-1]) / h)[self.uo[1:-1]]
        gpy = ((self.p[:, 1:] - self.p[:, :-1]) / h)[self.vo[:, 1:-1]]
        ru = uo_n + dt * (Au_ - gpx) + 0.5 * dt * nu * (Lu0 + self._known('u', t + dt))
        rv = vo_n + dt * (Av_ - gpy) + 0.5 * dt * nu * (Lv0 + self._known('v', t + dt))
        self.u[self.uo] = self.lu_u.solve(ru)
        self.v[self.vo] = self.lu_v.solve(rv)
        if self.corpo is not None:                    # fronteira imersa: u** = (1 - α) u*
            self.forca = (float((self.au * self.u).sum() * h * h / dt),
                          float((self.av * self.v).sum() * h * h / dt))
            self.u *= 1.0 - self.au
            self.v *= 1.0 - self.av
        # projeção
        w = self.fluido
        rhs = (self.divergence() / dt)[w] * h * h
        if self.pin is not None:
            rhs[self.pin] = 0.0
        phi = np.zeros_like(self.p)
        phi[w] = self.lu_p.solve(rhs)
        self.u[1:-1][self.uo[1:-1]] -= dt * ((phi[1:] - phi[:-1]) / h)[self.uo[1:-1]]
        self.v[:, 1:-1][self.vo[:, 1:-1]] -= dt * ((phi[:, 1:] - phi[:, :-1]) / h)[self.vo[:, 1:-1]]
        if len(self._out_u):                          # saída: φ = 0 na face (fantasma -φ_P)
            i, j = self._out_u.T
            o = self.uout[i, j]
            ic = np.where(o > 0, i - 1, i)
            self.u[i, j] += dt * 2.0 * phi[ic, j] * o / h
        if len(self._out_v):
            i, j = self._out_v.T
            o = self.vout[i, j]
            jc = np.where(o > 0, j - 1, j)
            self.v[i, j] += dt * 2.0 * phi[i, jc] * o / h
        self.p += phi
        self.res = (float(np.abs(self.u - u0)[self.uo].max(initial=0.0) / dt),
                    float(np.abs(self.v - v0)[self.vo].max(initial=0.0) / dt))
        if self.kappa is not None:                    # escalar, em subpassos pelo CFL
            umax = max(np.abs(self.u).max(), np.abs(self.v).max(), 1e-12)
            lim = 0.4 * h / umax
            if self.kappa > 0:
                lim = min(lim, 0.2 * h * h / self.kappa)
            self.nsub = max(1, int(np.ceil(dt / lim)))
            for _ in range(self.nsub):
                self._escalar(dt / self.nsub)
        self.t += dt
        self.iter += 1
        if self.tol is not None and self.iter > 10 and max(self.res) < self.tol:
            self.converged = True
        for cb in self.callbacks:
            cb(self)
        self.residuos.append((self.iter, *self.res, float(np.abs(self.divergence()[w]).max())))
        vals = self.history_fn(self) if self.history_fn else self.residuos[-1][1:]
        self.history.append((self.iter, *vals))
        if not np.isfinite(self.res[0]):
            raise FloatingPointError(f'solução divergiu no passo {self.iter} (t = {self.t:g}); reduza dt')

    step = iterate

    def run(self, n_steps, monitor=None, control=None):
        """Avança n_steps passos (ou até convergir, com tol). monitor: ConvergenceMonitor."""
        if monitor is None:
            from monitor import ConvergenceMonitor
            monitor = ConvergenceMonitor(self.history_names, tol=self.tol, report=max(1, n_steps // 20))
        return run_loop(self, self.iter + n_steps, monitor, control)

    # ------------------------------------------------------------------ escalar
    def _face_tvd(self, C, F, axis):
        """C nas faces internas ao longo de axis (limitador de van Leer); upwind sem o vizinho
        a montante-montante."""
        Cm = np.moveaxis(C, axis, 0); Fm = np.moveaxis(F, axis, 0)[1:-1]
        wm = np.moveaxis(self.fluido, axis, 0)
        L, R = Cm[:-1], Cm[1:]
        z = np.zeros_like(Cm[:1])
        LL, RR = np.vstack([z, Cm[:-2]]), np.vstack([Cm[2:], z])
        zb = np.zeros_like(wm[:1])
        wLL, wRR = np.vstack([zb, wm[:-2]]), np.vstack([wm[2:], zb])

        def lim(Cu, Cuu, Cd, ok):
            d = Cd - Cu
            r = np.where(np.abs(d) > 1e-30, (Cu - Cuu) / np.where(np.abs(d) > 1e-30, d, 1.0), 0.0)
            psi = np.where(ok, (r + np.abs(r)) / (1 + np.abs(r)), 0.0)
            return Cu + 0.5 * psi * d
        Cf = np.where(Fm >= 0, lim(L, LL, R, wLL), lim(R, RR, L, wRR))
        return np.moveaxis(Cf, 0, axis)

    def _escalar(self, dt):
        """Advecção (TVD) + difusão explícitas do escalar; entradas com C prescrito (advecção +
        difusão pela meia célula), saídas só com advecção, paredes com fluxo nulo."""
        h, k, C = self.h, self.kappa, self.C
        fx = np.zeros_like(self.u); fy = np.zeros_like(self.v)        # fluxo × h em +x, +y
        fx[1:-1] = (self.u[1:-1] * self._face_tvd(C, self.u, 0) - k * (C[1:] - C[:-1]) / h) * h
        fy[:, 1:-1] = (self.v[:, 1:-1] * self._face_tvd(C, self.v, 1) - k * (C[:, 1:] - C[:, :-1]) / h) * h
        fx[~self.uo] = 0.0; fy[~self.vo] = 0.0
        Cl = np.zeros_like(self.u); Cl[1:] = C
        Cr = np.zeros_like(self.u); Cr[:-1] = C
        Cs = np.zeros_like(self.v); Cs[:, 1:] = C
        Cn = np.zeros_like(self.v); Cn[:, :-1] = C
        ent_tot = sai_tot = 0.0
        for f, vel, Cin, CL, CR, out in ((fx, self.u, self.uC, Cl, Cr, self.uout),
                                         (fy, self.v, self.vC, Cs, Cn, self.vout)):
            CP = np.where(out > 0, CL, CR)                           # célula de fluido
            ent = ~np.isnan(Cin) & (vel * out < 0)
            Ci = np.nan_to_num(Cin)
            flux_ent = vel * Ci * h - k * (Ci - CP) / (0.5 * h) * h * out
            sai = (out != 0) & ~ent & (vel * out > 0)
            f[ent] = flux_ent[ent]
            f[sai] = (vel * CP * h)[sai]
            ent_tot -= np.sum((flux_ent * out)[ent])
            sai_tot += np.sum((vel * CP * h * out)[sai])
        dC = -((fx[1:] - fx[:-1]) + (fy[:, 1:] - fy[:, :-1])) / h ** 2
        self.C = np.where(self.fluido, C + dt * dC, 0.0)
        self.balanco['entrada'] += dt * ent_tot
        self.balanco['saida'] += dt * sai_tot

    # --------------------------------------------------------- estado / pós
    def get_state(self):
        st = {'u': self.u, 'v': self.v, 'p': self.p, 'C': self.C, 't': np.array(self.t),
              'residuos': np.asarray(self.residuos, dtype=float).reshape(-1, 4)}
        if self.prev is not None:
            st['prev_u'], st['prev_v'] = self.prev
        return st

    def set_state(self, st):
        for k in ('u', 'v', 'p'):
            if st[k].shape != getattr(self, k).shape:
                raise ValueError(f'checkpoint com malha diferente: {k} {st[k].shape}')
        self.u, self.v, self.p = (np.array(st[k], dtype=float) for k in ('u', 'v', 'p'))
        if 'C' in st:
            self.C = np.array(st['C'], dtype=float)
        self.t = float(st.get('t', 0.0))
        self.prev = (np.array(st['prev_u']), np.array(st['prev_v'])) if 'prev_u' in st else None
        if 'residuos' in st:
            self.residuos = [(int(r[0]), *r[1:]) for r in np.asarray(st['residuos']).tolist()]

    def divergence(self):
        return ((self.u[1:] - self.u[:-1]) + (self.v[:, 1:] - self.v[:, :-1])) / self.h

    def cell_velocity(self):
        return 0.5 * (self.u[:-1] + self.u[1:]), 0.5 * (self.v[:, :-1] + self.v[:, 1:])

    def vorticity(self):
        """ω = dv/dx - du/dy nos cantos internos (x0 + i h, y0 + j h), 1 <= i < nx, 1 <= j < ny."""
        h = self.h
        return (self.v[1:, 1:-1] - self.v[:-1, 1:-1]) / h - (self.u[1:-1, 1:] - self.u[1:-1, :-1]) / h

    def stream_function(self):
        """ψ nos vértices: ∫ u dy a partir da borda inferior (ψ = 0 lá)."""
        psi = np.zeros((self.nx + 1, self.ny + 1))
        psi[:, 1:] = np.cumsum(self.u, axis=1) * self.h
        return psi

    def interp_cells(self, f, x, y):
        """Interpolação bilinear de um campo dos centros das células nos pontos (x, y)."""
        from scipy.ndimage import map_coordinates
        ix = (np.asarray(x) - self.x0) / self.h - 0.5
        iy = (np.asarray(y) - self.y0) / self.h - 0.5
        return map_coordinates(f, [ix, iy], order=1, mode='nearest')

    def massa(self):
        """∫ C dA nas células de fluido."""
        return float(self.C[self.fluido].sum() * self.h ** 2)

    def area(self):
        return float(self.fluido.sum() * self.h ** 2)

    def describe(self):
        bcs = ', '.join(f'{k}: {v!r}' for k, v in self.bc.items())
        return (f'{self.nx} x {self.ny} células de h = {self.h:.4g} ({int(self.fluido.sum())} de fluido), '
                f'dt = {self.dt:.4g}, ν = {self.nu:.4g}, convecção {self.esquema}; {bcs}')
