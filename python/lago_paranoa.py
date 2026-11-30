"""
Lago Paranoá (DF): dispersão de um poluente — caso do solver único (solver2d.py)
---------------------------------------------------------------------------------
O caso `paranoa` do Cordel (https://github.com/lucianonoleto79/cordel, casos/paranoa.py):
Navier–Stokes 2D no plano horizontal (médio na vertical, profundidade uniforme H, sem
superfície livre) + advecção-difusão de C/C0, resolvidos pelo Solver2D numa malha cartesiana
uniforme do gerador (mesh2d.uniform_rect) recortada pela máscara do lago.
  - geometria: contorno do OpenStreetMap usado pelo Cordel (dados/paranoa_contorno.json, UTM 23S,
    © OpenStreetMap contributors, ODbL); são fluidas as células cujo centro está dentro do
    polígono (maior região conexa);
  - entradas: fozes dos cinco afluentes, velocidade normal uniforme nas faces de contorno a até
    R_ENTRADA da foz, com vazão Q/H exata; C = 1 no Riacho Fundo, C = 0 nos demais;
  - saída: barragem, vazão prescrita igual à soma das entradas (faces a até R_SAIDA);
  - margens: paredes (u = v = 0, ∂C/∂n = 0); vazões com rampa de 0 ao nominal em 1 dia.
Parâmetros ILUSTRATIVOS, não calibrados (ver o Cordel): sem vento, Coriolis, atrito de fundo,
batimetria nem estratificação.

    python python/lago_paranoa.py --apenas-dominio
    python python/lago_paranoa.py --apenas-malha
    python python/lago_paranoa.py --dias 7          (h = 80 m, dt = 1800 s)
    python python/lago_paranoa.py --dias 365

Saída em results/solver2d_paranoa_<dias>d_h<h>/.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy import ndimage

from casefiles import CaseDir
from control import run_loop
from mesh2d import report_to_case, uniform_rect
from monitor import ConvergenceMonitor
from solver2d import Abertura, Solver2D

REPO = Path(__file__).resolve().parent.parent
CONTORNO = REPO / 'python' / 'dados' / 'paranoa_contorno.json'
H = 12.0                    # profundidade uniforme (m)
VAZOES = dict(bananal=1.5, torto=2.0, riacho_fundo=2.5, gama=2.0, cabeca_de_veado=0.5)  # m³/s
FONTE = 'riacho_fundo'
NU, KAPPA = 0.1, 0.1        # viscosidade e difusividade horizontais (m²/s)
R_ENTRADA, R_SAIDA = 150.0, 250.0
DIA = 86400.0
RAMPA = 1.0 * DIA
SONDAS = {'Braço do Riacho Fundo': (190037.6, 8246848.2), 'Braço Sul': (194857.4, 8247468.7),
          'Corpo central': (197561.2, 8250827.5), 'Braço Norte': (195427.9, 8255268.4),
          'Barragem': (200550.9, 8251932.0)}


def rampa(t):
    return 0.5 * (1 - np.cos(np.pi * min(t / RAMPA, 1.0)))


def malha(h=80.0):
    """Malha do gerador: cartesiana uniforme de passo h cobrindo o lago com 2 células de folga."""
    anel = np.array(json.load(open(CONTORNO))['contorno'], float)
    lo, hi = anel.min(0) - 2 * h, anel.max(0) + 2 * h
    NX, NY = (np.ceil((hi - lo) / h)).astype(int)
    return uniform_rect(lo[0], lo[1], h, int(NX), int(NY), name=f'paranoa_h{h:g}')


def mascara(mesh, anel):
    """Células cujo centro está dentro do contorno (só a maior região conexa)."""
    from matplotlib.path import Path as MPath
    xc, yc = 0.5 * (mesh.xf[1:] + mesh.xf[:-1]), 0.5 * (mesh.yf[1:] + mesh.yf[:-1])
    XX, YY = np.meshgrid(xc, yc, indexing='ij')
    wet = MPath(anel).contains_points(np.column_stack([XX.ravel(), YY.ravel()])).reshape(XX.shape)
    lab, n = ndimage.label(wet)
    if n > 1:
        wet = lab == (np.argmax(np.bincount(lab.ravel())[1:]) + 1)
    return wet


def montar(h=80.0, dt=1800.0, nu=NU, kappa=KAPPA):
    D = json.load(open(CONTORNO))
    anel = np.array(D['contorno'], float)
    m = malha(h)
    wet = mascara(m, anel)
    x0, y0 = m.xf[0], m.yf[0]
    xc, yc = 0.5 * (m.xf[1:] + m.xf[:-1]), 0.5 * (m.yf[1:] + m.yf[:-1])
    # faces na borda do lago (fluido de um lado só) e seus centros
    wl = np.zeros((len(xc) + 1, len(yc)), bool); wr = np.zeros_like(wl); wl[1:], wr[:-1] = wet, wet
    ws = np.zeros((len(xc), len(yc) + 1), bool); wn = np.zeros_like(ws); ws[:, 1:], wn[:, :-1] = wet, wet
    bu, bv = np.argwhere(wl ^ wr), np.argwhere(ws ^ wn)
    cent = np.vstack([np.c_[x0 + bu[:, 0] * h, yc[bu[:, 1]]], np.c_[xc[bv[:, 0]], y0 + bv[:, 1] * h]])

    def faces(p, r):
        k0 = np.argmin(np.hypot(*(cent - p).T))
        sel = np.hypot(*(cent - cent[k0]).T) <= r
        return bu[sel[:len(bu)]], bv[sel[len(bu):]], float(np.hypot(*(cent[k0] - p)))

    aberturas, info = [], {}
    for nome, Q in VAZOES.items():
        fu, fv, d = faces(np.array(D['entradas'][nome]), R_ENTRADA)
        un = Q / H / (h * (len(fu) + len(fv)))
        aberturas.append(Abertura(fu, fv, un, C=1.0 if nome == FONTE else 0.0, nome=nome))
        info[nome] = dict(Q=Q, U=un, dist=d, C=1.0 if nome == FONTE else 0.0)
    fu, fv, d = faces(np.array(D['saida']), R_SAIDA)
    Qs = sum(VAZOES.values())
    us = Qs / H / (h * (len(fu) + len(fv)))
    aberturas.append(Abertura(fu, fv, -us, nome='barragem'))
    info['barragem'] = dict(Q=Qs, U=us, dist=d, C=None)
    s = Solver2D(m, nu=nu, dt=dt, fluido=wet, aberturas=aberturas, kappa=kappa, esquema='central', rampa=rampa)
    s.anel, s.entradas, s.info = anel, D['entradas'], info
    s.sondas = {k: celula(s, p) for k, p in SONDAS.items()}
    s.snaps, s.dias, s.serie = {}, (), []
    s.history_fn = lambda s: (s.C[s.sondas['Braço do Riacho Fundo']], s.massa() / s.area(),
                              float(np.abs(s.divergence()[s.fluido]).max() * s.dt))
    s.history_names = ['C sonda RF', 'C média', 'max|div|dt']
    s.callbacks.append(_registra)
    return s


def celula(s, p):
    """Célula de fluido mais próxima do ponto p."""
    XX, YY = np.meshgrid(s.xc, s.yc, indexing='ij')
    d = np.hypot(XX - p[0], YY - p[1])
    d[~s.fluido] = np.inf
    return np.unravel_index(np.argmin(d), d.shape)


def _registra(s):
    for d in s.dias:
        if d not in s.snaps and s.t >= d * DIA - 1e-6:
            s.snaps[d] = s.C.copy()
    s.serie.append((s.t, s.massa(), *[s.C[i, j] for i, j in s.sondas.values()]))


def vazao_saida(s):
    a = next(a for a in s.aberturas if a.nome == 'barragem')
    q = sum(s.u[i, j] * s.uout[i, j] for i, j in a.fu) + sum(s.v[i, j] * s.vout[i, j] for i, j in a.fv)
    return q * s.h * H


# ----------------------------------------------------------------------- figuras
def _contorno(ax, s):
    a = np.vstack([s.anel, s.anel[:1]]) / 1e3
    ax.plot(a[:, 0], a[:, 1], color='#0b0b0b', lw=0.7)
    ax.set_aspect('equal'); ax.set_xlabel('x UTM 23S (km)'); ax.set_ylabel('y UTM 23S (km)')


def _ext(s):
    return np.array([s.xf[0], s.xf[-1], s.yf[0], s.yf[-1]]) / 1e3


def plot_dominio(s, fname):
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(9, 9))
    ax.imshow(np.where(s.fluido, 1.0, np.nan).T, origin='lower', extent=_ext(s), cmap='Blues', vmin=0, vmax=4)
    _contorno(ax, s)
    for a in s.aberturas:
        pts = np.array([(s.xf[i], s.yc[j]) for i, j in a.fu] + [(s.xc[i], s.yf[j]) for i, j in a.fv]) / 1e3
        c = '#eb6834' if a.nome == 'barragem' else ('#e87ba4' if a.nome == FONTE else '#2a78d6')
        ax.plot(pts[:, 0], pts[:, 1], 's', color=c, ms=5)
        i = s.info[a.nome]
        rot = (f"barragem: Q = {i['Q']:g} m³/s (saída prescrita)" if a.nome == 'barragem' else
               f"{a.nome.replace('_', ' ')}: Q = {i['Q']:g} m³/s, C = {i['C']:g}")
        ax.annotate(rot, pts[0], textcoords='offset points', xytext=(8, 6), fontsize=8)
    for nome, (i, j) in s.sondas.items():
        ax.plot(s.xc[i] / 1e3, s.yc[j] / 1e3, 'D', color='#1baf7a', mec='white', ms=7)
        ax.annotate(nome, (s.xc[i] / 1e3, s.yc[j] / 1e3), textcoords='offset points', xytext=(6, -10), fontsize=8)
    ax.text(0.02, 0.62, f"margens: Parede (u = v = 0), ∂C/∂n = 0\nH = {H:g} m, ν = {s.nu:g} m²/s, κ = {s.kappa:g} m²/s\n"
            "vazões: rampa de 0 ao nominal em 1 dia\ncondição inicial: lago parado, C = 0\n"
            "células fluidas: centro dentro do contorno", transform=ax.transAxes, fontsize=8, va='top')
    ax.set_title('Lago Paranoá — domínio e condições de contorno (solver2d)\n'
                 '(contorno: © OpenStreetMap contributors, ODbL)')
    fig.savefig(fname, dpi=130, bbox_inches='tight'); plt.close(fig)


def plot_malha(s, fname):
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 2, figsize=(14, 7))
    for ax, zoom in zip(axs, (None, s.entradas[FONTE])):
        if zoom is None:
            i0, i1, j0, j1 = 0, s.nx, 0, s.ny
        else:
            ic, jc = celula(s, zoom)
            i0, i1, j0, j1 = max(ic - 12, 0), min(ic + 13, s.nx), max(jc - 9, 0), min(jc + 10, s.ny)
        ax.pcolormesh(s.xf[i0:i1 + 1] / 1e3, s.yf[j0:j1 + 1] / 1e3, np.where(s.fluido[i0:i1, j0:j1], 1.0, np.nan).T,
                      cmap='Blues', vmin=0, vmax=3, edgecolors='#5f5e5a' if zoom is not None else 'none', lw=0.3)
        _contorno(ax, s)
        ax.set_xlim(s.xf[i0] / 1e3, s.xf[i1] / 1e3); ax.set_ylim(s.yf[j0] / 1e3, s.yf[j1] / 1e3)
        if zoom is not None:
            a = next(a for a in s.aberturas if a.nome == FONTE)
            for i, j in a.fu:
                ax.plot([s.xf[i] / 1e3] * 2, [s.yf[j] / 1e3, s.yf[j + 1] / 1e3], color='#e87ba4', lw=3)
            for i, j in a.fv:
                ax.plot([s.xf[i] / 1e3, s.xf[i + 1] / 1e3], [s.yf[j] / 1e3] * 2, color='#e87ba4', lw=3)
            ax.set_title('Foz do Riacho Fundo: faces de entrada (rosa)')
        else:
            ax.set_title(f'Malha (mesh2d): {s.nx} × {s.ny} células de {s.h:g} m, {s.fluido.sum()} no lago')
    fig.tight_layout(); fig.savefig(fname, dpi=130); plt.close(fig)


def plot_resultados(s, fname):
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, LogNorm
    azul = LinearSegmentedColormap.from_list('azul', ['#f4f8fd', '#cde2fb', '#9ec5f4', '#6da7ec',
                                                      '#3987e5', '#256abf', '#184f95', '#0d366b'])
    snaps = dict(sorted(s.snaps.items())) or {round(s.t / DIA, 2): s.C}
    fig, axs = plt.subplots(2, len(snaps), figsize=(4.2 * len(snaps), 9), squeeze=False)
    ic, jc = celula(s, s.entradas[FONTE])
    zx = s.xc[ic] / 1e3 + np.array([-0.6, 3.4]); zy = s.yc[jc] / 1e3 + np.array([-1.2, 2.0])
    for k, (d, C) in enumerate(snaps.items()):
        for row, (xl, yl) in enumerate(((None, None), (zx, zy))):
            ax = axs[row, k]
            im = ax.imshow(np.ma.masked_where(~s.fluido, np.clip(C, 1e-5, 1)).T, origin='lower', extent=_ext(s),
                           norm=LogNorm(1e-4, 1), cmap=azul)
            _contorno(ax, s)
            if xl is not None:
                ax.set_xlim(*xl); ax.set_ylim(*yl)
            ax.set_title(f'{d:g} dias' + (' (foz do Riacho Fundo)' if xl is not None else ''), fontsize=10)
    fig.colorbar(im, ax=axs.ravel().tolist(), shrink=0.6, label='C/C0 (escala log)')
    fig.suptitle('solver2d: poluente lançado pelo Riacho Fundo (C/C0 = 1 na foz)')
    fig.savefig(fname, dpi=130, bbox_inches='tight'); plt.close(fig)


# -------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description='Lago Paranoá — poluente com o solver único 2D')
    ap.add_argument('--dias', type=float, default=7.0)
    ap.add_argument('--h', type=float, default=80.0, help='tamanho da célula (m)')
    ap.add_argument('--dt', type=float, default=1800.0, help='passo de tempo (s)')
    ap.add_argument('--nu', type=float, default=NU)
    ap.add_argument('--kappa', type=float, default=KAPPA)
    ap.add_argument('--report', type=int, default=1, help='imprime a cada N passos (padrão: todos)')
    ap.add_argument('--apenas-dominio', action='store_true')
    ap.add_argument('--apenas-malha', action='store_true')
    ap.add_argument('--out', default=str(REPO / 'results'))
    a = ap.parse_args()
    nome = f'solver2d_paranoa_{a.dias:g}d_h{a.h:g}' + (f'_k{a.kappa:g}' if a.kappa != KAPPA else '') \
        + (f'_nu{a.nu:g}' if a.nu != NU else '')
    cd = CaseDir(a.out, nome)
    cd.announce()
    t0 = time.perf_counter()
    s = montar(a.h, a.dt, a.nu, a.kappa)
    t_montagem = time.perf_counter() - t0
    print(f'  malha {s.nx} x {s.ny}, {s.fluido.sum()} células no lago ({s.area() / 1e6:.2f} km²), '
          f'montagem {t_montagem:.1f} s')
    for ab in s.aberturas:
        i = s.info[ab.nome]
        print(f"     {ab.nome:16s} Q = {i['Q']:4.1f} m³/s, {len(ab.fu) + len(ab.fv)} faces, "
              f"U = {i['U'] * 100:.3f} cm/s (foz a {i['dist']:.0f} m da face)")
    plot_dominio(s, cd.dominio)
    if a.apenas_dominio:
        return
    plot_malha(s, cd.malha)
    report_to_case(s.mesh, cd.root, active=s.fluido, active_label='no lago (molhadas)')
    if a.apenas_malha:
        return
    n = int(round(a.dias * DIA / a.dt))
    s.dias = [d for d in (1, 2, 4, 7, 14, 30, 90, 180, 365) if d <= a.dias + 1e-9]
    mon = ConvergenceMonitor(s.history_names, report=a.report, logy=False, ylabel='valor', dt=a.dt / DIA,
                             plot_file=cd.convergencia, title='Lago Paranoá — solver2d (t em dias)')
    run_loop(s, n, mon)
    S = np.array(s.serie)
    b = s.balanco
    bal = (s.massa() + b['saida'] - b['entrada']) / max(b['entrada'], 1e-30)
    print(f'  t = {s.t / DIA:.2f} dias, {s.iter} passos de {a.dt:g} s (subpassos do escalar: {s.nsub}), {s.seconds:.1f} s')
    print(f'  vazão na barragem = {vazao_saida(s):.3f} m³/s (soma das entradas {sum(VAZOES.values()):.2f})')
    print(f"  poluente: C/C0 média {s.massa() / s.area():.4f}; entrou {b['entrada']:.4g} m², saiu {b['saida']:.4g} m²; "
          f'(lago + saída - entrada)/entrada = {bal:+.2e}')
    for (k, _), c in zip(s.sondas.items(), S[-1, 2:]):
        print(f'   C/C0 em {k:22s} = {c:.4f}')
    plot_resultados(s, cd.resultado())
    uc, vc = s.cell_velocity()
    np.savez(cd.campos, x=s.xc, y=s.yc, wet=s.fluido, C=s.C, u=uc, v=vc, p=s.p, serie=S,
             nomes_sondas=list(s.sondas), dt=a.dt, h=a.h, seconds=s.seconds,
             **{f'C_{d:g}d': c for d, c in s.snaps.items()}, **{f'bal_{k}': v for k, v in b.items()})
    cd.save_json(dict(solver='solver2d', lago='Paranoá', h=a.h, dt=a.dt, dias=a.dias, NX=int(s.nx), NY=int(s.ny),
                      cells=int(s.fluido.sum()), iter=s.iter, nsub=s.nsub, seconds=round(s.seconds, 1),
                      seconds_montagem=round(t_montagem, 2), Q_saida=vazao_saida(s), C_media=s.massa() / s.area(),
                      entrada=b['entrada'], saida=b['saida'], balanco_rel=bal,
                      C_min=float(s.C[s.fluido].min()), C_max=float(s.C[s.fluido].max()),
                      sondas={k: float(c) for k, c in zip(s.sondas, S[-1, 2:])}))


if __name__ == '__main__':
    main()
