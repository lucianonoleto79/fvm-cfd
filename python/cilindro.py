"""
Cilindro circular isotérmico em escoamento uniforme — caso do solver único (solver2d.py)
---------------------------------------------------------------------------------------
Cilindro de diâmetro D = 1 na origem, escoamento livre U = 1 em +x, Re = U D / ν.
Domínio retangular [x0, x1] x [y0, y1] (em D) com malha cartesiana uniforme do gerador
(mesh2d.uniform_rect) e o cilindro como fronteira imersa por fração de volume.
    esquerda: Entrada (u = 1, v = 0)     direita: Saida convectiva (p = 0)
    inferior/superior: Simetria (deslizamento livre)
Partida impulsiva (u = 1 fora do corpo) com uma pequena perturbação em v atrás do cilindro
para disparar a emissão de vórtices (esteira de von Kármán).
Resultados: Cd médio, Cl (RMS e amplitude), Strouhal (FFT de Cl), Cp médio na parede e
comprimento da bolha de recirculação (só em escoamento permanente).

    python python/cilindro.py --apenas-dominio
    python python/cilindro.py --apenas-malha
    python python/cilindro.py                       # Re = 100, h = 0,04 (D/25), t = 200
    python python/cilindro.py --h 0.08 --tmax 100   # versão rápida para aula

Saída em results/solver2d_cilindro_Re<Re>_h<h>/.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from casefiles import CaseDir
from control import add_control_args, clear_stale_commands, control_from_args, maybe_resume, save_checkpoint
from mesh2d import report_to_case, uniform_rect
from monitor import ConvergenceMonitor
from solver2d import Cilindro, Entrada, Saida, Simetria, Solver2D

DEFAULT_OUT = Path(__file__).resolve().parent.parent / 'results'
DOMINIO = (-6.0, 16.0, -7.0, 7.0)
CL_AMP_PERMANENTE = 0.02      # abaixo disso Cl não oscila: escoamento permanente


def malha(h=0.04, dominio=DOMINIO):
    """Malha uniforme do gerador; nx = (x1-x0)/h arredondado, h ajustado para fechar em x."""
    x0, x1, y0, y1 = dominio
    nx, ny = int(round((x1 - x0) / h)), int(round((y1 - y0) / h))
    h = (x1 - x0) / nx
    return uniform_rect(x0, y0, h, nx, ny, name=f'cilindro_h{h:.4g}')


def montar(Re=100.0, h=0.04, dominio=DOMINIO, cfl=0.25, perturbacao=0.05, t_media=None):
    """Solver do cilindro: dt = cfl h / U (u máx ~ 1,6 U perto do corpo)."""
    m = malha(h, dominio)
    s = Solver2D(m, nu=1.0 / Re, dt=cfl * m.h, corpo=Cilindro(0.5),
                 contornos={'esquerda': Entrada(1.0), 'direita': Saida(1.0),
                            'inferior': Simetria(), 'superior': Simetria()})
    s.Re, s.R, s.t_media = Re, 0.5, t_media
    s.u[:] = 1.0
    s.u *= 1.0 - s.au                                   # partida impulsiva
    Xv, Yv = np.meshgrid(s.xc, s.yf, indexing='ij')
    s.v = perturbacao * np.exp(-((Xv - 2.0) ** 2 + Yv ** 2))
    s.v[:, [0, -1]] = 0.0
    s.history_fn = lambda s: (2.0 * s.forca[0], 2.0 * s.forca[1])   # Cd, Cl (ρ U² D / 2 = 1/2)
    s.history_names = ['Cd', 'Cl']
    s.theta = np.linspace(0, 2 * np.pi, 181)[:-1]        # amostras de p na parede (a partir de +x)
    s.cp_sum, s.cp_n = np.zeros_like(s.theta), 0
    s.callbacks.append(_acumula_cp)
    get, put = s.get_state, s.set_state                 # checkpoint inclui as médias de Cp
    s.get_state = lambda: {**get(), 'cp_sum': s.cp_sum, 'cp_n': np.array(s.cp_n)}

    def set_state(st):
        put(st)
        if 'cp_sum' in st:
            s.cp_sum, s.cp_n = np.array(st['cp_sum'], float), int(st['cp_n'])
    s.set_state = set_state
    return s


def _acumula_cp(s):
    if s.t_media is not None and s.t >= s.t_media:
        s.cp_sum += s.interp_cells(s.p, s.R * np.cos(s.theta), s.R * np.sin(s.theta))
        s.cp_n += 1


# ------------------------------------------------------------- pós-processamento
def strouhal(t, cl):
    """Frequência dominante de Cl (FFT com zero-padding); nan se Cl não oscila."""
    if len(t) < 8 or np.ptp(cl) / 2 < CL_AMP_PERMANENTE:
        return float('nan')
    ti = np.linspace(t[0], t[-1], 4096)
    c = np.interp(ti, t, cl)
    c = (c - c.mean()) * np.hanning(len(c))
    F = np.abs(np.fft.rfft(c, 8 * len(c)))
    f = np.fft.rfftfreq(8 * len(c), ti[1] - ti[0])
    return float(f[1:][np.argmax(F[1:])])


def bolha(s):
    """L_w/D: do ponto de trás do cilindro até onde u volta a ser positivo em y = 0."""
    uc, _ = s.cell_velocity()
    x = np.linspace(s.R, s.xf[-1] - 1, 4000)
    ul = s.interp_cells(uc, x, np.zeros_like(x))
    neg = ul < 0
    if not neg[:20].any():
        return 0.0
    k = np.argmax(~neg & (np.arange(len(x)) > np.argmax(neg)))
    return float(x[k] - s.R) / (2 * s.R)


def resumo(s):
    H = np.array(s.history)
    t, cd, cl = H[:, 0] * s.dt, H[:, 1], H[:, 2]
    sel = t >= s.t_media
    cdm, clm = cd[sel].mean(), cl[sel].mean()
    St = strouhal(t[sel], cl[sel])
    r = dict(solver='solver2d', caso='cilindro', Re=s.Re, h=s.h, D_over_h=1.0 / s.h, nx=s.nx, ny=s.ny,
             cells=s.nx * s.ny, dt=s.dt, tmax=float(t[-1]), t_mean=s.t_media, steps=s.iter,
             domain=[float(s.xf[0]), float(s.xf[-1]), float(s.yf[0]), float(s.yf[-1])],
             Cd_mean=float(cdm), Cl_mean=float(clm), Cl_rms=float(np.sqrt(np.mean((cl[sel] - clm) ** 2))),
             Cl_amp=float(np.ptp(cl[sel]) / 2), Cd_rms=float(np.sqrt(np.mean((cd[sel] - cdm) ** 2))),
             St=St if np.isfinite(St) else None,
             ciclos=int(np.floor(St * (t[-1] - s.t_media))) if np.isfinite(St) else 0,
             Lw=bolha(s), seconds=round(getattr(s, 'seconds_total', 0.0), 1),
             interrompido=getattr(s, 'stopped', False))
    if s.cp_n:
        cp = 2 * s.cp_sum / s.cp_n
        ang = np.degrees(np.abs(np.pi - s.theta))
        r.update(cp_stag=float(cp[np.argmin(ang)]), cp_min=float(cp.min()),
                 theta_cp_min=float(ang[np.argmin(cp)]), cp_base=float(cp[np.argmax(ang)]))
    return r


# ----------------------------------------------------------------------- figuras
def plot_dominio(Re, dominio, fname):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, Rectangle
    x0, x1, y0, y1 = dominio
    fig, ax = plt.subplots(figsize=(12, 7.5))
    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, lw=2, color='0.2'))
    ax.add_patch(Circle((0, 0), 0.5, fc='0.55', ec='k'))
    for y in np.linspace(y0 + 1.5, y1 - 1.5, 6):
        ax.annotate('', (x0 + 1.2, y), (x0 + 0.1, y), arrowprops=dict(arrowstyle='-|>', color='#2a78d6', lw=1.5))
    kw = dict(fontsize=10, ha='center', va='center')
    ax.text(x0 - 0.9, 0, 'Entrada\nu = U = 1\nv = 0', color='#2a78d6', rotation=90, **kw)
    ax.text(x1 + 0.9, 0, 'Saída convectiva\n∂u/∂t + U ∂u/∂x = 0\np = 0', color='#eb6834', rotation=-90, **kw)
    ax.text(0.5 * (x0 + x1), y1 + 0.6, 'Simetria (deslizamento livre): v = 0, ∂u/∂y = 0', color='0.3', **kw)
    ax.text(0.5 * (x0 + x1), y0 - 0.6, 'Simetria (deslizamento livre): v = 0, ∂u/∂y = 0', color='0.3', **kw)
    ax.annotate('cilindro D = 1 (fronteira imersa\npor fração de volume: u = 0 no sólido)', (0.35, -0.35),
                xytext=(2.5, -3.2), arrowprops=dict(arrowstyle='->', color='0.3'), fontsize=9)
    ax.text(7, 3.5, f'Re = U D / ν = {Re:g}\nfluido incompressível, ρ = 1, isotérmico\n'
            'condição inicial: u = 1 fora do corpo\n+ perturbação em v em (2, 0)', fontsize=10, color='#2b5d8a')
    ax.annotate('', (0, y0 + 0.6), (x0, y0 + 0.6), arrowprops=dict(arrowstyle='<->', color='0.5'))
    ax.text(x0 / 2, y0 + 0.9, f'{-x0:g} D', ha='center', fontsize=9, color='0.4')
    ax.annotate('', (x1, y0 + 0.6), (0, y0 + 0.6), arrowprops=dict(arrowstyle='<->', color='0.5'))
    ax.text(x1 / 2, y0 + 0.9, f'{x1:g} D', ha='center', fontsize=9, color='0.4')
    ax.annotate('', (x1 - 0.6, y1), (x1 - 0.6, y0), arrowprops=dict(arrowstyle='<->', color='0.5'))
    ax.text(x1 - 0.9, 0, f'{y1 - y0:g} D', rotation=90, va='center', fontsize=9, color='0.4')
    ax.set_xlim(x0 - 2, x1 + 2); ax.set_ylim(y0 - 1.3, y1 + 1.3); ax.set_aspect('equal'); ax.axis('off')
    ax.set_title('Domínio e condições de contorno — cilindro isotérmico (solver2d)', fontsize=12)
    fig.savefig(fname, dpi=110, bbox_inches='tight')
    plt.close(fig)


def plot_malha(s, fname):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    from matplotlib.patches import Circle
    fig, axs = plt.subplots(1, 2, figsize=(14, 6))
    every = max(1, s.nx // 110)
    for ax, (xl, yl), ev in ((axs[0], (s.xf[[0, -1]], s.yf[[0, -1]]), every), (axs[1], ((-1, 1), (-0.8, 0.8)), 1)):
        segs = ([[(x, s.yf[0]), (x, s.yf[-1])] for x in s.xf[::ev]] +
                [[(s.xf[0], y), (s.xf[-1], y)] for y in s.yf[::ev]])
        ax.add_collection(LineCollection(segs, colors='#2b5d8a', linewidths=0.3 if ev > 1 else 0.6))
        ax.add_patch(Circle((0, 0), 0.5, fc='none', ec='#c0392b', lw=1.5))
        ax.set_xlim(*xl); ax.set_ylim(*yl); ax.set_aspect('equal')
    Xc, Yc = np.meshgrid(s.xc, s.yc, indexing='ij')
    alpha = Cilindro(0.5).fracao(Xc, Yc, s.h)
    m = (alpha > 0) & (alpha < 1)
    axs[1].scatter(Xc[m], Yc[m], c=alpha[m], cmap='Greys', vmin=0, vmax=1, s=18, edgecolors='0.4', linewidths=0.3)
    axs[0].set_title(f'(a) malha uniforme {s.nx} × {s.ny} = {s.nx * s.ny} volumes, h = D/{1 / s.h:.0f}'
                     + (f'\n(1 de cada {every} linhas)' if every > 1 else ''), fontsize=10)
    axs[1].set_title('(b) perto do cilindro: células da interface\n(cinza = fração de sólido α)', fontsize=10)
    fig.suptitle('Malha (mesh2d) — cilindro, domínio retangular')
    fig.tight_layout()
    fig.savefig(fname, dpi=120, bbox_inches='tight')
    plt.close(fig)


def plot_resultados(s, r, fname):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle
    H = np.array(s.history)
    t, cd, cl = H[:, 0] * s.dt, H[:, 1], H[:, 2]
    fig = plt.figure(figsize=(12, 9))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.2, 1])
    ax = fig.add_subplot(gs[0, :])
    lim = 3.0
    cs = ax.contourf(s.xf[1:-1], s.yf[1:-1], np.clip(s.vorticity(), -lim, lim).T,
                     levels=np.linspace(-lim, lim, 41), cmap='RdBu_r', extend='both')
    ax.add_patch(Circle((0, 0), 0.5, fc='white', ec='#0b0b0b'))
    ax.set(xlim=(-3, min(15, s.xf[-1])), ylim=(-4, 4), aspect='equal',
           title=f"Vorticidade em t = {t[-1]:.0f}, Re = {s.Re:g} (h = D/{1 / s.h:.0f}, {s.nx}x{s.ny} células)")
    fig.colorbar(cs, ax=ax, shrink=0.8, label='vorticidade ω D/U')
    ax = fig.add_subplot(gs[1, 0])
    ax.plot(t, cd, color='#2a78d6', lw=1.2, label='Cd')
    ax.plot(t, cl, color='#eb6834', lw=1.2, label='Cl')
    st = f"{r['St']:.3f}" if r['St'] else '—'
    ax.set(xlabel='t U / D', ylabel='coeficiente', title=f"Cd = {r['Cd_mean']:.3f}, Cl' RMS = {r['Cl_rms']:.3f}, St = {st}")
    sel = t > min(5.0, t[-1] / 2)
    ax.set_ylim(np.percentile(np.r_[cd[sel], cl[sel]], [0.5, 99.5]) + np.array([-0.2, 0.2]))
    ax.legend(frameon=False); ax.grid(alpha=0.25)
    ax = fig.add_subplot(gs[1, 1])
    a = np.linspace(0, 180, 181)
    ax.plot(a, 1 - 4 * np.sin(np.radians(a)) ** 2, '--', color='#6b6b6b', lw=1.2, label='potencial')
    if s.cp_n:
        ang = np.degrees(np.abs(np.pi - s.theta)); o = np.argsort(ang)
        ax.plot(ang[o], (2 * s.cp_sum / s.cp_n)[o], '.', color='#2a78d6', ms=4, label='solver2d (média temporal)')
    ax.set(xlabel='θ a partir do ponto de estagnação (graus)', ylabel='Cp', xlim=(0, 180), title='Cp médio na parede')
    ax.legend(frameon=False); ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(fname, dpi=130)
    plt.close(fig)


# -------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description='Cilindro isotérmico 2D — solver único')
    ap.add_argument('--Re', type=float, default=100.0)
    ap.add_argument('--h', type=float, default=0.04, help='espaçamento da malha (D = 1)')
    ap.add_argument('--dominio', type=float, nargs=4, default=list(DOMINIO), metavar=('X0', 'X1', 'Y0', 'Y1'))
    ap.add_argument('--tmax', type=float, default=200.0)
    ap.add_argument('--t-media', type=float, default=None, help='início das médias (padrão: tmax/2)')
    ap.add_argument('--cfl', type=float, default=0.25)
    ap.add_argument('--report', type=int, default=1, help='imprime a cada N passos (padrão: todos)')
    ap.add_argument('--apenas-dominio', action='store_true')
    ap.add_argument('--apenas-malha', action='store_true')
    add_control_args(ap)
    ap.add_argument('--out', default=str(DEFAULT_OUT))
    args = ap.parse_args()
    OUT = Path(args.out)
    OUT.mkdir(parents=True, exist_ok=True)
    clear_stale_commands(args, OUT)
    case = CaseDir(OUT, f'solver2d_cilindro_Re{args.Re:g}_h{args.h:g}')
    plot_dominio(args.Re, args.dominio, case.dominio)
    if args.apenas_dominio:
        print(f'  domínio: {case.dominio}')
        return
    t_media = args.t_media if args.t_media is not None else args.tmax / 2
    s = montar(args.Re, args.h, tuple(args.dominio), args.cfl, t_media=t_media)
    plot_malha(s, case.malha)
    report_to_case(s.mesh, case.root)
    print(f'  {s.describe()}', flush=True)
    if args.apenas_malha:
        return
    maybe_resume(args, s, case.parcial)
    n = int(np.ceil(args.tmax / s.dt))
    print(f'  {n} passos até t = {args.tmax:g}; médias a partir de t = {t_media:g}', flush=True)
    mon = ConvergenceMonitor(['Cd', 'Cl'], report=args.report, logy=False, ylabel='coeficiente', dt=s.dt,
                             plot_file=case.convergencia, title=f'Cilindro Re = {args.Re:g} (solver2d)')
    ctl = control_from_args(args, OUT, case.parcial)
    from control import run_loop
    run_loop(s, n, mon, ctl)
    r = resumo(s)
    plot_resultados(s, r, case.resultado())
    if s.cp_n:
        ang = np.degrees(np.abs(np.pi - s.theta))
        np.savetxt(case.root / 'cp_parede.csv', np.c_[s.theta, ang, 2 * s.cp_sum / s.cp_n], delimiter=',',
                   fmt='%.6f', header='theta_rad_de_+x,angulo_da_estagnacao_graus,cp_medio', comments='')
    save_checkpoint(s, case.campos)
    case.save_json(r)
    print(json.dumps(r, indent=1, ensure_ascii=False))


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print('\n  abortado (2º Ctrl+C); o último checkpoint foi mantido', flush=True)
        raise SystemExit(130)
