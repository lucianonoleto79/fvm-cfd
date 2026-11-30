"""
Cavidade com tampa deslizante — caso do solver único (solver2d.py)
------------------------------------------------------------------
Domínio [0,1] x [0,1]; tampa (y = 1) com u = U = 1; demais paredes paradas; Re = U L / ν.
Regime permanente obtido marchando no tempo até max|Δu|/dt < tol.
Validação: Ghia, Ghia & Shin, J. Comput. Phys. 48 (1982) 387-411 (ghia.py).

Fluxo de trabalho (CLAUDE.md): primeiro o domínio, depois a malha, depois a simulação:
    python python/cavidade.py --apenas-dominio
    python python/cavidade.py --apenas-malha          # malha do mesh2d + qualidade
    python python/cavidade.py                         # Re = 100, 400, 1000, N = 128
    python python/cavidade.py --Re 100 --N 64 --resume

Saída em results/solver2d_cavidade_Re<Re>_N<N>/.
"""
import argparse
import json
from pathlib import Path

import numpy as np

import ghia
from casefiles import CaseDir, study_dir
from control import (add_control_args, clear_stale_commands, control_from_args, maybe_resume,
                     save_checkpoint)
from mesh2d import report_to_case, structured_rect
from monitor import add_monitor_args, monitor_from_args
from solver2d import Parede, Solver2D

DEFAULT_OUT = Path(__file__).resolve().parent.parent / 'results'


def malha(N):
    """Malha do gerador: N x N quadrados em [0,1]x[0,1]."""
    return structured_rect(0.0, 1.0, 0.0, 1.0, N, N, name=f'cavidade_N{N}')


def montar(Re, N, cfl=0.5, tol=1e-6):
    """Solver da cavidade: tampa superior com u = 1; dt = cfl h / U."""
    s = Solver2D(malha(N), nu=1.0 / Re, dt=cfl / N, contornos={'superior': Parede(ut=1.0)}, tol=tol)
    s.Re, s.N = Re, N
    return s


# ------------------------------------------------------------- pós-processamento
def linhas_centrais(s):
    N = s.N
    y = np.r_[0.0, s.yc, 1.0]
    uc = np.r_[0.0, s.u[N // 2], 1.0]
    x = np.r_[0.0, s.xc, 1.0]
    vc = np.r_[0.0, s.v[:, N // 2], 0.0]
    return y, uc, x, vc


def vortice_primario(s):
    """Mínimo de ψ com refino parabólico sub-malha."""
    psi = s.stream_function()
    i, j = np.unravel_index(np.argmin(psi), psi.shape)

    def par(fm, f0, fp):
        d = fm - 2 * f0 + fp
        return 0.5 * (fm - fp) / d if d != 0 else 0.0
    sx = par(psi[i - 1, j], psi[i, j], psi[i + 1, j]) if 0 < i < s.nx else 0.0
    sy = par(psi[i, j - 1], psi[i, j], psi[i, j + 1]) if 0 < j < s.ny else 0.0
    return dict(psi=float(psi[i, j]), x=(i + sx) * s.h, y=(j + sy) * s.h)


def comparar_ghia(s):
    Re = s.Re
    y, uc, x, vc = linhas_centrais(s)
    eu = np.interp(ghia.Y, y, uc) - ghia.U[Re]
    ev = np.interp(ghia.X, x, vc) - ghia.V[Re]
    keep = np.ones_like(ev, bool)
    keep[ghia.SUSPECT_V.get(Re, [])] = False
    vx, gv = vortice_primario(s), ghia.VORTEX[Re]
    return dict(solver='solver2d', Re=Re, N=s.N, iter=s.iter, t=round(s.t, 4), dt=s.dt,
                converged=s.converged, seconds=round(getattr(s, 'seconds_total', 0.0), 1),
                interrompido=getattr(s, 'stopped', False),
                u_rms=float(np.sqrt(np.mean(eu ** 2))), u_max=float(np.abs(eu).max()),
                v_rms=float(np.sqrt(np.mean(ev ** 2))), v_max=float(np.abs(ev).max()),
                v_max_clean=float(np.abs(ev[keep]).max()),
                vortex=vx, ghia_vortex=gv,
                psi_err_pct=100 * (vx['psi'] - gv['psi']) / abs(gv['psi']))


# ----------------------------------------------------------------------- figuras
def plot_dominio(Re, fname):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyArrowPatch, Rectangle
    fig, ax = plt.subplots(figsize=(7.5, 7))
    ax.add_patch(Rectangle((0, 0), 1, 1, fill=False, lw=3, color='0.2'))
    ax.plot([0, 1], [1, 1], color='#c0392b', lw=5)
    for x in np.linspace(0.15, 0.85, 5):
        ax.add_patch(FancyArrowPatch((x - 0.07, 1.06), (x + 0.07, 1.06), arrowstyle='-|>',
                                     mutation_scale=14, color='#c0392b'))
    ax.text(0.5, 1.13, 'TAMPA (y = 1): Parede(ut = 1) → u = 1, v = 0', ha='center', color='#c0392b', fontsize=10)
    kw = dict(fontsize=10, color='0.2', ha='center', va='center')
    ax.text(-0.08, 0.5, 'Parede: u = v = 0', rotation=90, **kw)
    ax.text(1.08, 0.5, 'Parede: u = v = 0', rotation=-90, **kw)
    ax.text(0.5, -0.07, 'Parede (fundo): u = v = 0', **kw)
    ax.text(0.5, 0.55, f'Re = U L / ν = {Re}\nfluido incompressível, ρ = 1\nL = 1, U = 1', fontsize=12,
            ha='center', va='center', color='#2b5d8a')
    ax.text(0.5, 0.22, 'pressão: ∂p/∂n = 0 nas paredes (domínio fechado:\nnível de p fixado numa célula)\n'
            'condição inicial: fluido em repouso\nregime permanente: max|Δu|/dt < 10⁻⁶',
            fontsize=9, ha='center', color='0.35')
    ax.annotate('', (1, -0.15), (0, -0.15), arrowprops=dict(arrowstyle='<->', color='0.4'))
    ax.text(0.5, -0.19, 'L = 1', ha='center', fontsize=9, color='0.4')
    ax.set_xlim(-0.2, 1.2); ax.set_ylim(-0.25, 1.22); ax.set_aspect('equal'); ax.axis('off')
    ax.set_title('Domínio e condições de contorno — cavidade com tampa deslizante (solver2d)', fontsize=11)
    fig.savefig(fname, dpi=110, bbox_inches='tight')
    plt.close(fig)


def plot_malha(mesh, fname):
    """Malha N x N do gerador e o arranjo desencontrado (zoom no canto da tampa)."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    N = mesh.shape[0]
    fig, axs = plt.subplots(1, 2, figsize=(13, 6.3))
    every = max(1, N // 64)
    segs = ([[(x, 0), (x, 1)] for x in mesh.xf[::every]] + [[(0, y), (1, y)] for y in mesh.yf[::every]])
    axs[0].add_collection(LineCollection(segs, colors='#2b5d8a', linewidths=0.35))
    axs[0].set_title(f'(a) malha uniforme {N} × {N} = {N * N} volumes'
                     + (f'\n(1 de cada {every} linhas)' if every > 1 else ''), fontsize=10)
    axs[0].set_xlim(-0.02, 1.02); axs[0].set_ylim(-0.02, 1.02)
    a, h, k = axs[1], 1.0 / N, 4
    for i in range(k + 1):
        a.plot([i * h, i * h], [1 - k * h, 1], color='#2b5d8a', lw=1)
        a.plot([0, k * h], [1 - i * h, 1 - i * h], color='#2b5d8a', lw=1)
    a.plot([0, k * h], [1, 1], color='#c0392b', lw=4)
    c = (np.arange(k) + 0.5) * h
    X, Y = np.meshgrid(c, 1 - c)
    a.plot(X, Y, 'o', color='k', ms=5, label='p (centro)')
    fx = np.arange(k + 1) * h
    Xu, Yu = np.meshgrid(fx, 1 - c)
    a.plot(Xu, Yu, '>', color='#c0392b', ms=6, label='u (faces verticais)')
    Xv, Yv = np.meshgrid(c, 1 - fx)
    a.plot(Xv, Yv, '^', color='#2e8a4e', ms=6, label='v (faces horizontais)')
    hs, ls = a.get_legend_handles_labels()
    keep = [ls.index(n) for n in dict.fromkeys(ls)]
    a.legend([hs[i] for i in keep], [ls[i] for i in keep], loc='upper left', bbox_to_anchor=(1.02, 1), fontsize=8)
    a.set_title(f'(b) canto da tampa: arranjo desencontrado, h = 1/{N}', fontsize=10)
    for ax in axs:
        ax.set_aspect('equal'); ax.set_xlabel('x'); ax.set_ylabel('y')
    fig.suptitle('Malha (mesh2d) — cavidade com tampa deslizante', fontsize=12)
    fig.tight_layout()
    fig.savefig(fname, dpi=110, bbox_inches='tight')
    plt.close(fig)


def plot_resultados(s, fname):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    Re = s.Re
    fig, ax = plt.subplots(2, 2, figsize=(11, 9.5))
    y, uc, x, vc = linhas_centrais(s)
    ax[0, 0].plot(uc, y, '-', color='#2f6fd6', lw=2, label=f'solver2d {s.nx}×{s.ny}')
    ax[0, 0].plot(ghia.U[Re], ghia.Y, 'o', color='#d9532b', mec='w', label='Ghia et al. (1982)')
    ax[0, 0].set(xlabel='u', ylabel='y', title='u ao longo de x = 0,5')
    ax[0, 1].plot(x, vc, '-', color='#2f6fd6', lw=2, label=f'solver2d {s.nx}×{s.ny}')
    ax[0, 1].plot(ghia.X, ghia.V[Re], 'o', color='#d9532b', mec='w', label='Ghia et al. (1982)')
    for k in ghia.SUSPECT_V.get(Re, []):
        ax[0, 1].annotate('erro tipográfico\nem Ghia', (ghia.X[k], ghia.V[Re][k]), xytext=(0.3, -0.3),
                          arrowprops=dict(arrowstyle='->', color='0.4'), fontsize=9, color='0.3')
    ax[0, 1].set(xlabel='x', ylabel='v', title='v ao longo de y = 0,5')
    for a in ax[0]:
        a.grid(alpha=0.3); a.legend(frameon=False)
    psi = s.stream_function()
    lv = np.array(ghia.PSI_LEVELS)
    ax[1, 0].contour(s.xf, s.yf, psi.T, levels=lv[lv < 0], colors='#2f6fd6', linewidths=0.8, linestyles='solid')
    ax[1, 0].contour(s.xf, s.yf, psi.T, levels=lv[lv > 0], colors='#d9532b', linewidths=0.8, linestyles='solid')
    vx = vortice_primario(s)
    ax[1, 0].plot(vx['x'], vx['y'], 'k.', ms=8)
    ax[1, 0].set(aspect='equal', xlim=(0, 1), ylim=(0, 1), title='Linhas de corrente (níveis de Ghia)')
    H = np.array(s.history)
    t = H[:, 0] * s.dt
    ax[1, 1].semilogy(t, H[:, 1], color='#2f6fd6', label='max|Δu|/dt')
    ax[1, 1].semilogy(t, H[:, 2], color='#2e8a4e', label='max|Δv|/dt')
    ax[1, 1].axhline(s.tol, color='0.4', ls='--', lw=0.8, label='tolerância')
    ax[1, 1].set(xlabel='t U / L', ylabel='variação por unidade de tempo', title='Convergência ao permanente')
    ax[1, 1].grid(alpha=0.3, which='both'); ax[1, 1].legend(frameon=False)
    fig.suptitle(f'Cavidade com tampa deslizante — Re = {Re}  (solver2d vs. Ghia et al. 1982)')
    fig.tight_layout()
    fig.savefig(fname, dpi=130)
    plt.close(fig)


# -------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description='Cavidade com tampa deslizante — solver único 2D')
    ap.add_argument('--Re', type=int, nargs='+', default=[100, 400, 1000])
    ap.add_argument('--N', type=int, default=128)
    ap.add_argument('--cfl', type=float, default=0.5, help='dt = cfl h / U')
    ap.add_argument('--tol', type=float, default=1e-6)
    ap.add_argument('--max-steps', type=int, default=400000)
    ap.add_argument('--apenas-dominio', action='store_true', help='só a figura do domínio e contornos')
    ap.add_argument('--apenas-malha', action='store_true', help='só domínio, malha e qualidade da malha')
    add_monitor_args(ap, report=1)
    add_control_args(ap)
    ap.add_argument('--out', default=str(DEFAULT_OUT))
    args = ap.parse_args()
    if args.Re and any(Re not in ghia.U for Re in args.Re):
        ap.error(f'Ghia só tem Re = {sorted(ghia.U)}')
    OUT = Path(args.out)
    OUT.mkdir(parents=True, exist_ok=True)
    clear_stale_commands(args, OUT)

    results = []
    for Re in args.Re:
        case = CaseDir(OUT, f'solver2d_cavidade_Re{Re}_N{args.N}')
        print(f'\n=== Cavidade Re = {Re}, malha {args.N} x {args.N} ===', flush=True)
        plot_dominio(Re, case.dominio)
        if args.apenas_dominio:
            print(f'  domínio: {case.dominio}')
            continue
        s = montar(Re, args.N, args.cfl, args.tol)
        plot_malha(s.mesh, case.malha)
        report_to_case(s.mesh, case.root)
        print(f'  {s.describe()}', flush=True)
        if args.apenas_malha:
            continue
        maybe_resume(args, s, case.parcial, final_file=case.campos)
        mon = monitor_from_args(args, s.history_names, args.tol, case.convergencia,
                                f'Cavidade Re = {Re}, {args.N}x{args.N} (solver2d)')
        ctl = control_from_args(args, OUT, case.parcial,
                                on_save=lambda s, case=case: plot_resultados(s, case.parcial_png))
        if not s.converged:
            s.run(args.max_steps - s.iter, monitor=mon, control=ctl)
        r = comparar_ghia(s)
        results.append(r)
        plot_resultados(s, case.resultado())
        save_checkpoint(s, case.campos)
        case.save_json(r)
        print(f"  ψ_min = {r['vortex']['psi']:.5f} (Ghia {r['ghia_vortex']['psi']:.5f}, "
              f"erro {r['psi_err_pct']:+.2f} %), t = {s.t:.1f}, {s.iter} passos", flush=True)
        if getattr(s, 'stopped', False):
            print('  simulação interrompida: continue com o mesmo comando + --resume', flush=True)
            break
    if results:                                      # acumula com execuções anteriores (por Re)
        est = study_dir(OUT, f'solver2d_cavidade_N{args.N}') / 'resultados.json'
        old = json.load(open(est, encoding='utf-8')) if est.exists() else []
        keep = {r['Re']: r for r in old + results}
        with open(est, 'w', encoding='utf-8') as f:
            json.dump([keep[k] for k in sorted(keep)], f, indent=2, ensure_ascii=False)


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print('\n  abortado (2º Ctrl+C); o último checkpoint foi mantido', flush=True)
        raise SystemExit(130)
