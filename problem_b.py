import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from model import straight_chain, metropolis, energy
from analysis import analyze_run

def positive_int(text):
    value = int(text)
    if value <= 0:
        raise argparse.ArgumentTypeError('Must be a positive integer.')
    return value

def parse_arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--quick', action='store_true', help='Short pipeline test only.')
    parser.add_argument('--output', type=Path, default=Path('resultsb2'))
    parser.add_argument('--sizes', nargs='+', type=positive_int, default=[16, 32])
    parser.add_argument('--temperatures', nargs='+', type=float,
                        default=[0.4, 0.6, 0.8, 1.0, 1.1, 1.2, 1.3, 1.35, 1.4, 1.45, 1.5, 1.6, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0])
    parser.add_argument('--repeats', type=positive_int, default=3)
    parser.add_argument('--burn', type=positive_int, default=100_000)
    parser.add_argument('--sweeps', type=positive_int, default=750_000)
    parser.add_argument('--step', type=float, default=0.1)
    parser.add_argument('--tune-rounds', type=int, default=10)
    parser.add_argument('--tune-sweeps', type=positive_int, default=500)
    parser.add_argument('--bootstrap', type=positive_int, default=1000)
    parser.add_argument('--block-factor', type=float, default=10.0)
    parser.add_argument('--seed', type=int, default=1423)
    parser.add_argument('--initialization', choices=['cooling', 'heating', 'straight'],
                        default='cooling')
    args = parser.parse_args()
    if args.quick:
        args.sizes, args.temperatures, args.repeats = [16, 32], [1.0, 4.0], 1
        args.burn, args.sweeps = 1000, 3000
        args.tune_rounds, args.tune_sweeps, args.bootstrap = 2, 200, 200
    if min(args.sizes) < 2:
        parser.error('Use at least two beads.')
    if any(not np.isfinite(T) or T <= 0 for T in args.temperatures):
        parser.error('Temperatures must be finite and positive.')
    if not np.isfinite(args.step) or args.step <= 0:
        parser.error('Step must be finite and positive.')
    if not np.isfinite(args.block_factor) or args.block_factor < 1:
        parser.error('Block factor must be finite and at least 1.')
    if args.tune_rounds < 0 or args.sweeps < 16 or args.bootstrap < 2 or args.seed < 0:
        parser.error('Need tune-rounds >= 0, sweeps >= 16, bootstrap >= 2, seed >= 0.')
    if args.output.exists() and any(args.output.iterdir()):
        parser.error('Output folder is not empty. Choose a new --output folder.')
    return args


def save_table(rows, output):
    """Write each seed's result separately; disagreements remain visible."""
    with (output / 'summary.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def make_plots(rows, output, quick):
    """Plot all independent runs; color identifies N, line style identifies run."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    specifications = [
        ('rms_rg', r'$\sqrt{\langle R_g^2\rangle}$'),
        ('energy_per_bead', r'$\langle U\rangle/N$'),
        ('cv_per_bead', r'$C_V/N$'),
        ('tau_rg2', r'$\tau_{\mathrm{int}}(R_g^2)$ [sweeps]'),
    ]
    sizes = sorted({row['N'] for row in rows})
    styles = ['-', '--', ':', '-.']
    for size_index, N in enumerate(sizes):
        repeats = sorted({row['repeat'] for row in rows if row['N'] == N})
        for repeat in repeats:
            subset = sorted([row for row in rows if row['N'] == N and row['repeat'] == repeat],
                            key=lambda row: row['T'])
            temperatures = [row['T'] for row in subset]
            for ax, (key, label) in zip(axes.flat, specifications):
                values = np.array([row[key] for row in subset])
                ax.plot(temperatures, values, marker='o', markersize=4,
                        color=f'C{size_index}', linestyle=styles[repeat % len(styles)],
                        label=f'N={N}, run {repeat + 1}', alpha=0.85)
                if key != 'tau_rg2':
                    errors = np.array([row[key + '_se'] for row in subset])
                    valid = np.isfinite(errors)
                    ax.errorbar(np.array(temperatures)[valid], values[valid],
                                yerr=errors[valid], fmt='none', capsize=3,
                                color=f'C{size_index}', alpha=0.7)
                ax.set(xlabel='Temperature T', ylabel=label)
                ax.grid(alpha=0.25)
    axes[1, 1].set_yscale('log')
    axes[0, 0].legend(fontsize=8)
    flagged = sum(bool(row['warnings']) for row in rows)
    title = 'Problem B: coil–globule scan'
    if quick:
        title += ' — QUICK TEST, not converged results'
    fig.suptitle(title + f'\n{flagged}/{len(rows)} runs flagged; inspect summary.csv and traces')
    fig.tight_layout()
    fig.savefig(output / 'problem_b_observables.png', dpi=180)
    fig.savefig(output / 'problem_b_observables.pdf')
    plt.close(fig)

def trace_plot(path, output):
    """Show burn-in and production together so continued drift is visible."""
    with np.load(path) as data:
        burn_length = len(data['U_burn'])
        U = np.concatenate([data['U_burn'], data['U']])
        rg2 = np.concatenate([data['rg2_burn'], data['rg2']])
        N, T = int(data['N']), float(data['T'])
        fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
        # Decimate ONLY the display, never the statistical analysis.
        stride = max(1, len(U) // 10_000)
        sweep = np.arange(1, len(U) + 1)
        axes[0].plot(sweep[::stride], U[::stride] / N, lw=0.6)
        axes[1].plot(sweep[::stride], rg2[::stride], lw=0.6)
        for ax in axes:
            ax.axvline(burn_length, color='red', linestyle='--', label='End of burn-in')
            ax.grid(alpha=0.2)
        axes[0].set_ylabel('U / N')
        axes[1].set(ylabel=r'$R_g^2$', xlabel='Sweep after tuning')
        axes[0].legend()
        fig.suptitle(f'N={N}, T={T:g}: red line marks the chosen discard boundary')
        fig.tight_layout()
        fig.savefig(output / (path.stem + '_trace.png'), dpi=140)
        plt.close(fig)

def main():
    args = parse_arguments()
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    raw_folder = output / 'raw'
    raw_folder.mkdir()
    config = vars(args).copy()
    config['output'] = str(output.resolve())
    (output / 'settings.json').write_text(json.dumps(config, indent=2))
    seed_sequence = np.random.SeedSequence(args.seed)
    sim_sequence, analysis_sequence = seed_sequence.spawn(2)
    sim_rng = np.random.default_rng(sim_sequence)
    bootstrap_rng = np.random.default_rng(analysis_sequence)

    def new_seed():
        return int(sim_rng.integers(0, 2**31 - 1))

    temperatures = sorted(set(args.temperatures), reverse=args.initialization == 'cooling')
    if args.quick:
        print('QUICK TEST: validates the workflow, not equilibration.', flush=True)
    print('First call compiles the Numba sampler; this can take a moment.', flush=True)
    rows = []
    raw_paths = []
    for N in args.sizes:
        if N == 32:
            n_burn = 200_000
            n_production = 2_000_000
        else:
            n_burn = args.burn
            n_production = args.sweeps
    for repeat in range(args.repeats):
        for repeat in range(args.repeats):
            x = straight_chain(N)
            for temperature_index, T in enumerate(temperatures):
                if args.initialization == 'straight':
                    x = straight_chain(N)
                initial_x = x.copy()
                step = args.step
                tuning_seeds = []
                tuning_acceptance = []
                tuning_steps = []
                for tuning_round in range(args.tune_rounds):
                    seed = new_seed()
                    tuning_seeds.append(seed)
                    tuning_steps.append(step)
                    _, _, accepted, x = metropolis(x, T, args.tune_sweeps, step, seed)
                    tuning_acceptance.append(accepted)
                    gain = 0.8 / np.sqrt(tuning_round + 1)
                    step *= np.exp(gain * (accepted - 0.45))
                    step = float(np.clip(step, 1e-4, 2.0))

                burn_seed, production_seed = new_seed(), new_seed()
                U_burn, rg2_burn, burn_acceptance, x = metropolis(
                    x, T, args.burn, step, burn_seed)
                production_start_x = x.copy()
                U, rg2, acceptance, x = metropolis(x, T, args.sweeps, step, production_seed)
                if not np.isclose(U[-1], energy(x), atol=1e-7, rtol=1e-9):
                    raise RuntimeError('Tracked and recomputed final energy disagree.')
                raw_path = raw_folder / f'N{N}_run{repeat + 1}_T{T:.8g}.npz'
                np.savez_compressed(
                    raw_path, U=U, rg2=rg2, U_burn=U_burn, rg2_burn=rg2_burn,
                    initial_x=initial_x, production_start_x=production_start_x, final_x=x,
                    N=N, T=T, step=step, acceptance=acceptance,
                    burn_seed=burn_seed, production_seed=production_seed,
                    tuning_seeds=tuning_seeds, tuning_steps=tuning_steps,
                    tuning_acceptance=tuning_acceptance,
                )
                raw_paths.append(raw_path)
                stats = analyze_run(U, rg2, N, T, bootstrap_rng,
                                    n_bootstrap=args.bootstrap, block_factor=args.block_factor)
                if not 0.2 <= acceptance <= 0.7:
                    stats['warnings'] += ('; ' if stats['warnings'] else '') + 'Acceptance outside 0.2–0.7'
                row = dict(N=N, T=T, repeat=repeat, step=step,
                           acceptance=acceptance, burn_acceptance=burn_acceptance,
                           production_seed=production_seed, **stats)
                rows.append(row)
                save_table(rows, output)
                print(f'N={N:2d} run={repeat + 1} T={T:4.2f} acceptance={acceptance:.3f} '
                      f'tau_Rg2={stats["tau_rg2"]:.1f} blocks={stats["n_blocks"]}', flush=True)
                if stats['warnings']:
                    print('  CHECK: ' + stats['warnings'], flush=True)

    make_plots(rows, output, args.quick)
    for path in raw_paths:
        trace_plot(path, output)
    print(f'Finished. Read {output / "summary.csv"} and inspect the plots.', flush=True)
    print('No automatic collapse temperature is reported: refine the T grid and check mixing.')


if __name__ == '__main__':
    main()
