import sys
sys.path.insert(0, '.')

import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data.cancer_sim.cancer_simulation import generate_params, simulate_factual


TREATMENT_NAMES = ['None', 'Chemo', 'Radio', 'Both']


def combo_id(chemo_col, radio_col):
    # 0=none, 1=chemo, 2=radio, 3=both
    return chemo_col.astype(int) + 2 * radio_col.astype(int)


def plot_population_distribution(t, num_patients=5000, save_dir='pop_dist'):
    assert t >= 2, "t must be >= 2 to have two prior treatment steps"
    os.makedirs(save_dir, exist_ok=True)

    np.random.seed(42)
    params = generate_params(
        num_patients=num_patients,
        chemo_coeff=2.0,
        radio_coeff=2.0,
        window_size=15,
        lag=0,
    )

    seq_length = t + 1
    sim = simulate_factual(params, seq_length=seq_length)

    alive_mask = sim['sequence_lengths'] >= t
    cancer_vol = sim['cancer_volume'][alive_mask, t]
    chemo_app = sim['chemo_application'][alive_mask, :]
    radio_app = sim['radio_application'][alive_mask, :]
    n_alive = int(alive_mask.sum())

    a_t_minus_1 = combo_id(chemo_app[:, t - 1], radio_app[:, t - 1])
    a_t_minus_2 = combo_id(chemo_app[:, t - 2], radio_app[:, t - 2])

    fig, axes = plt.subplots(4, 4, figsize=(18, 16))
    fig.suptitle(
        f'Tumor Volume Distribution at t={t}  (n_alive={n_alive}/{num_patients})',
        fontsize=15,
        y=1.01,
    )

    for row in range(4):
        for col in range(4):
            ax = axes[row][col]
            mask = (a_t_minus_2 == row) & (a_t_minus_1 == col)
            group_vols = cancer_vol[mask]
            n_group = int(mask.sum())

            if n_group > 0:
                ax.hist(
                    group_vols,
                    bins=40,
                    color='steelblue',
                    edgecolor='white',
                    alpha=0.85,
                    density=False,
                )
                mean_vol = float(group_vols.mean())
                ax.axvline(
                    mean_vol,
                    color='crimson',
                    linestyle='--',
                    linewidth=1.5,
                    label=f'Mean: {mean_vol:.3f}',
                )
                ax.legend(fontsize=8, loc='upper right')
            else:
                ax.text(
                    0.5,
                    0.5,
                    'No individuals',
                    ha='center',
                    va='center',
                    transform=ax.transAxes,
                    fontsize=9,
                    color='gray',
                )

            ax.set_title(
                f'A(t-2)={TREATMENT_NAMES[row]}, A(t-1)={TREATMENT_NAMES[col]}\nN={n_group}',
                fontsize=8.5,
            )
            ax.set_xlabel('Tumor Volume (cm^3)', fontsize=7)
            ax.set_ylabel('Count', fontsize=7)
            ax.tick_params(labelsize=7)

    plt.tight_layout()
    out_path = os.path.join(save_dir, f'pop_dist_t{t}.png')
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {out_path}")

    df = pd.DataFrame({'A(t-2)': a_t_minus_2, 'A(t-1)': a_t_minus_1})
    pivot = (
        df.groupby(['A(t-2)', 'A(t-1)'])
        .size()
        .unstack(fill_value=0)
        .rename(index=dict(enumerate(TREATMENT_NAMES)), columns=dict(enumerate(TREATMENT_NAMES)))
    )
    pivot.index.name = 'A(t-2) \\ A(t-1)'
    print(f"\nTreatment combo counts at t={t}:")
    print(pivot.to_string())
    csv_path = os.path.join(save_dir, f'combo_counts_t{t}.csv')
    pivot.to_csv(csv_path)
    print(f"Saved: {csv_path}")


def plot_trend(num_patients=5000, save_dir='pop_dist'):
    """Line plot of min, Q1, mean, Q3, max tumor volume from t=0 to t=10."""
    os.makedirs(save_dir, exist_ok=True)

    np.random.seed(42)
    params = generate_params(
        num_patients=num_patients,
        chemo_coeff=2.0,
        radio_coeff=2.0,
        window_size=15,
        lag=0,
    )

    T_MAX = 10
    sim = simulate_factual(params, seq_length=T_MAX + 1)

    cancer_volume = sim['cancer_volume']
    seq_lengths   = sim['sequence_lengths']

    timesteps = list(range(T_MAX + 1))

    stats = {'min': [], 'q1': [], 'mean': [], 'q3': [], 'max': []}
    for t in timesteps:
        alive = seq_lengths >= t
        vols  = cancer_volume[alive, t]
        stats['min'].append(np.min(vols))
        stats['q1'].append(np.percentile(vols, 25))
        stats['mean'].append(np.mean(vols))
        stats['q3'].append(np.percentile(vols, 75))
        stats['max'].append(np.max(vols))

    fig, ax = plt.subplots(figsize=(10, 5))

    ax.fill_between(timesteps, stats['q1'], stats['q3'],
                    alpha=0.25, color='steelblue', label='IQR (Q1–Q3)')
    ax.plot(timesteps, stats['q1'],   color='#1E88E5', linewidth=1.5,
            linestyle='--', marker='o', markersize=3, label='Q1')
    ax.plot(timesteps, stats['mean'], color='#B71C1C', linewidth=2.5,
            linestyle='-',  marker='o', markersize=4, label='Mean', zorder=5)
    ax.plot(timesteps, stats['q3'],   color='#1E88E5', linewidth=1.5,
            linestyle=':',  marker='o', markersize=3, label='Q3')


    ax.set_xticks(timesteps)
    ax.set_xlabel('Time step t', fontsize=12)
    ax.set_ylabel('Tumor Volume (cm³)', fontsize=12)
    ax.set_title(
        f'Population Tumor Volume Trend: t=0 to t={T_MAX}  (N={num_patients})',
        fontsize=13,
    )
    ax.legend(fontsize=9, loc='upper right')
    ax.grid(True, linestyle=':', alpha=0.5)

    plt.tight_layout()
    out_path = os.path.join(save_dir, 'trend_t0_t10.png')
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {out_path}")


def main():
    plot_trend(num_patients=5000, save_dir='pop_dist')
    for t in [3, 10, 30]:
        plot_population_distribution(t, num_patients=5000, save_dir='pop_dist')


if __name__ == '__main__':
    main()
