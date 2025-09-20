#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Comparison Plot: Simulation (LoS+NEE) vs Measurement
- Reads simulation CSV: BatchPowerAnalysis/power_results_20250920_105004.csv
- Reads measurement Excel: BatchPowerAnalysis/9.18实验结果.xlsx
- Measurement unit conversion: multiply by 1e-6 to convert to W
- Simulation ordering: first 180°, then clockwise every 45° (8 angles)
- Output figure: zReadme/图片/对比效果图.png
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path

SIM_CSV = 'BatchPowerAnalysis/power_results_20250920_105004.csv'
MEAS_XLSX = 'BatchPowerAnalysis/9.18实验结果.xlsx'
OUTPUT_PNG = 'zReadme/图片/对比效果图.png'

STANDARD_ANGLES = np.array([0, 45, 90, 135, 180, 225, 270, 315])
MEAS_MULTIPLIER = 1e-6  # Convert micro-units to W


def load_simulation(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    # Ensure angle column exists and normalized to 0..360
    if 'Azimuth_Angle_deg' not in df.columns and 'Angle_deg' in df.columns:
        df['Azimuth_Angle_deg'] = df['Angle_deg']
    df['Azimuth_Angle_deg'] = df['Azimuth_Angle_deg'] % 360
    return df


def load_measurement(xlsx_path: str) -> pd.DataFrame:
    # Expect a sheet where columns are [Receiver, 0, 45, ..., 315] or similar
    exp_df = pd.read_excel(xlsx_path)
    # Try to detect angle columns
    angle_cols = []
    for a in STANDARD_ANGLES:
        for col in exp_df.columns:
            try:
                # match numeric equal
                if float(str(col).strip()) == float(a):
                    angle_cols.append(col)
                    break
            except Exception:
                continue
    # Fallback: assume columns from index 1..8 map to 0..315
    if len(angle_cols) != 8:
        angle_cols = list(exp_df.columns[1:9])
    # Build normalized DataFrame
    norm_rows = []
    for idx, row in exp_df.iterrows():
        receiver_id = idx + 1
        powers = []
        for col in angle_cols:
            val = row[col]
            if pd.isna(val):
                val = 0.0
            powers.append(float(val) * MEAS_MULTIPLIER)
        norm_rows.append({'Receiver_ID': receiver_id, 'Powers': np.array(powers, dtype=float)})
    return pd.DataFrame(norm_rows)


def map_simulation_by_receiver(sim_df: pd.DataFrame, receiver_id: int) -> np.ndarray:
    # Receiver groups of 8 PDs: 1..8 -> R1, 9..16 -> R2, etc.
    start_pd = (receiver_id - 1) * 8 + 1
    end_pd = start_pd + 7
    grp = sim_df[(sim_df['PD_Index'] >= start_pd) & (sim_df['PD_Index'] <= end_pd)].copy()
    # Map to standard angle bins 0..315 (8 values)
    sim_vals = np.zeros(8, dtype=float)
    for _, r in grp.iterrows():
        ang = r['Azimuth_Angle_deg']
        idx = int(np.round(ang / 45.0)) % 8
        sim_vals[idx] = float(r['Total_Power_W'])
    return sim_vals


def compute_mape(sim_vals: np.ndarray, meas_vals: np.ndarray) -> float:
    meas_mask = meas_vals > 0
    if not np.any(meas_mask):
        return float('nan')
    return float(np.mean(np.abs(sim_vals[meas_mask] - meas_vals[meas_mask]) / meas_vals[meas_mask]) * 100.0)


def make_comparison_figure(sim_df: pd.DataFrame, meas_df: pd.DataFrame, output_path: str):
    n_receivers = min(len(meas_df), 9)  # Expect 9 receivers
    n_cols = 3
    n_rows = int(np.ceil(n_receivers / n_cols))

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(16, 14))
    if n_rows == 1 and n_cols == 1:
        axes = np.array([[axes]])
    elif n_rows == 1:
        axes = axes.reshape(1, -1)
    elif n_cols == 1:
        axes = axes.reshape(-1, 1)

    x = np.arange(8)
    width = 0.38

    for r in range(1, n_receivers + 1):
        row = (r - 1) // n_cols
        col = (r - 1) % n_cols
        ax = axes[row, col]

        sim_vals = map_simulation_by_receiver(sim_df, r)
        meas_vals = meas_df.iloc[r - 1]['Powers']

        mape = compute_mape(sim_vals, meas_vals)

        ax.bar(x - width/2, sim_vals, width=width, label='Simulation (LoS+NEE)', color='#1f77b4')
        ax.bar(x + width/2, meas_vals, width=width, label='Measurement', color='#ff7f0e')

        ax.set_xticks(x)
        ax.set_xticklabels([str(int(a)) for a in STANDARD_ANGLES])
        ax.set_xlabel('PD rotation angle (deg, CW)')
        ax.set_ylabel('Power (W)')
        ax.set_title(f'Receiver {r}\nMAPE={mape:.1f}%', pad=10)
        ax.grid(True, alpha=0.3, linestyle='--')
        ax.ticklabel_format(style='scientific', axis='y', scilimits=(-4, -4))

        if r == 1:
            ax.legend(loc='upper right')

    # Hide empty subplots if any
    total_axes = n_rows * n_cols
    for i in range(n_receivers, total_axes):
        row = i // n_cols
        col = i % n_cols
        axes[row, col].set_visible(False)

    plt.tight_layout()
    Path(os.path.dirname(output_path)).mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()


def main():
    sim_df = load_simulation(SIM_CSV)
    meas_df = load_measurement(MEAS_XLSX)
    make_comparison_figure(sim_df, meas_df, OUTPUT_PNG)
    print(f'Saved comparison figure to: {OUTPUT_PNG}')


if __name__ == '__main__':
    main()
