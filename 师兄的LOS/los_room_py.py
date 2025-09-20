#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Python port of los_room.m for LOS power computation.
Exports results as a CSV matching power_results_* format, with LOS filled and NEE=0.
Coordinate mapping:
- Original MATLAB uses z as height. This script maps to the project convention where y is height:
  [x, y(height), z] = [x_M, z_M, y_M].
Angle ordering for output per receiver: [180, 225, 270, 315, 0, 45, 90, 135].
"""

import numpy as np
import pandas as pd
from pathlib import Path

# Output path
OUTPUT_DIR = Path('师兄的LOS')
OUTPUT_CSV = OUTPUT_DIR / 'los_power_results.csv'

# Room dimensions (m) - not directly used in LOS formula, included for completeness
lx = 809 / 100.0
ly = 702 / 100.0
lz = 275 / 100.0

# Pillar dimensions (m) - not used directly here
pillar_x_min = 44 / 100.0
pillar_x_max = (44 + 114) / 100.0
pillar_y_min = 98 / 100.0
pillar_y_max = (98 + 112) / 100.0

# Light source position (m), MATLAB uses [x, y, z] with z height
light_source_position_mat = np.array([110, 632, 118], dtype=float) / 100.0
# Map to project coords: [x, y(height), z] = [x_M, z_M, y_M]
light_source_position = np.array([
    light_source_position_mat[0],
    light_source_position_mat[2],
    light_source_position_mat[1],
])

# Receiver positions (m), MATLAB [x, y, z] with z height
receivers_mat = np.array([
    [183, 580, 92.5],
    [343, 580, 92.5],
    [503, 580, 92.5],
    [170, 420, 92.5],
    [330, 420, 92.5],
    [490, 420, 92.5],
    [158, 290, 92.5],
    [318, 240, 92.5],
    [478, 240, 92.5],
], dtype=float) / 100.0

# Map receiver positions to project coords
receivers = np.stack([
    receivers_mat[:, 0],  # x
    receivers_mat[:, 2],  # y (height)
    receivers_mat[:, 1],  # z
], axis=1)

# Parameters
C = 3e8 * 1e-9  # Time resolution (ns scale not used in power)
theta = 55.0  # Half-power angle (deg)
# Lambertian order (natural logs)
m_order = -np.log(2.0) / np.log(np.cos(np.radians(theta)))
A_det = 0.0000636  # Detector area (m^2)
FOV_PD = 180.0  # deg
P_t = 0.5  # LED optical power (W)

# LED normal (downward). MATLAB: [0,0,-1] (z down). Project coords: y is height, so [0,-1,0].
led_normal = np.array([0.0, -1.0, 0.0], dtype=float)

# Output angle order per receiver
output_angles = np.array([180, 225, 270, 315, 0, 45, 90, 135], dtype=float)


def unit(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v)
    if n <= 1e-12:
        return np.array([0.0, 0.0, 1.0])
    return v / n


def orientation_from_azimuth_deg(az_deg: float) -> np.ndarray:
    """Create a PD normal vector in x-z plane for a given azimuth (deg) around +y axis.
    0 deg -> +x, 90 -> +z, 180 -> -x, 270 -> -z.
    Elevation is 0 (horizontal) as in the original script.
    """
    az = np.radians(az_deg)
    nx = np.cos(az)
    ny = 0.0
    nz = np.sin(az)
    return np.array([nx, ny, nz], dtype=float)


def compute_los_power(rx_pos: np.ndarray, rx_normal: np.ndarray) -> float:
    # Vector from LED to RX
    v_led_to_rx = rx_pos - light_source_position
    D = np.linalg.norm(v_led_to_rx)
    if D <= 1e-12:
        return 0.0

    # Emission angle phi: angle between LED normal and LED->RX
    cos_phi = np.dot(unit(led_normal), unit(v_led_to_rx))
    cos_phi = np.clip(cos_phi, 0.0, 1.0)

    # Incidence angle psi: angle between RX normal and RX->LED
    v_rx_to_led = -v_led_to_rx
    cos_psi = np.dot(unit(rx_normal), unit(v_rx_to_led))
    cos_psi = np.clip(cos_psi, 0.0, 1.0)

    # FOV check (psi in degrees)
    psi_deg = np.degrees(np.arccos(cos_psi))
    if psi_deg > FOV_PD:
        return 0.0

    # LOS received power (Lambertian model)
    # P_r = Pt * (m+1) * A * cos^m(phi) * cos(psi) / (2*pi*D^2)
    p_r = P_t * (m_order + 1.0) * A_det * (cos_phi ** m_order) * cos_psi / (2.0 * np.pi * D * D)
    return float(max(0.0, p_r))


def main():
    rows = []
    pd_index = 0

    for r_idx, rx_pos in enumerate(receivers, start=1):
        for az in output_angles:
            pd_index += 1
            rx_normal = orientation_from_azimuth_deg(az)
            los_power = compute_los_power(rx_pos, rx_normal)

            # Elevation angle: angle between normal and horizontal x-z plane
            horiz = np.sqrt(rx_normal[0] ** 2 + rx_normal[2] ** 2)
            elev_deg = float(np.degrees(np.arctan2(rx_normal[1], horiz)))

            rows.append({
                'PD_Index': pd_index,
                'Position_X_m': float(rx_pos[0]),
                'Position_Y_m': float(rx_pos[1]),
                'Position_Z_m': float(rx_pos[2]),
                'Normal_X': float(rx_normal[0]),
                'Normal_Y': float(rx_normal[1]),
                'Normal_Z': float(rx_normal[2]),
                'Azimuth_Angle_deg': float(az),
                'Elevation_Angle_deg': elev_deg,
                'LOS_Power_W': los_power,
                'NEE_Power_W': 0.0,
                'Total_Power_W': los_power,
                'LOS_Fraction': 1.0 if los_power > 0 else 0.0,
            })

    df = pd.DataFrame(rows)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_CSV, index=False)
    print(f"Saved LOS results to: {OUTPUT_CSV}")


if __name__ == '__main__':
    main()
