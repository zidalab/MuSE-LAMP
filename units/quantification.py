"""
Droplet Digital PCR Quantification Module

This module provides functions for:
- Newton-Raphson iteration for concentration calculation
- Droplet volume estimation from area measurements
- Target concentration quantification from droplet classification
"""

import math
import time

MIN_FITTED_DIAMETER_UM = 48.7
# Upper limit for concentration and the calibrated fit, not for measuring size.
MAX_PROJECTED_DIAMETER_UM = 238.2


def image_geometry(source_shape, processed_shape):
    """Return the valid image bounds and x/y factors back to source pixels after pad_frame."""
    h, w = source_shape
    ph, pw = processed_shape
    if h <= ph and w <= pw:
        left, top = (pw - w) // 2, (ph - h) // 2
        return (left, top, left + w, top + h), (1.0, 1.0)
    return (0, 0, pw, ph), (w / pw, h / ph)


def projected_area_px2(diameter_um, scale_bar):
    """Area of the equivalent projected circle in pixels squared."""
    return math.pi * (diameter_um / 2) ** 2 / scale_bar**2


def _validate_measurement(area_px, scale_bar):
    if not math.isfinite(area_px) or area_px <= 0:
        raise ValueError("Projected area must be finite and positive.")
    if not math.isfinite(scale_bar) or scale_bar <= 0:
        raise ValueError("Pixel scale must be finite and positive.")


def projected_diameter_um(area_px, scale_bar):
    """Equivalent circular diameter from the droplet's representative area."""
    _validate_measurement(area_px, scale_bar)
    return 2 * math.sqrt(area_px / math.pi) * scale_bar


def is_extrapolated(area_px, scale_bar):
    """Exclude extrapolated volumes from concentration, including its counts."""
    _validate_measurement(area_px, scale_bar)
    # Compare areas directly so a round trip through sqrt cannot reject the endpoint.
    return area_px > projected_area_px2(MAX_PROJECTED_DIAMETER_UM, scale_bar)


def func(pos_volumes, neg_volumes, concentration):
    """
    Function for Newton-Raphson iteration to solve concentration.

    Args:
        pos_volumes (list): Volumes of positive droplets (μL)
        neg_volumes (list): Volumes of negative droplets (μL)
        concentration (float): Current concentration estimate (copies/μL)

    Returns:
        float: Function value at current concentration
    """
    total_volume = sum(pos_volumes) + sum(neg_volumes)
    sigma = 0.0

    for vol in pos_volumes:
            sigma += vol / (1 - math.exp(-vol * concentration))

    return total_volume - sigma


def func_prime(pos_volumes, neg_volumes, concentration):
    """
    Derivative of the Newton-Raphson function.

    Args:
        pos_volumes (list): Volumes of positive droplets (μL)
        neg_volumes (list): Volumes of negative droplets (μL)
        concentration (float): Current concentration estimate (copies/μL)

    Returns:
        float: Derivative value at current concentration
    """
    sigma = 0.0
    for vol in pos_volumes:
        numerator = (vol ** 2) * math.exp(-vol * concentration)
        denominator = (1 - math.exp(-vol * concentration)) ** 2
        sigma += numerator / denominator
    return sigma


def get_concentration(pos_volumes, neg_volumes):
    """
    Calculate concentration using Newton-Raphson iteration.

    Args:
        pos_volumes (list): Volumes of positive droplets (μL)
        neg_volumes (list): Volumes of negative droplets (μL)

    Returns:
        float: Calculated concentration (copies/μL)
    """
    # Initial concentration estimate
    pos_count = float(len(pos_volumes))
    neg_count = float(len(neg_volumes))
    total_count = pos_count + neg_count

    if total_count <= 0:
        return 0.0

    # No positive droplets means no detected copies.
    if pos_count <= 0:
        return 0.0

    total_volume = sum(pos_volumes) + sum(neg_volumes)
    avg_volume = total_volume / total_count

    if avg_volume <= 0:
        return 0.0

    if pos_count >= total_count:
        return 0.0

    concentration = -math.log(1 - pos_count / total_count) / avg_volume

    # Newton-Raphson iteration
    MAX_ITERATIONS = 1000
    TOLERANCE = 1e-9

    for iteration in range(MAX_ITERATIONS):
        print(f"Iteration {iteration + 1}: c = {concentration:.4f}")
        derivative = func_prime(pos_volumes, neg_volumes, concentration)
        if derivative == 0:
            break

        new_concentration = concentration - (
                func(pos_volumes, neg_volumes, concentration) / derivative
        )

        if concentration == 0:
            concentration = max(new_concentration, 0.0)
            break

        if abs((new_concentration - concentration) / concentration) < TOLERANCE:
            break

        concentration = max(new_concentration, 0.0)

    print(f"Final concentration: {concentration} copies/μL")
    return concentration


def calculate_volume(area_px, scale_bar):
    """Return volume in µL from projected area (px²) and scale (µm/px).

    Use the observed diameter below 48.7 µm. Continue the same cubic above
    238.2 µm for volume statistics only. Check is_extrapolated before using
    a droplet in concentration estimates.
    """
    d_eq = projected_diameter_um(area_px, scale_bar)
    diameter = d_eq
    if area_px >= projected_area_px2(MIN_FITTED_DIAMETER_UM, scale_bar):
        diameter = (3.085817e-06 * d_eq ** 3
                    - 2.368324e-03 * d_eq ** 2
                    + 1.070568e+00 * d_eq)
    return math.pi * diameter**3 / 6 * 1e-9


def main():
    """Simulate BINARY droplet quantification process."""
    import openpyxl as op

    # Simulation parameters
    NUM_DROPLETS = 5000
    SCALE_BAR = 1.72
    SAVE_PATH = "simulated_quantification_binary.xlsx"

    # Generate simulated droplet areas
    np.random.seed(42)
    areas = np.random.lognormal(mean=5, sigma=0.5, size=NUM_DROPLETS)

    # 1. 修改为二分类随机生成 (0=Neg, 1=Pos)
    print("Generating binary simulation data...")
    classes = np.random.choice([0, 1], size=NUM_DROPLETS, p=[0.7, 0.3])

    # 全部液滴估算体积，仅非外推液滴参与浓度计算。
    volumes = np.array([calculate_volume(a, SCALE_BAR) for a in areas])
    extrapolated = np.array([is_extrapolated(a, SCALE_BAR) for a in areas])
    vols_neg = volumes[~extrapolated & (classes == 0)].tolist()
    vols_pos = volumes[~extrapolated & (classes == 1)].tolist()

    # Calculate statistics
    N_total = len(vols_neg) + len(vols_pos)

    # 3. 直接计算单靶标浓度
    print("\n--- Single Target Quantification ---")
    start = time.time()

    # 核心：直接传入阳性和阴性体积列表
    concentration = get_concentration(vols_pos, vols_neg)

    elapsed = time.time() - start
    print(f"Calculation time: {elapsed:.6f} seconds")
    print(f"Result: {concentration:.4f} copies/μL")

    # Save results
    workbook = op.Workbook()
    sheet = workbook.active
    sheet.append(["Parameter", "Value"])
    sheet.append(["Concentration (copies/μL)", concentration])
    sheet.append(["Positive Droplets", len(vols_pos)])
    sheet.append(["Negative Droplets", len(vols_neg)])
    sheet.append(["Droplets for concentration", N_total])
    sheet.append(["Total Droplets", len(volumes)])
    sheet.append(["Extrapolated droplets", int(extrapolated.sum())])
    sheet.append(["Total volume (µL)", math.fsum(volumes)])
    sheet.append(["Extrapolated volume (µL)", math.fsum(volumes[extrapolated])])
    workbook.save(SAVE_PATH)
    print(f"Simulation saved to {SAVE_PATH}")


if __name__ == "__main__":
    import numpy as np  # Required for simulation
    main()
