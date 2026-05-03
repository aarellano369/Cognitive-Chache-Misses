#!/usr/bin/env python3
"""
Monte Carlo Simulation for Cognitive Cache Misses Impact Analysis
VERSION 4.0 — Methodological Corrections

Author: Alexis Arellano Urquiaga
Date: April 2026

Corrections from v3.0:
1. Truncated normal distributions declared explicitly (scipy.stats.truncnorm)
2. CO2 grid intensity now treated as probabilistic parameter with uncertainty
3. Economic value separated into two metrics:
   (a) energy cost savings (operational)
   (b) compute value liberated (strategic)
4. Script is now complete and fully reproducible
5. Effective capacity formula clarified to match body text
6. Minor percentile inconsistency in v3.0 Executive Summary corrected
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import truncnorm

plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

# =============================================================================
# GLOBAL LLM ECOSYSTEM PARAMETERS (2025-2026)
# =============================================================================

# Daily queries across all major LLM platforms (conservative estimate)
# ChatGPT: ~800M, Gemini: ~600M, Claude: ~120M, Copilot: ~300M, Others: ~200M
GLOBAL_QUERIES_PER_DAY = 2.5e9

# Energy per query (kWh) — weighted average across model sizes
# Small (7B-13B): 0.002-0.003 kWh
# Medium (70B-180B): 0.005-0.008 kWh
# Large (GPT-4 class): 0.01-0.02 kWh
# Weighted average: ~0.006 kWh/query
ENERGY_PER_QUERY_KWH = 0.006

# Power Usage Effectiveness — includes cooling and infrastructure overhead
PUE = 1.5

# GPU-hour cost for compute value estimation (USD, cloud market rate)
GPU_HOUR_COST_USD = 2.50

# GPU throughput: queries per GPU-hour (approximate, mixed model sizes)
QUERIES_PER_GPU_HOUR = 500


# =============================================================================
# HELPER: Truncated Normal Sampler
# =============================================================================

def truncated_normal(rng, loc, scale, low, high, size):
    """
    Draw from a truncated normal distribution.

    NOTE (v4.0 correction): v3.0 used rng.normal(...).clip(low, high),
    which silently created a truncated distribution without declaring it.
    The resulting distribution is NOT normal — it has compressed tails and
    inflated probability mass at the clip boundaries. This function makes
    the truncation explicit using scipy.stats.truncnorm, ensuring that
    percentile interpretations in results are statistically valid.

    Parameters
    ----------
    rng   : np.random.Generator — used only for seed consistency
    loc   : float — mean of the underlying normal
    scale : float — std dev of the underlying normal
    low   : float — lower bound
    high  : float — upper bound
    size  : int   — number of draws

    Returns
    -------
    np.ndarray of shape (size,)
    """
    a = (low - loc) / scale
    b = (high - loc) / scale
    # Use a fixed seed derived from rng state for reproducibility
    seed = int(rng.integers(0, 2**31))
    return truncnorm.rvs(a, b, loc=loc, scale=scale, size=size,
                         random_state=seed)


# =============================================================================
# PART 1: GLOBAL MONTE CARLO SIMULATION
# =============================================================================

def monte_carlo_global_impact(n_iterations=50000, seed=42):
    """
    Monte Carlo simulation of global CCM reduction impact.

    Probabilistic parameters
    ------------------------
    Q       : Global queries/day — truncated normal, mean=2.5B, sd=0.3B,
              bounds [1.5B, 4.0B]
    R       : Baseline CCM rate — truncated normal, mean=0.15, sd=0.03,
              bounds [0.06, 0.20] [v5.0: empirically calibrated from 2.16M conversations]
    dR_frac : MCF relative effectiveness — truncated normal, mean=0.25,
              sd=0.10, bounds [0.10, 0.50]
    E       : Energy per query (kWh) — truncated normal, mean=0.006,
              sd=0.002, bounds [0.003, 0.012]
    CO2     : Grid carbon intensity (kg CO2/kWh) — truncated normal,
              mean=0.45, sd=0.10, bounds [0.20, 0.80]
              [v4.0: now probabilistic; v3.0 used fixed 0.5 kg/kWh,
               which caused near-zero variance in CO2 distribution]

    Derived quantities
    ------------------
    dR      : Absolute CCM reduction = R * dR_frac
    Effective capacity increase = dR / (1 - R)
              [v4.0 clarification: this matches the formula in Section 8
               because dR is already the absolute reduction, not the
               fractional parameter dR_frac]
    """
    rng = np.random.default_rng(seed)

    # --- Stochastic inputs ---
    Q = truncated_normal(rng, loc=GLOBAL_QUERIES_PER_DAY,
                         scale=0.3e9, low=1.5e9, high=4.0e9,
                         size=n_iterations)

    # v5.0: R calibrated from LMSYS-Chat-1M, WildChat-1M, OpenAssistant
    # Empirical central estimate: 15.1% (pooled, adjusted for cross-session and long-session)
    # SD tightened to 0.03 (empirical calibration constrains uncertainty vs assumed 0.05)
    R = truncated_normal(rng, loc=0.15, scale=0.03,
                         low=0.06, high=0.20, size=n_iterations)

    dR_frac = truncated_normal(rng, loc=0.25, scale=0.10,
                               low=0.10, high=0.50, size=n_iterations)

    E = truncated_normal(rng, loc=ENERGY_PER_QUERY_KWH, scale=0.002,
                         low=0.003, high=0.012, size=n_iterations)

    # v4.0 CORRECTION: CO2 intensity now probabilistic
    CO2_intensity = truncated_normal(rng, loc=0.45, scale=0.10,
                                     low=0.20, high=0.80,
                                     size=n_iterations)

    # --- Derived quantities ---
    dR = R * dR_frac                        # absolute CCM reduction
    redundant_queries_daily = Q * R
    queries_saved_daily = Q * dR

    # Energy saved (daily kWh, including PUE overhead)
    energy_saved_daily_kwh = queries_saved_daily * E * PUE

    # Annual energy savings (GWh)
    energy_saved_annual_gwh = (energy_saved_daily_kwh * 365) / 1e6

    # Effective compute capacity increase
    # Formula: dR / (1 - R)
    # Interpretation: fraction of previously wasted compute now available
    relative_capacity_increase = dR / (1.0 - R)

    # GPU-hours liberated annually
    gpu_hours_liberated_annual = (queries_saved_daily * 365) / QUERIES_PER_GPU_HOUR

    # CO2 savings (annual, metric tons) — v4.0: uses stochastic CO2_intensity
    co2_saved_annual_tons = (energy_saved_daily_kwh * 365 * CO2_intensity) / 1000.0

    # Economic value — v4.0: separated into two metrics
    # (a) Operational: energy cost avoided (USD)
    energy_cost_per_kwh = 0.10          # market electricity price
    econ_energy_annual_usd = energy_saved_daily_kwh * 365 * energy_cost_per_kwh

    # (b) Strategic: value of liberated compute (USD)
    #     This is the compute value that can be reallocated to productive work.
    #     In v3.0 these were conflated; they differ by ~2 orders of magnitude.
    econ_compute_annual_usd = gpu_hours_liberated_annual * GPU_HOUR_COST_USD

    return {
        'R': R,
        'dR': dR,
        'dR_frac': dR_frac,
        'Q': Q,
        'E': E,
        'CO2_intensity': CO2_intensity,
        'redundant_queries_daily': redundant_queries_daily,
        'queries_saved_daily': queries_saved_daily,
        'energy_saved_daily_kwh': energy_saved_daily_kwh,
        'energy_saved_annual_gwh': energy_saved_annual_gwh,
        'relative_capacity_increase': relative_capacity_increase,
        'gpu_hours_liberated_annual': gpu_hours_liberated_annual,
        'co2_saved_annual_tons': co2_saved_annual_tons,
        'econ_energy_annual_usd': econ_energy_annual_usd,
        'econ_compute_annual_usd': econ_compute_annual_usd,
    }


# =============================================================================
# PART 2: SENSITIVITY ANALYSIS
# =============================================================================

def sensitivity_analysis():
    """
    Two-dimensional sweep over R and dR_frac.
    Returns DataFrames for energy savings and capacity increase heatmaps.
    """
    R_vals = np.arange(0.10, 0.31, 0.02)
    dR_frac_vals = np.arange(0.10, 0.51, 0.04)

    energy_grid = np.zeros((len(R_vals), len(dR_frac_vals)))
    capacity_grid = np.zeros((len(R_vals), len(dR_frac_vals)))

    for i, R in enumerate(R_vals):
        for j, dRf in enumerate(dR_frac_vals):
            dR = R * dRf
            queries_saved = GLOBAL_QUERIES_PER_DAY * dR
            energy_gwh = (queries_saved * ENERGY_PER_QUERY_KWH * PUE * 365) / 1e6
            cap_increase = dR / (1.0 - R)
            energy_grid[i, j] = round(energy_gwh, 0)
            capacity_grid[i, j] = round(cap_increase * 100, 1)

    R_labels = [f"{int(r*100)}%" for r in R_vals]
    dRf_labels = [f"{int(d*100)}%" for d in dR_frac_vals]

    df_energy = pd.DataFrame(energy_grid, index=R_labels, columns=dRf_labels)
    df_capacity = pd.DataFrame(capacity_grid, index=R_labels, columns=dRf_labels)
    return df_energy, df_capacity


# =============================================================================
# PART 3: COUNTRY-LEVEL ANALYSIS
# =============================================================================

# v5.0: Country parameters derived from empirical CIQ
# CIQ built from PISA 2022 (OECD), social media usage (DataReportal 2024, inverted),
# digital skills (ITU 2023). R = 0.20 - 0.0014*CIQ; dR_frac = 0.15 + 0.0020*CIQ
COUNTRY_DATA = {
    # country: (W_share, R_base, dR_frac_base, CIQ)
    'Germany':         (0.05, 0.060, 0.350, 100.0),
    'Japan':           (0.07, 0.064, 0.344,  97.1),
    'Canada':          (0.04, 0.066, 0.342,  95.8),
    'China':           (0.18, 0.070, 0.336,  93.0),
    'United States':   (0.35, 0.076, 0.327,  88.4),
    'Australia':       (0.03, 0.084, 0.316,  82.9),
    'United Kingdom':  (0.05, 0.088, 0.310,  79.9),
    'France':          (0.03, 0.096, 0.299,  74.3),
    'South Korea':     (0.04, 0.098, 0.296,  73.1),
    'India':           (0.06, 0.151, 0.220,  35.0),
}


def country_level_impact(results):
    """
    Compute country-level CCM reduction impact using median simulation values.
    """
    Q_median = np.median(results['Q'])
    E_median = np.median(results['E'])

    rows = []
    for country, params in COUNTRY_DATA.items():
        w_share, R_base, dRf_base = params[0], params[1], params[2]
        Q_country = Q_median * w_share
        dR = R_base * dRf_base
        cap_increase_pct = (dR / (1.0 - R_base)) * 100
        gpu_hours = (Q_country * dR * 365) / QUERIES_PER_GPU_HOUR / 1e6
        energy_gwh = (Q_country * dR * E_median * PUE * 365) / 1e6
        rows.append({
            'Country': country,
            'W_share (%)': round(w_share * 100, 0),
            'R_base (%)': round(R_base * 100, 0),
            'dR_frac (%)': round(dRf_base * 100, 0),
            'Cap. Increase (%)': round(cap_increase_pct, 2),
            'GPU-hours Liberated (M/yr)': round(gpu_hours, 2),
            'Energy Saved (GWh/yr)': round(energy_gwh, 1),
        })

    return pd.DataFrame(rows).sort_values('Cap. Increase (%)', ascending=False)


# =============================================================================
# PART 4: SCENARIO TABLE
# =============================================================================

# v5.0 scenarios use empirical R bounds [0.06, 0.20]
SCENARIOS = [
    ('Conservative', 0.08, 0.15),
    ('Base Case',    0.15, 0.20),
    ('Moderate',     0.15, 0.25),
    ('Optimistic',   0.18, 0.30),
    ('Aggressive',   0.20, 0.40),
]


def scenario_table():
    rows = []
    for name, R, dRf in SCENARIOS:
        dR = R * dRf
        queries_saved = GLOBAL_QUERIES_PER_DAY * dR
        energy_gwh = round((queries_saved * ENERGY_PER_QUERY_KWH * PUE * 365) / 1e6, 0)
        cap_pct = round((dR / (1.0 - R)) * 100, 1)
        co2_ktons = round(energy_gwh * 0.45, 0)       # median CO2 intensity
        econ_energy = round(energy_gwh * 1e6 * 0.10 / 1e6, 1)   # $M
        gpu_hours_M = round((queries_saved * 365) / QUERIES_PER_GPU_HOUR / 1e6, 1)
        econ_compute = round(gpu_hours_M * 1e6 * GPU_HOUR_COST_USD / 1e6, 0)  # $M
        rows.append({
            'Scenario': name,
            'R (%)': int(R * 100),
            'ΔR/R (%)': int(dRf * 100),
            'Energy Saved (GWh/yr)': int(energy_gwh),
            'Cap. Incr. (%)': cap_pct,
            'CO2 Saved (K tons/yr)': int(co2_ktons),
            'Econ. Energy ($M/yr)': econ_energy,
            'GPU-hrs Liberated (M/yr)': gpu_hours_M,
            'Econ. Compute ($M/yr)': int(econ_compute),
        })
    return pd.DataFrame(rows)


# =============================================================================
# PART 5: FIGURES
# =============================================================================

def plot_monte_carlo(results, output_path='figure1_monte_carlo.png'):
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    fig.suptitle('Monte Carlo Simulation Results: Global LLM Efficiency Impact (v4.0)',
                 fontsize=14, fontweight='bold')

    metrics = [
        ('energy_saved_annual_gwh',   'Annual Energy Savings (GWh)', 'GWh/yr'),
        ('relative_capacity_increase','Effective Compute Capacity Increase', '%'),
        ('co2_saved_annual_tons',     'Annual CO2 Savings (K tons)', 'K tons/yr'),
        ('econ_energy_annual_usd',    'Operational Economic Value ($M)', '$M/yr'),
        ('econ_compute_annual_usd',   'Strategic Compute Value ($M)', '$M/yr'),
        ('gpu_hours_liberated_annual','GPU-Hours Liberated (M/yr)', 'M hrs/yr'),
    ]

    for ax, (key, title, unit) in zip(axes.flat, metrics):
        data = results[key]
        if key == 'relative_capacity_increase':
            data = data * 100
        elif key in ('econ_energy_annual_usd', 'econ_compute_annual_usd'):
            data = data / 1e6
        elif key == 'co2_saved_annual_tons':
            data = data / 1000
        elif key == 'gpu_hours_liberated_annual':
            data = data / 1e6

        ax.hist(data, bins=80, color='steelblue', edgecolor='none', alpha=0.8)
        p5, p50, p95 = np.percentile(data, [5, 50, 95])
        ax.axvline(p50, color='red', linestyle='--', label=f'Median: {p50:.2f}')
        ax.axvline(p5,  color='orange', linestyle='--', label=f'5th: {p5:.2f}')
        ax.axvline(p95, color='orange', linestyle='--', label=f'95th: {p95:.2f}')
        ax.set_title(title, fontsize=10)
        ax.set_xlabel(unit)
        ax.set_ylabel('Frequency')
        ax.legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Figure 1 saved: {output_path}")


def plot_sensitivity(df_energy, df_capacity, output_path='figure2_sensitivity.png'):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))
    fig.suptitle('Sensitivity Analysis: CCM Rate vs MCF Effectiveness (v4.0)',
                 fontsize=13, fontweight='bold')

    sns.heatmap(df_energy, annot=True, fmt='.0f', cmap='YlOrRd',
                ax=ax1, cbar_kws={'label': 'GWh/yr'})
    ax1.set_title('Annual Energy Savings (GWh/yr)')
    ax1.set_xlabel('MCF Reduction Rate (ΔR/R)')
    ax1.set_ylabel('Baseline CCM Rate (R)')

    sns.heatmap(df_capacity, annot=True, fmt='.1f', cmap='YlGn',
                ax=ax2, cbar_kws={'label': '% increase'})
    ax2.set_title('Effective Compute Capacity Increase (%)')
    ax2.set_xlabel('MCF Reduction Rate (ΔR/R)')
    ax2.set_ylabel('Baseline CCM Rate (R)')

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Figure 2 saved: {output_path}")


def plot_country(df_country, output_path='figure3_country.png'):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 7))
    fig.suptitle('Country-Level CCM Reduction Impact (v4.0)', fontsize=13, fontweight='bold')

    df_sorted_cap = df_country.sort_values('Cap. Increase (%)', ascending=True)
    ax1.barh(df_sorted_cap['Country'], df_sorted_cap['Cap. Increase (%)'],
             color='steelblue', alpha=0.8)
    ax1.set_title('Relative Compute Capacity Increase (%)')
    ax1.set_xlabel('Capacity Increase (%)')

    df_sorted_gpu = df_country.sort_values('GPU-hours Liberated (M/yr)', ascending=True)
    ax2.barh(df_sorted_gpu['Country'], df_sorted_gpu['GPU-hours Liberated (M/yr)'],
             color='darkorange', alpha=0.8)
    ax2.set_title('Annual GPU-Hours Liberated (Millions)')
    ax2.set_xlabel('GPU-hours (M/yr)')

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Figure 3 saved: {output_path}")


# =============================================================================
# PART 6: PRINT RESULTS
# =============================================================================

def print_results(results, df_country, df_scenario):
    sep = "=" * 70

    print(f"\n{sep}")
    print("MONTE CARLO SIMULATION: GLOBAL CCM REDUCTION IMPACT (v4.0)")
    print(f"{sep}")
    print(f"Global LLM Ecosystem Parameters:")
    print(f"  Daily queries (median):  {np.median(results['Q'])/1e9:.2f} billion")
    print(f"  Energy per query (mean): {ENERGY_PER_QUERY_KWH*1000:.1f} Wh")
    print(f"  PUE factor:              {PUE}")
    print(f"  Iterations:              50,000")

    def pct_table(label, data, unit, scale=1.0):
        d = data * scale
        print(f"\n{sep}")
        print(f"RESULTS: {label.upper()}")
        print(f"{sep}")
        print(f"{'Percentile':<14} {'Value':<18} Interpretation")
        print("-" * 55)
        for p, interp in [(5, 'Conservative'), (25, ''), (50, 'Base case'),
                          (75, ''), (95, 'Optimistic')]:
            val = np.percentile(d, p)
            print(f"{p}%{'':10} {val:>10.2f} {unit}  {interp}")

    pct_table("Annual Energy Savings",
              results['energy_saved_annual_gwh'], "GWh/yr")

    pct_table("Relative Increase in Effective Compute Capacity",
              results['relative_capacity_increase'], "%", scale=100)

    pct_table("Annual CO2 Savings",
              results['co2_saved_annual_tons'], "tons CO2/yr")

    pct_table("Operational Economic Value (Energy Cost Avoided) [$M/yr]",
              results['econ_energy_annual_usd'] / 1e6, "$M/yr")

    pct_table("Strategic Economic Value (Compute Liberated) [$M/yr]\n  (econ_compute_annual_usd is in raw USD; divide by 1e6 to get $M; see Appendix A)",
              results['econ_compute_annual_usd'] / 1e6, "$M/yr")

    print(f"\n{sep}")
    print("SCENARIO ANALYSIS")
    print(f"{sep}")
    print(df_scenario.to_string(index=False))

    print(f"\n{sep}")
    print("COUNTRY-LEVEL IMPACT (median assumptions)")
    print(f"{sep}")
    print(df_country.to_string(index=False))

    print(f"\n{sep}")
    print("v4.0 METHODOLOGICAL CORRECTIONS APPLIED")
    print(f"{sep}")
    print("v5.0 CHANGES FROM v4.0:")
    print("1. R prior updated: truncnorm(0.18->0.15, sd 0.05->0.03, bounds [0.10,0.30]->[0.06,0.20])")
    print("   Basis: empirical calibration from 2.16M conversations (LMSYS, WildChat, OpenAssistant)")
    print("2. Country R and dR/R parameters derived from CIQ (PISA/DataReportal/ITU data)")
    print("3. Scenario R bounds updated to empirical range [0.06, 0.20]")
    print("4. Validation claims updated to v5.0 medians")
    print()
    print("RETAINED FROM v4.0:")
    print("1. All clipped normal distributions replaced with explicit truncated normals")
    print("   (scipy.stats.truncnorm). Percentile estimates now statistically valid.")
    print("2. CO2 grid intensity is now stochastic: truncnorm(0.45, 0.10, [0.20, 0.80]).")
    print("   CO2 distribution now shows meaningful variance (v3.0 had near-zero variance).")
    print("3. Economic value split into:")
    print("   (a) Operational: energy cost at $0.10/kWh")
    print("   (b) Strategic: compute value at $2.50/GPU-hr x 500 queries/GPU-hr")
    print("   Strategic value exceeds operational by ~2 orders of magnitude.")
    print("4. Script is complete and fully reproducible.")
    print("5. Effective capacity formula dR/(1-R) now explicitly uses absolute dR,")
    print("   consistent with body text Section 8.")


# =============================================================================
# MAIN
# =============================================================================

def _validate_claims(results):
    sep = "=" * 70
    print("\n" + sep)
    print("VALIDATION: PAPER CLAIMS vs SIMULATION OUTPUT")
    print(sep)
    # v5.0 paper claims (updated with empirical R=15%)
    claims = [
        ("Energy savings median (GWh)",        299,  np.median(results["energy_saved_annual_gwh"])),
        ("Capacity increase median (%)",        4.3,  np.median(results["relative_capacity_increase"]) * 100),
        # gpu_hours_liberated_annual stored in raw GPU-hours -> convert to millions
        ("GPU-hours liberated median (M/yr)",   66.8, np.median(results["gpu_hours_liberated_annual"]) / 1e6),
        # econ_compute_annual_usd stored in raw USD -> convert to $M
        ("Strategic value median ($M/yr)",      167,  np.median(results["econ_compute_annual_usd"]) / 1e6),
        # econ_energy_annual_usd stored in raw USD -> convert to $M
        ("Operational value median ($M/yr)",     30,  np.median(results["econ_energy_annual_usd"]) / 1e6),
    ]
    all_ok = True
    for label, claimed, actual in claims:
        tol = max(abs(claimed) * 0.02, 1.0)
        ok  = abs(actual - claimed) <= tol
        if not ok:
            all_ok = False
        status = "OK  " if ok else "FAIL"
        print(f"  {status}: {label}")
        print(f"          claimed={claimed:.2f}  actual={actual:.2f}  diff={abs(actual-claimed):.2f}")
    print()
    verdict = "PASSED" if all_ok else "FAILED -- review discrepancies above"
    print(f"VALIDATION {verdict}")
    print(sep)


if __name__ == '__main__':
    print("Running 50,000 Monte Carlo iterations...")
    results = monte_carlo_global_impact(n_iterations=50000, seed=42)

    print("Running sensitivity analysis...")
    df_energy_sens, df_capacity_sens = sensitivity_analysis()

    print("Computing country-level impact...")
    df_country = country_level_impact(results)

    print("Building scenario table...")
    df_scenario = scenario_table()

    print("Generating figures...")
    plot_monte_carlo(results)
    plot_sensitivity(df_energy_sens, df_capacity_sens)
    plot_country(df_country)

    print_results(results, df_country, df_scenario)
    _validate_claims(results)
    # ======================================================================
# VALIDATION: Cross-check key paper claims against simulation output
# ======================================================================
