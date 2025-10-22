import os
import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import sys
import os

# Make repo root importable so tests can import the local package modules
repo_root_for_import = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if repo_root_for_import not in sys.path:
    sys.path.insert(0, repo_root_for_import)

from calibrate_surface.surface import Surface


def black76_price(F, K, T, sigma, option_type="call"):
    """Black-76 price for forward F, strike K, time T and vol sigma (annual).

    option_type: "call" or "put".
    Assumes zero discounting (DF=1)."""
    if T <= 0 or sigma <= 0 or F <= 0 or K <= 0:
        return np.nan
    vol_sqrt_t = sigma * math.sqrt(T)
    if vol_sqrt_t == 0:
        # intrinsic
        if option_type == "call":
            return max(F - K, 0.0)
        else:
            return max(K - F, 0.0)
    # Black d1/d2 using forwards
    lnFK = math.log(F / K)
    d1 = (lnFK + 0.5 * sigma * sigma * T) / vol_sqrt_t
    d2 = d1 - vol_sqrt_t
    from math import erf, sqrt
    # use scipy-like normal cdf approximation if scipy not available
    def N(x):
        return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))

    if option_type == "call":
        return F * N(d1) - K * N(d2)
    else:
        return K * N(-d2) - F * N(-d1)


def main():
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    data_path = os.path.join(repo_root, "data", "spx_quotedata_prepped.csv")
    params_path = os.path.join(repo_root, "data", "calibrated_surface_params.npy")

    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Market CSV not found: {data_path}")

    df = pd.read_csv(data_path)

    # Keep only rows with a valid implied vol
    df = df[~df['iv'].isnull()].copy()

    surf = Surface(df)
    if os.path.exists(params_path):
        surf.load_calibrated_params(params_path)
    else:
        raise FileNotFoundError(
            "Calibrated surface params not found. Please create 'data/calibrated_surface_params.npy'"
        )

    iv_errors = []
    price_errors_bips = []
    half_spreads_bips = []
    ks = []
    Ts = []

    # iterate rows and compute metrics
    for _, row in df.iterrows():
        T = float(row.get('yte', row.get('dte', np.nan)))
        k = float(row['logm'])
        market_iv = float(row['iv'])

        # surface implied vol (annual)
        try:
            surface_iv = surf.tv(T, k, logm=True, vol=True)
        except Exception:
            surface_iv = np.nan

        if np.isnan(surface_iv) or market_iv <= 0:
            iv_err = np.nan
        else:
            iv_err = 100.0 * (surface_iv - market_iv) / market_iv
            # Use absolute error
            iv_err = abs(iv_err)

        # price error: pick the OTM side (call if call_otm True else put)
        fwd = float(row['fwd'])
        K = fwd * math.exp(k)
        call_otm = bool(row.get('call_otm', False))
        opt_type = "call" if call_otm else "put"

        predicted_price = black76_price(fwd, K, T, surface_iv, option_type=opt_type)

        # market mid price per side
        market_mid = np.nan
        if opt_type == 'call' and 'c_mid' in row:
            market_mid = float(row.get('c_mid', np.nan))
        elif opt_type == 'put' and 'p_mid' in row:
            market_mid = float(row.get('p_mid', np.nan))

        # Express price error in basis points relative to forward: (pred - market)/fwd * 1e4
        if fwd == 0 or np.isnan(predicted_price) or np.isnan(market_mid):
            price_err_bips = np.nan
        else:
            price_err_bips = 10000.0 * (predicted_price - market_mid) / fwd
            # Use absolute error
            price_err_bips = abs(price_err_bips)

        # Compute half bid-ask spread in bips for the market option (use call/put specific bid/ask if present)
        market_bid = np.nan
        market_ask = np.nan
        if opt_type == 'call':
            market_bid = row.get('call_bid', np.nan)
            market_ask = row.get('call_ask', np.nan)
        else:
            market_bid = row.get('put_bid', np.nan)
            market_ask = row.get('put_ask', np.nan)
        # fallback to generic bid/ask columns
        if (market_bid is None or (isinstance(market_bid, float) and np.isnan(market_bid))) and 'bid' in row:
            market_bid = row.get('bid', np.nan)
        if (market_ask is None or (isinstance(market_ask, float) and np.isnan(market_ask))) and 'ask' in row:
            market_ask = row.get('ask', np.nan)

        try:
            market_bid = float(market_bid)
        except Exception:
            market_bid = np.nan
        try:
            market_ask = float(market_ask)
        except Exception:
            market_ask = np.nan

        if fwd == 0 or np.isnan(market_bid) or np.isnan(market_ask):
            half_spread_bips = np.nan
        else:
            half_spread = 0.5 * (market_ask - market_bid)
            half_spread_bips = 10000.0 * (half_spread) / fwd

        iv_errors.append(iv_err)
        price_errors_bips.append(price_err_bips)
        half_spreads_bips.append(half_spread_bips)
        ks.append(k)
        Ts.append(T)

    df['iv_error_pct'] = iv_errors
    df['price_error_bips'] = price_errors_bips
    df['half_spread_bips'] = half_spreads_bips

    # Per-slice summaries
    summaries = df.groupby('yte').agg(
        n_points=('iv', 'size'),
        iv_rmse_pct=('iv_error_pct', lambda x: np.sqrt(np.nanmean((x) ** 2))),
        iv_mean_pct=('iv_error_pct', lambda x: np.nanmean(x)),
        price_rmse_bips=('price_error_bips', lambda x: np.sqrt(np.nanmean((x) ** 2))),
        price_mean_bips=('price_error_bips', lambda x: np.nanmean(x)),
    )

    print("Per-maturity summary (first 10 rows):")
    print(summaries.head(10))

    # Plot IV % error vs log-moneyness
    # IV error scatter across surface (mask NaNs)
    outdir = os.path.join(repo_root, 'tests', 'out')
    os.makedirs(outdir, exist_ok=True)
    fig, ax = plt.subplots(figsize=(12, 6))
    mask_iv = ~np.isnan(df['iv_error_pct'].values)
    sc = ax.scatter(df['logm'].values[mask_iv], df['iv_error_pct'].values[mask_iv], c=df['yte'].values[mask_iv], cmap='viridis', s=6, alpha=0.8)
    fig.colorbar(sc, ax=ax, label='T (years)')
    ax.axhline(0, color='k', lw=0.7)
    ax.set_xlabel('Log-moneyness (k)')
    ax.set_ylabel('IV error (%) (surface vs market)')
    ax.set_title('Per-point IV % error across surface')
    ax.grid(alpha=0.3)
    fig1 = os.path.join(outdir, 'iv_error_pct_vs_logm.png')
    fig.savefig(fig1, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved IV error plot to {fig1}")

    # Plot price error in bips vs log-moneyness
    # Split plots by tenor to keep them readable; save one plot per maturity
    tenor_dir = os.path.join(outdir, 'price_by_tenor')
    os.makedirs(tenor_dir, exist_ok=True)
    grouped = df.groupby('yte')
    for Tval, group in grouped:
        if group.shape[0] == 0:
            continue
        # Deduplicate by log-moneyness: keep the quote with smallest half-spread when duplicates exist
        grp = group.copy()
        # Ensure half_spread_bips exists
        if 'half_spread_bips' in grp.columns:
            grp_sorted = grp.sort_values(by=['half_spread_bips'], na_position='last')
        else:
            grp_sorted = grp
        grp_unique = grp_sorted.drop_duplicates(subset=['logm'], keep='first')
        # Sort by log-moneyness for nicer plots
        grp_unique = grp_unique.sort_values(by='logm')

        fig, ax = plt.subplots(figsize=(10, 5))
        # plot only non-NaN points
        x = grp_unique['logm'].values
        y = grp_unique['price_error_bips'].values
        hs = grp_unique['half_spread_bips'].values if 'half_spread_bips' in grp_unique.columns else np.full_like(x, np.nan)
        mask_y = ~np.isnan(y)
        mask_hs = ~np.isnan(hs)
        # scatter absolute price errors (only where available)
        if np.any(mask_y):
            ax.scatter(x[mask_y], y[mask_y], s=20, alpha=0.8, label='abs price error (bips)')
        # scatter half-spread points (only where available)
        if np.any(mask_hs):
            ax.scatter(x[mask_hs], hs[mask_hs], s=30, alpha=0.9, marker='x', color='red', label='half-spread (bips)')
        ax.axhline(0, color='k', lw=0.7)
        ax.set_xlabel('Log-moneyness (k)')
        ax.set_ylabel('Price error (bips of forward)')
        ax.set_title(f'Price error (bips) vs k — T={Tval:.6f} yrs (n={len(grp_unique)})')
        ax.grid(alpha=0.3)
        ax.legend()
        fname = os.path.join(tenor_dir, f'price_error_bips_T_{Tval:.6f}.png')
        fig.savefig(fname, dpi=150, bbox_inches='tight')
        plt.close(fig)
    print(f"Saved per-tenor price error plots to {tenor_dir}")

    # Also save numeric results for further analysis
    out_csv = os.path.join(outdir, 'surface_errors_by_point.csv')
    df.to_csv(out_csv, index=False)
    print(f"Saved per-point error CSV to {out_csv}")


if __name__ == '__main__':
    main()
