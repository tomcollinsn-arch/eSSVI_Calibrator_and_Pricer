
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # for 3D surface plots
from calibrate_surface import slice


def plot_slice(slice_obj, plot_wgts = False, vol=True):
    """
    Plot a single ESSVI slice, with market vols (dots) and model vols (line).
    plot_wgts: if True, also plot the weights (scaled) used in calibration.
    vol: if True, plot implied vol; if False, plot total variance.
    """
    n_strikes = 200
    # Build a grid of strikes for smooth curve
    k_min = np.min(slice_obj.k)
    k_max = np.max(slice_obj.k)
    k_grid = np.linspace(k_min, k_max, n_strikes)
    if vol:
        model_vols = slice_obj.implied_vol(slice_obj.rho, slice_obj.phi, slice_obj.theta, k_grid, slice_obj.T)
    else:
        model_vols = slice_obj.total_variance(slice_obj.rho, slice_obj.phi, slice_obj.theta, k_grid)

    plt.figure(figsize=(8, 5))
    # Plot market data if available
    if slice_obj.k is not None and slice_obj.vol is not None:
        if vol:
            plt.scatter(slice_obj.k, slice_obj.vol,
                        color="red", label="Market vols", zorder=5)
        else:
            tv = slice_obj.vol2tv(slice_obj.vol, slice_obj.T)
            plt.scatter(slice_obj.k, tv,
                        color="red", label="Market total variance", zorder=5)
    if plot_wgts:
        wgts = slice_obj.generate_weights()
        if wgts is not None:
            scale = wgts.max()/slice_obj.vol.max()
            scaled_wgts = wgts / scale
            plt.scatter(slice_obj.k, scaled_wgts,
                        color="green", label="Weights (scaled)", zorder=5)
    # Plot fitted ESSVI curve
    plt.plot(k_grid, model_vols, color="blue", lw=2, label="ESSVI fit")

    plt.title(f"ESSVI Slice (T = {slice_obj.T:.2f} yrs)")
    plt.xlabel("Log-moneyness k = ln(K/F)")
    plt.ylabel("Implied Volatility")
    plt.legend()
    plt.grid(True, ls="--", alpha=0.6)
    plt.show()

def display_params(slice_obj):
        """Display calibrated parameters for each slice"""
        params = slice_obj.params  # or ESSVISurface.params if outside the class

        T = np.array(sorted(params.keys()))
        rho = np.array([params[t][0] for t in T])
        phi = np.array([params[t][1] for t in T])
        theta = np.array([params[t][2] for t in T])

        """# Min-max scaling to [0, 1]
        def minmax(x):
            return (x - np.min(x)) / (np.max(x) - np.min(x)) if np.max(x) > np.min(x) else x

        rho_scaled = minmax(rho)
        phi_scaled = minmax(phi)
        theta_scaled = minmax(theta)
        """
        rho_scaled = rho
        phi_scaled = phi

        fig, ax1 = plt.subplots(figsize=(8, 5))
        ax1.set_xlabel('Maturity T (years)')
        ax1.set_ylabel('Rho', color='tab:blue')
        ax1.plot(T, rho_scaled, label='rho (scaled)', color='tab:blue')
        ax1.tick_params(axis='y', labelcolor='tab:blue')

        ax2 = ax1.twinx()
        ax2.set_ylabel('Phi', color='tab:orange')
        ax2.plot(T, phi_scaled, label='phi (scaled)', color='tab:orange')
        ax2.tick_params(axis='y', labelcolor='tab:orange')

        fig.tight_layout()
        plt.title('eSSVI Parameters vs Maturity')
        plt.legend()
        plt.show()

        
       

def plot_surface(surface_obj):
    """
    Plot the ESSVI volatility surface in 3D.
    """

    n_strikes = 100
    n_maturities = len(surface_obj.slices)

    # Grid
    T_grid = list(surface_obj.slices.keys())
    market_k = np.concatenate([surface_obj.slices[T].k for T in T_grid])
    k_min, k_max= np.min(market_k), np.max(market_k)
    k_grid = np.linspace(k_min, k_max, n_strikes)
    

    # Evaluate vol surface
    vols = np.zeros((n_maturities, n_strikes))
    for i, T in enumerate(T_grid):
        # Interpolate slice parameters from nearest available
        slice_obj = surface_obj.get_slice(T)  # assume this method exists
        
        vols[i, :] = slice_obj.implied_vol(slice_obj.rho, slice_obj.phi, slice_obj.theta, k_grid, slice_obj.T)

    # Add market data points
    fig = plt.figure(figsize=(10, 6))
    ax = fig.add_subplot(111, projection="3d")
    
    market_T = np.concatenate([np.full_like(surface_obj.slices[T].k, T) for T in T_grid])
    market_vol = np.concatenate([surface_obj.slices[T].vol for T in T_grid])
    ax.scatter(market_T, market_k, market_vol, color='red', label='Market Data', zorder=5)

    # Plot
    K, T = np.meshgrid(k_grid, T_grid)
    
    
    surf = ax.plot_surface(T, K, vols, cmap="viridis", alpha=0.85)

    ax.set_title("ESSVI Volatility Surface")
    ax.set_xlabel("Maturity T (years)")
    ax.set_ylabel("Log-moneyness k")
    ax.set_zlabel("Implied Volatility")
    fig.colorbar(surf, shrink=0.6, aspect=10, label="Vol")
    plt.show()