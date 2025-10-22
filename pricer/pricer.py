# Monte Carlo Pricing Module
# Uses calibrated SSVI surface to compute local volatility and simulate stock paths
# Built on existing essvi4 framework

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from abc import ABC, abstractmethod

# Import existing modules
from calibrate_surface.surface import Surface

class LocalVolatilityModel:
    """Local volatility model using Dupire formula with SSVI surface"""
    
    def __init__(self, surface, finite_diff_eps=1e-4):
        self.surface = surface
        self.eps = finite_diff_eps
        
    def local_vol(self, t, S):
        """Compute local volatility using Dupire formula"""
        # Handle case where t is less than minimum available time
        min_t = min(self.surface.Ts)
        if t < min_t:
            t = min_t
        
        # Get forward price using surface interpolation
        _, _, _, F_t = self.surface.interpolate_params(t)
        
        # Debug: Check for problematic F_t values
        if F_t <= 0 or not np.isfinite(F_t):
            print(f"DEBUG: Invalid F_t in local_vol: t={t:.6f}, F_t={F_t}, S={S}")
            print(f"  Min surface time: {min(self.surface.Ts):.6f}")
            print(f"  Available times: {sorted(self.surface.Ts)}")
            return 0.2  # Return fallback volatility
        
        # Handle zero or negative stock prices
        if S <= 0:
            print(f"DEBUG: Zero/negative stock price in local_vol: S={S}, t={t:.6f}")
            return 0.2  # Return fallback volatility
        
        # Log-moneyness
        k = np.log(S / F_t)
        
        # Total variance at (t, k)
        w = self.surface.tv(t, k, logm=True, vol=False)
        
        if w <= 0 or t <= 0:
            return np.sqrt(self.surface.tv(t, 0, logm=True, vol=False) / t)
        
        # Finite difference derivatives
        if t > self.eps:
            w_t_plus = self.surface.tv(t + self.eps, k, logm=True, vol=False)
            w_t_minus = self.surface.tv(t - self.eps, k, logm=True, vol=False)
            dw_dt = (w_t_plus - w_t_minus) / (2 * self.eps)
        else:
            w_t_plus = self.surface.tv(t + self.eps, k, logm=True, vol=False)
            dw_dt = (w_t_plus - w) / self.eps
        
        # dw/dk and d2w/dk2
        w_k_plus = self.surface.tv(t, k + self.eps, logm=True, vol=False)
        w_k_minus = self.surface.tv(t, k - self.eps, logm=True, vol=False)
        dw_dk = (w_k_plus - w_k_minus) / (2 * self.eps)
        d2w_dk2 = (w_k_plus - 2*w + w_k_minus) / (self.eps**2)
        
        # Dupire formula (forward measure)
        numerator = dw_dt
        denominator = 1 - (k/w) * dw_dk + 0.25 * (dw_dk)**2 + d2w_dk2
        
        if denominator <= 0 or numerator <= 0:
            return np.sqrt(w / t)
        
        local_var = numerator / denominator
        return np.sqrt(max(local_var, 1e-6))

class StockPathSimulator:
    """Simulates stock paths using local volatility model"""
    
    def __init__(self, local_vol_model):
        self.local_vol_model = local_vol_model
        self.surface = local_vol_model.surface
    
    def simulate_paths(self, S0, times, n_paths, random_seed=None):
        """Simulate stock price paths using local volatility"""
        if random_seed is not None:
            np.random.seed(random_seed)
        
        n_steps = len(times)
        dt = np.diff(times)
        paths = np.zeros((n_paths, n_steps))
        paths[:, 0] = S0
        
        # Pre-generate random numbers
        dW = np.random.normal(0, 1, (n_paths, n_steps-1))
        
        print(f"Simulating {n_paths} paths over {n_steps} time steps...")
        
        for i in range(n_steps - 1):
            t = times[i]
            dt_i = dt[i]
            S_current = paths[:, i]
            
            # Get forward drift using surface interpolation
            _, _, _, F_t = self.surface.interpolate_params(t)
            _, _, _, F_t_next = self.surface.interpolate_params(t + dt_i)
            
            # Forward drift
            drift = np.log(F_t_next / F_t) / dt_i
            
            # Compute local volatility for each path
            local_vols = np.array([self.local_vol_model.local_vol(t, s) for s in S_current])
            
            # Euler scheme
            paths[:, i+1] = S_current * np.exp(
                (drift - 0.5 * local_vols**2) * dt_i + local_vols * np.sqrt(dt_i) * dW[:, i]
            )
            
            if (i + 1) % 50 == 0:
                print(f"  Completed step {i+1}/{n_steps-1}")
        
        print("Path simulation completed.")
        return paths
    
    def plot_sample_paths(self, paths, times, n_plot=10, title="Stock Price Paths"):
        """Plot a sample of simulated paths"""
        plt.figure(figsize=(12, 8))
        
        # Plot first n_plot paths
        for i in range(min(n_plot, paths.shape[0])):
            plt.plot(times, paths[i, :], alpha=0.7, linewidth=1, label=f'Path {i+1}' if i < 5 else '')
        
        plt.xlabel('Time (years)')
        plt.ylabel('Stock Price')
        plt.title(title)
        plt.grid(True, alpha=0.3)
        
        # Add some statistics
        min_prices = np.min(paths, axis=0)
        max_prices = np.max(paths, axis=0)
        mean_prices = np.mean(paths, axis=0)
        
        plt.plot(times, mean_prices, 'k--', linewidth=2, label='Mean', alpha=0.8)
        plt.plot(times, min_prices, 'r:', linewidth=2, label='Min', alpha=0.8)
        plt.plot(times, max_prices, 'g:', linewidth=2, label='Max', alpha=0.8)
        
        plt.legend()
        plt.tight_layout()
        
        # Also plot log scale to see small values
        plt.figure(figsize=(12, 8))
        for i in range(min(n_plot, paths.shape[0])):
            plt.semilogy(times, np.maximum(paths[i, :], 1e-10), alpha=0.7, linewidth=1, label=f'Path {i+1}' if i < 5 else '')
        
        plt.semilogy(times, np.maximum(mean_prices, 1e-10), 'k--', linewidth=2, label='Mean', alpha=0.8)
        plt.semilogy(times, np.maximum(min_prices, 1e-10), 'r:', linewidth=2, label='Min', alpha=0.8)
        
        plt.xlabel('Time (years)')
        plt.ylabel('Stock Price (log scale)')
        plt.title(title + ' - Log Scale')
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.show()
class ExoticOption(ABC):
    """Abstract base class for exotic options"""
    
    @abstractmethod
    def payoff(self, paths, times):
        """Calculate option payoff given simulated paths and time grid"""
        pass
class CliquetOption(ExoticOption):
    """
    Cliquet Option
    
    A cliquet option is a series of forward-starting at-the-money options that are
    automatically reset at predetermined dates.    
    Structure:
    - Reset dates: T1, T2, ..., Tn)
    - At each reset Ti, a new ATM option starts with strike = S(Ti)
    - Each period contributes: max(S(Ti+1)/S(Ti) - 1, 0) for calls
    - Final payoff: sum of all period payoffs (or compound structure)
    """
    
    def __init__(self, expiry, reset_frequency=0.25, option_type='call', 
                 global_floor=None, global_cap=None):
        """
        Initialise cliquet option
        
        Args:
            expiry: Total option expiry in years
            reset_frequency: Time between resets (default: 0.25 = quarterly)
            option_type: 'call' or 'put' for each period
            global_floor: Minimum total payoff (default: None)
            global_cap: Maximum total payoff (default: None)
        """
        self.expiry = expiry
        self.reset_frequency = reset_frequency
        self.option_type = option_type.lower()
        self.global_floor = global_floor
        self.global_cap = global_cap
        
        # Calculate reset dates
        n_resets = int(expiry / reset_frequency)
        self.reset_dates = [i * reset_frequency for i in range(1, n_resets + 1)]
        if self.reset_dates[-1] < expiry:
            self.reset_dates.append(expiry)
            
    def payoff(self, paths, times):
        """Calculate cliquet option payoff"""
        n_paths = paths.shape[0]
        
        # Find indices for reset dates (including t=0)
        reset_indices = [0]  # Start with t=0
        for reset_date in self.reset_dates:
            idx = np.argmin(np.abs(times - reset_date))
            reset_indices.append(idx)
        
        payoffs = np.zeros(n_paths)
        
        for path_idx in range(n_paths):
            total_payoff = 0.0
            
            # For each reset period
            for i in range(len(reset_indices) - 1):
                start_idx = reset_indices[i]
                end_idx = reset_indices[i + 1]
                
                S_start = paths[path_idx, start_idx]  # Reset level (strike)
                S_end = paths[path_idx, end_idx]      # Final level
                
                # Period difference (absolute)
                period_diff = S_end - S_start
                
                # Calculate period payoff (forward-starting ATM option)
                if self.option_type == 'call':
                    period_payoff = max(period_diff, 0)
                else:  # put
                    period_payoff = max(-period_diff, 0)
                
                total_payoff += period_payoff
            
            # Apply global constraints if specified
            if self.global_floor is not None:
                total_payoff = max(total_payoff, self.global_floor)
            if self.global_cap is not None:
                total_payoff = min(total_payoff, self.global_cap)
                
            payoffs[path_idx] = total_payoff
        
        return payoffs

class MonteCarloPricer:
    """Monte Carlo option pricer using local volatility"""
    
    def __init__(self, surface):
        self.surface = surface
        self.local_vol_model = LocalVolatilityModel(surface)
        self.path_simulator = StockPathSimulator(self.local_vol_model)
        self.spot = surface.df['Spot'].iloc[0]
        
    def price_option(self, option, n_paths=5000, n_time_steps=None, random_seed=None):
        """Price an exotic option using Monte Carlo simulation"""
        print(f"\nPricing exotic option")
        print(f"Using {n_paths:,} Monte Carlo paths")
        
        # Create time grid
        max_time = getattr(option, 'expiry', 0.25)
        if n_time_steps is None:
            n_time_steps = max(50, int(max_time * 252))
        
        times = np.linspace(0, max_time, n_time_steps + 1)
        
        # Simulate paths
        paths = self.path_simulator.simulate_paths(self.spot, times, n_paths, random_seed)
        
        # Calculate payoffs
        payoffs = option.payoff(paths, times)
        
        # Calculate price and statistics
        option_price = np.mean(payoffs)
        std_error = np.std(payoffs) / np.sqrt(n_paths)
        
        results = {
            'price': option_price,
            'std_error': std_error,
            'min_payoff': np.min(payoffs),
            'max_payoff': np.max(payoffs),
            'fraction_itm': np.mean(payoffs > 0),
            'payoffs': payoffs,
            'sample_paths': paths[:min(1000, n_paths), ::max(1, len(times)//100)],
            'time_grid': times,
            'spot': self.spot
        }
        
        print(f"Option Price: ${option_price:.4f} +/- ${std_error:.4f}")
        print(f"Fraction ITM: {results['fraction_itm']:.1%}")
        
        return results
