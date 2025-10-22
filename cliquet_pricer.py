# Example usage of Monte Carlo pricer with eSSVI surface

import sys
import os
import numpy as np
import pandas as pd

# Add parent directory to path to import modules
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Import modules
from calibrate_surface.surface import Surface
from pricer.pricer import MonteCarloPricer, CliquetOption

def main():
    """Price a cliquet option using existing surface. We price a fairly simple cliquet due to the available tenors and realistically calibrated strikes of the surface."""
        
    # Load prepped data
    df = pd.read_csv("data/spx_quotedata_prepped.csv")
    
    # Create surface object using existing Surface class
    surface = Surface(df)

    # Load pre-calibrated parameters
    surface.load_calibrated_params("data/calibrated_surface_params.npy")
    
    print(f"Surface loaded with {len(surface.Ts)} maturities")
    print(f"Spot price: ${surface.df['Spot'].iloc[0]:.2f}")
    print(f"Available maturities: {[f'{T:.3f}' for T in surface.Ts[:5]]}..." if len(surface.Ts) > 5 else [f'{T:.3f}' for T in surface.Ts])
    
    # Create the Monte Carlo pricer using surface
    pricer = MonteCarloPricer(surface)
    
    print("\n" + "="*60)
    print("CLIQUET OPTION PRICING")
    print("="*60)
    
    # Create cliquet option with monthly resets over 4 months
    # Expiry = 0.33 years (4 months) with monthly resets (1/12 years)
    cliquet = CliquetOption(
        expiry=0.33,           # 4 months expiry (within 0.01 < expiry < 0.49)
        reset_frequency=1/12,  # Monthly resets
        option_type='call'     # Call option
    )
    
    print(f"Pricing Cliquet Option:")
    print(f"  - Expiry: {cliquet.expiry:.3f} years (4 months)")
    print(f"  - Reset frequency: Monthly ({cliquet.reset_frequency:.3f} years)")
    print(f"  - Option type: {cliquet.option_type}")
    print(f"  - Reset dates: {[f'{date:.3f}' for date in cliquet.reset_dates]}")
    

    
    # Price the option
    result = pricer.price_option(cliquet, n_paths=500, random_seed=42)
    
    print("\nPricing Results:")
    print(f"  - Option Price: ${result['price']:.6f}")
    print(f"  - Standard Error: ${result['std_error']:.6f}")
    print(f"  - Min Payoff: {result['min_payoff']:.6f}")
    print(f"  - Max Payoff: {result['max_payoff']:.6f}")
    print(f"  - Fraction ITM: {result['fraction_itm']:.1%}")
    
    print("\nOption Structure:")
    print("  This cliquet option consists of 4 forward-starting ATM call options:")
    print("  - Period 1: max(S(1M)/S(0) - 1, 0)")
    print("  - Period 2: max(S(2M)/S(1M) - 1, 0)  [Forward-starting]")
    print("  - Period 3: max(S(3M)/S(2M) - 1, 0)  [Forward-starting]") 
    print("  - Period 4: max(S(4M)/S(3M) - 1, 0)  [Forward-starting]")
    print("  - Total payoff: Sum of all period payoffs")
    
    print(f"\nSimulation Details:")
    print(f"  - Used local volatility model with Dupire formula")
    print(f"  - Monte Carlo simulation with {len(result['payoffs']):,} paths")
    print(f"  - Time grid: {len(result['time_grid'])} steps")
    print(f"  - Current spot: ${result['spot']:.2f}")

if __name__ == "__main__":
    main()