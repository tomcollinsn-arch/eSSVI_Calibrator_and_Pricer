
"""Workflow:
Prep data:
- filter DTE to within a range (e.g., 30-365 days)
- filter out options with bid/ask ratio < a certain threshold
- compute and append various columns:

- save prepped data to a new CSV for future use without re-prepping
"""


import pandas as pd
import numpy as np
from scipy.stats import norm
from scipy.optimize import brentq


def black_scholes_price_forward(df, sigma_col, option_type='call'):
    """Calculate Black-Scholes option price using forward prices.
    
    Args:
        df: DataFrame with 'fwd', 'Strike', 'yte' columns
        sigma_col: Column name containing volatility values
        option_type: 'call' or 'put'
    
    Returns:
        Series of option prices
    """
    F = df['fwd']  # Forward price
    K = df['Strike']
    T = df['yte']
    sigma = df[sigma_col]
    
    d1 = (np.log(F / K) + 0.5 * sigma**2 * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    
    if option_type == 'call':
        return np.exp(-0.0 * T) * (F * norm.cdf(d1) - K * norm.cdf(d2))
    else:  # put
        return np.exp(-0.0 * T) * (K * norm.cdf(-d2) - F * norm.cdf(-d1))


def calculate_implied_volatilities_forward(df, price_col):
    """Calculate implied volatilities using forward prices.
    
    Args:
        df: DataFrame with all necessary columns including 'fwd'
        price_col: Column name containing option prices ('bid', 'ask', or 'mid')
    
    Returns:
        Series of implied volatilities
    """
    def implied_vol_single(price, F, K, T, is_call):
        """Calculate implied volatility for a single option using forward price."""
        if pd.isna(price) or price <= 0:
            return np.nan
        
        # Intrinsic value using forward price
        intrinsic = max(0, F - K) if is_call else max(0, K - F)
        if price <= intrinsic * np.exp(-0.0 * T):  # Discounted intrinsic
            return np.nan
        
        def price_diff(sigma):
            d1 = (np.log(F / K) + 0.5 * sigma**2 * T) / (sigma * np.sqrt(T))
            d2 = d1 - sigma * np.sqrt(T)
            
            if is_call:
                bs_price = np.exp(-0.0 * T) * (F * norm.cdf(d1) - K * norm.cdf(d2))
            else:
                bs_price = np.exp(-0.0 * T) * (K * norm.cdf(-d2) - F * norm.cdf(-d1))
            
            return bs_price - price
        
        try:
            return brentq(price_diff, 0.001, 5.0, xtol=1e-6)
        except ValueError:
            return np.nan
    
    # Apply to each row
    result = []
    for idx, row in df.iterrows():
        iv = implied_vol_single(
            row[price_col], 
            row['fwd'], 
            row['Strike'], 
            row['yte'], 
            row['call_otm']
        )
        result.append(iv)
    
    return pd.Series(result, index=df.index)


def prep_input(fp, save=False):
    """Prepares input data for analysis.

    Args:
        df (pd.DataFrame): Input dataframe containing options data.
        dte_min (int): Minimum days to expiration to filter options.
        dte_max (int): Maximum days to expiration to filter options.
    Returns:
        pd.DataFrame: Prepped dataframe with additional computed columns.
    """
    df = pd.read_csv(fp)
    df = df.rename(columns={'Bid':'call_bid', 'Ask':'call_ask', 'Bid.1':'put_bid', 'Ask.1':'put_ask', 'DTE':'dte'})
    fields = list(df.columns.values)

    # Print fields for reference
    print(f"Fields in input data: {fields}")

    # Prep df filter
    df['valid_call'] = (df['call_bid'] != 0) & (df['call_ask'] != 0)
    df['valid_put'] = (df['put_bid'] != 0) & (df['put_ask'] != 0)
    ratio = 1.1
    df['realistic_call'] = df['valid_call'] & ((df['call_ask'] / df['call_bid']) < ratio)
    df['realistic_put'] = df['valid_put'] & ((df['put_ask'] / df['put_bid']) < ratio)

    # Determine datasource (call or put) - we use the OTM option so intrinsic value is 0
    # Temporary log-moneyness using spot (for filtering only)
    temp_logm = np.log(df['Strike'] / df['Spot'])  # ln(K/S) - standard convention
    df['call_otm'] = temp_logm > 0  # Calls are OTM when K > S (positive log-moneyness)
    df['filter'] = np.where(df['call_otm'], df['realistic_call'], df['realistic_put'])

    # Filter df
    df = df[df['filter']]

    # Compute useful numbers
    df['c_mid'] = (df['call_bid'] + df['call_ask']) / 2
    df['p_mid'] = (df['put_bid'] + df['put_ask']) / 2
    df['bid'] = np.where(df['call_otm'], df['call_bid'], df['put_bid'])
    df['ask'] = np.where(df['call_otm'], df['call_ask'], df['put_ask'])
    df['mid'] = (df['bid'] + df['ask']) / 2

    df['yte'] = df['dte'] / 365 # Years to expiration

    # Calculate forward prices first (needed for correct log-moneyness)
    expiries = df['dte'].unique()
    
    for expiry in expiries:
        # We get fwd price from put-call parity (using atm call and put), 1 per expiry
        subset = df[df['dte'] == expiry]
        atm_idx = (subset['Strike'] - subset['Spot']).abs().argsort()[:1]
        atm_call = subset.iloc[atm_idx]['c_mid'].values[0]
        atm_put = subset.iloc[atm_idx]['p_mid'].values[0]
        fwd = atm_call - atm_put + subset.iloc[atm_idx]['Strike'].values[0]  # Corrected put-call parity
        df.loc[df['dte'] == expiry, 'fwd'] = fwd

    # Now calculate correct log-moneyness using forward prices
    df['logm'] = np.log(df['Strike'] / df['fwd'])  # Standard convention: ln(K/F)

    # Now calculate implied volatilities using forward prices
    df['iv'] = calculate_implied_volatilities_forward(df, 'mid')
    df['bid_iv'] = calculate_implied_volatilities_forward(df, 'bid')
    df['ask_iv'] = calculate_implied_volatilities_forward(df, 'ask')
    
    df['tv'] = df['yte'] * df['iv']**2 # Total variance

    # Calculate ATM values for calibration
    for expiry in expiries:
        subset = df[df['dte'] == expiry]
        atm_idx = (subset['Strike'] - subset['Spot']).abs().argsort()[:1]
        
        # For the calibration process we also need atm logm and atm tv
        atm_logm = subset.iloc[atm_idx]['logm'].values[0]
        atm_tv = subset.iloc[atm_idx]['tv'].values[0]

        # Update original df
        df.loc[df['dte'] == expiry, 'atm_logm'] = atm_logm
        df.loc[df['dte'] == expiry, 'atm_tv'] = atm_tv
    # Save df to csv
    if save:
        df.to_csv("C:/Users/epic0/OneDrive/essvi4/data/spx_quotedata_prepped.csv", index=False)

    # Data is now prepped
    return df
