
"""Workflow:
Calibrating an eSSVI surface to market data.
- market data is pre-prepped in dataprep.py module
- calibrate function is in slice.py module

- CALIBRATE_SLICE:
- load market data
- calibrate eSSVI per slice:
    - seed rho, phi using wings, fit surface under no-arbitrage constraints using penalising cost function

- CALIBRATE_TERM:
- calibration of term structure done in term.py module:
    - fit a spline through the calibrated thetas
- output calibrated surface parameters

- VISUALISE_SURFACE:
    - plot market vs model volatilities
    - done in visualise.py module"""

import numpy as np
import pandas as pd
from scipy.optimize import minimize
import matplotlib.pyplot as plt

class Slice:
    def __init__(self, df):
        self.df = df

        # Extract useful fields
        self.spot = df['Spot'].iloc[0]
        self.T = df['yte'].iloc[0]
        self.k = df['logm']
        self.tv = df['tv']
        self.fwd = df['fwd'].iloc[0]
        self.atm_k = df['atm_logm'].iloc[0]
        self.atm_theta = df['atm_tv'].iloc[0]

        # Parameters
        self.rho = None
        self.phi = None
        self.psi = None
        self.theta = None

    def ssvi_tv(self, rho, psi):
        """Calculate total variance using SSVI parameterisation."""
        theta = self.atm_theta - rho * psi * self.atm_k
        phi = psi/theta
        tv = theta / 2 * (1 + rho * phi * self.k + np.sqrt((phi * self.k + rho)**2 + (1 - rho**2)))
        return tv
    
    def tv2vol(self, tv):
        """Convert total variance to volatility."""
        vol = np.sqrt(tv / self.T)
        return vol
    
    def vol2tv(self, vol):
        """Convert volatility to total variance."""
        tv = vol**2 * self.T
        return tv
    
    def weights(self):
        """Calculate weights for each option. We use a capped inverse of bid-offer spread."""
        # Weirdly the bid-ask spread is wider ATM so we don't use inverse, as we wish to fit best ATM
        data = (self.df['ask'] - self.df['bid'])
        cap = np.percentile(data, 90) # Capped at 90th percentile
        return np.clip(data, None, cap)
    
    def calibrate(self, prior_params=None, method="scipy"):
        """Calibrate SSVI slice"""
        
        def loss(psi, params):
            # Compute mean squared error in implied vol space
            weights, rho, prior_params = params
            tv = self.ssvi_tv(rho, psi)
            residuals = self.tv2vol(self.tv) - self.tv2vol(tv)
            loss = np.average(residuals**2, weights=weights)

            # Penalise butterfly arbitrage
            psi_sq_max = 4/(1+abs(rho)) * (self.atm_theta - rho * psi * self.atm_k)
            if psi**2 > psi_sq_max:
                loss += 1e6
            theta = self.atm_theta - rho * psi * self.atm_k
            phi = psi/theta
            # Penalise calendar arbitrage
            if prior_params is not None:
                p_theta, p_rho, p_psi = prior_params
                
                if theta < p_theta or psi < p_psi or psi < max((p_psi - p_rho*p_psi)/(1-rho),(p_psi + p_rho * p_psi)/(1+rho)):
                    loss += 1e6
            if phi <= 0 or theta <= 0:
                loss += 1e6
            return loss

        
        # We do 2 grid searches over rho, one coarse and one fine
        def search(rho_space):
            best_loss = np.inf
            best_params = None
            for rho in rho_space:
                params = (weights, rho, prior_params)
                if method == "scipy": # Optimise using scipy
                    # No bounds for psi
                    res = minimize(loss, x0=0.1, args=(params,), method='L-BFGS-B')
                    if res.fun < best_loss:
                        best_loss = res.fun
                        best_params = (rho, res.x[0])
                else:
                    # Grid search (noticed local minima issues with scipy sometimes)
                    # We use a coarse grid and then refine around the minimum
                    # Could also write as recursive function
                    psi_space = np.linspace(-100, 100, 200)
                    losses = [loss(psi, params) for psi in psi_space]
                    min_idx = np.argmin(losses)
                    if losses[min_idx] < best_loss:
                        best_loss = losses[min_idx]
                        best_params = (rho, psi_space[min_idx])
                    # Refine search         
                    psi_space = np.linspace(psi_space[min_idx] - 1, psi_space[min_idx] + 1, 100)
                    losses = [loss(psi, params) for psi in psi_space]
                    min_idx = np.argmin(losses)
                    if losses[min_idx] < best_loss:
                        best_loss = losses[min_idx]
                        best_params = (rho, psi_space[min_idx])
            return best_loss, best_params
        
        rho_space = np.linspace(-0.99, 0.99, 20)

        weights = self.weights()
        best_loss, best_params = search(rho_space)
        # Fine search
        rho_space = np.linspace(best_params[0] - 0.1, best_params[0] + 0.1, 20)
        best_loss, best_params = search(rho_space)

        self.rho, self.psi = best_params
        self.theta = self.atm_theta - self.rho * self.psi * self.atm_k
        self.phi = self.psi/self.theta

        return best_loss
    
    def vis_tv(self, logm=True, vol=False):
        """Visualise market vs model total variance"""
        tv_model = self.ssvi_tv(self.rho, self.psi).values
        tv_market = self.tv.values
        bid_tv_market = self.vol2tv(self.df['bid_iv']).values
        ask_tv_market = self.vol2tv(self.df['ask_iv']).values
        k_market = self.k.values
        if not logm:
            k_market = (self.fwd / np.exp(self.k)).values  # Convert log-moneyness to strike
        if vol:
            tv_model = self.tv2vol(tv_model)
            tv_market = self.tv2vol(tv_market)
            bid_tv_market = self.tv2vol(bid_tv_market)
            ask_tv_market = self.tv2vol(ask_tv_market)
            scaled_weights = self.weights().values * np.max(tv_model) / np.max(self.weights().values)
        else:
            scaled_weights = self.weights().values
        
        plt.figure(figsize=(10,6))
        
        #Set plot limits based on market data ranges
        k_min = min(k_market)
        k_max = max(k_market)
        tv_min = min(min(tv_market), min(bid_tv_market))
        tv_max = max(max(tv_market), max(ask_tv_market))
        plt.xlim(k_min - 0.1 * abs(k_min), k_max + 0.1 * abs(k_max))
        plt.ylim(tv_min - 0.1 * abs(tv_min), tv_max + 0.1 * abs(tv_max))
        plt.scatter(k_market, tv_market, label='Market TV', color='blue')
        plt.scatter(k_market, bid_tv_market, label='Market Bid', color='blue', marker="x")
        plt.scatter(k_market, ask_tv_market, label='Market Ask', color='blue', marker="x")
        plt.plot(k_market, tv_model, label='SSVI Model TV', color='blue')
        plt.plot(k_market, scaled_weights, label='Weights',color='red')
        plt.xlabel('Log-moneyness')
        plt.ylabel('Total Variance')
        plt.title(f'SSVI Slice Calibration (T={self.T:.2f} years)')
        plt.legend()
        plt.grid()
        plt.show()
