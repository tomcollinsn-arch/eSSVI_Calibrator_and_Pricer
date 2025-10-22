import numpy as np
from sklearn.linear_model import HuberRegressor
from scipy.optimize import minimize
from scipy.optimize import basinhopping
from scipy.stats import norm
import math
import itertools
from calibrate_surface import slice
from matplotlib import pyplot as plt
import time
class Surface:
    """ Entire vol surface, we store the individual slices here.
    Calibration prevents butterfly and calendar arbitrage.
    """
    def __init__(self, df):
        if df is None:
            raise ValueError("surface_df cannot be None")
        
        # Setup dictionary to contain each slice, of format {T: ESSVISlice}
        self.slices = {}
        self.calibrated_slices = {}
        self.df = df
        # Populate self.slices
        self.build_slices()
        # Setup dict to contain calibrated params for each slice, of format {T: (rho, phi, theta)}
        self.params = {}
        self.Ts = sorted(self.slices.keys())
    
    # We can load pre-calibrated params to save time
    def load_calibrated_params(self, filepath):
        """ Load pre-calibrated params from a .npy file """
        self.params = np.load(filepath, allow_pickle=True).item()
        print(f"Loaded calibrated surface parameters from {filepath}")
        # Update calibrated_slices with loaded params
        for T, (rho, phi, theta) in self.params.items():
            
            slice_obj = self.slices[T]
            slice_obj.rho = rho
            slice_obj.phi = phi
            slice_obj.theta = theta
            slice_obj.psi = phi * theta
            self.calibrated_slices[T] = slice_obj

        return self.params
    
    def build_slices(self):
        """ Build ESSVISlice objects for each maturity in the df """
        unique_dtes = self.df['dte'].unique()
        for dte in unique_dtes:
            slice_df = self.df[self.df['dte'] == dte]
            slice_obj = slice.Slice(slice_df)
            self.slices[round(slice_obj.T, 6)] = slice_obj
            # Sort slices by maturity
            self.slices = dict(sorted(self.slices.items()))


    
    def calibrate_surface(self, save=True):
        """ Calibrate the surface
        """
        #1. Fit each first slice using slice calibration
        #2. Fit second slice, passing slice 1 params as prior
        #3. Repeat, the calibration function will penalise calendar arbitrage
        #4. We implement a linear parameter interpolation to allow us to call
        #   the TV function at any T and or strike
        
        def calibrate_slice_helper(slice_obj, prior_params=None):
            """ Calibrate a single slice with given prior params
            """
            loss = slice_obj.calibrate(prior_params=prior_params)
            return loss
        
        # Sequentially calibrate each slice, passing prior params
        params = {}
        prior_params = None
        total_loss = 0
        for T, slice_obj in self.slices.items():
            start_time = time.time()
            loss = calibrate_slice_helper(slice_obj, prior_params=prior_params)
            self.params[T] = (slice_obj.rho, slice_obj.phi, slice_obj.theta)
            prior_params = (slice_obj.theta, slice_obj.rho, slice_obj.psi)
            self.calibrated_slices[T] = slice_obj
            total_loss += loss
            end_time = time.time()
            elapsed_time = end_time - start_time
            print(f"Calibrated slice T={T:.4f}, in time {elapsed_time:.4f}s: rho={slice_obj.rho:.4f}, phi={slice_obj.phi:.4f}, psi={slice_obj.psi:.4f}, theta={slice_obj.theta:.4f}, loss={loss:.6f}")
        # We also allow for saving the calibrated params as calibration takes ~5mins
        if save:
            np.save("C:/Users/epic0/OneDrive/essvi4/data/calibrated_surface_params.npy", self.params)
            print("Saved calibrated surface parameters to calibrated_surface_params.npy")
        return total_loss
    
    def interpolate_params(self, T):
        """ Interpolate parameters and fwd for a given maturity T """
        # Get sorted list of maturities
        maturities = list(self.params.keys())
        maturities.sort()
        
        # For times before the first maturity, use the first maturity's values
        # but scale the forward appropriately for the time difference
        if T <= maturities[0]:
            rho, phi, theta = self.params[maturities[0]]
            fwd = self.slices[maturities[0]].fwd
            return rho, phi, theta, fwd
        elif T >= maturities[-1]:
            rho, phi, theta = self.params[maturities[-1]]
            fwd = self.slices[maturities[-1]].fwd
            return rho, phi, theta, fwd
        else:
            # We use numpy.interp for linear interpolation
            rho_values = [self.params[m][0] for m in maturities]
            phi_values = [self.params[m][1] for m in maturities]
            theta_values = [self.params[m][2] for m in maturities]
            fwd_values = [self.slices[m].fwd for m in maturities]
            rho = np.interp(T, maturities, rho_values)
            phi = np.interp(T, maturities, phi_values)
            theta = np.interp(T, maturities, theta_values)
            fwd = np.interp(T, maturities, fwd_values)
            
            return rho, phi, theta, fwd
    def compute_tv(self, T, k, rho, phi, theta):
        """ Compute total variance using SSVI formula """
        tv = theta / 2 * (1 + rho * phi * k + np.sqrt((phi * k + rho)**2 + (1 - rho**2)))
        return tv
    def tv(self, T, k, logm=True, vol=False):
        """ Get the total variance for a given maturity T and strike k 
        
        Args:
            T: Time to expiry
            k: Strike (if logm=False) or log-moneyness (if logm=True)
            logm: If True, k is already log-moneyness. If False, k is strike price.
            vol: If True, return volatility. If False, return total variance.
        """
        if T not in self.calibrated_slices:
            # If not calibrated, interpolate parameters
            rho, phi, theta, fwd = self.interpolate_params(T)
        else:
            # If calibrated, use the calibrated parameters
            rho = self.calibrated_slices[T].rho
            phi = self.calibrated_slices[T].phi
            theta = self.calibrated_slices[T].theta
            fwd = self.calibrated_slices[T].fwd
        
        # Convert strike to log-moneyness if needed
        if not logm:
            k = np.log(k / fwd)
        # k is now log-moneyness in both cases
        
        # Clamp log-moneyness to the bounds of available market data
        # Find the closest available slice to get log-moneyness bounds
        closest_T = min(self.slices.keys(), key=lambda x: abs(x - T))
        slice_logm = self.slices[closest_T].k
        min_logm = np.min(slice_logm)
        max_logm = np.max(slice_logm)
        
        # Clamp k to the market data range
        if k > max_logm:
            k = max_logm
        elif k < min_logm:
            k = min_logm
        
        tv = self.compute_tv(T, k, rho, phi, theta)
        if vol:
            return np.sqrt(tv / T)
        else:
            return tv
        
    def vis_surface(self, k_min=-1, k_max=0.2, num_k=150, num_T=30, vol=False, logm=True):
        """ Visualise the entire surface """
        
        # Overlay the market data points
        
        market_k = self.df['logm']
  
        market_T = self.df['yte'] 
        market_tv = self.df['tv']
        if vol:
            market_tv = np.sqrt(market_tv / market_T)
        if not logm:
            market_k = self.df['Strike']
            k_min = self.df['Strike'].min()
            k_max = self.df['Strike'].max()
        k_values = np.linspace(k_min, k_max, num_k)
        T_values = np.linspace(min(self.Ts), max(self.Ts), num_T)
        K, T = np.meshgrid(k_values, T_values)
        TV = np.zeros_like(K)
        
        for i in range(num_T):
            for j in range(num_k):
                TV[i, j] = self.tv(T[i, j], K[i, j], logm=logm, vol=vol)

        fig = plt.figure(figsize=(10, 7))
        ax = fig.add_subplot(111, projection='3d')

        ax.plot_surface(K, T, TV, cmap='viridis', alpha=0.7)
        for T in self.Ts:
            #Recalling we rounded to 6 d.p. we need tolerance = 5e-7
            market_k = self.df[(self.df['yte'] - T) < 5e-7]['logm']
            market_T = self.df[(self.df['yte'] - T) < 5e-7]['yte']
            market_tv = self.df[(self.df['yte'] - T) < 5e-7]['tv']
            if vol:
                market_tv = np.sqrt(market_tv / market_T)
            if not logm:
                market_k = self.df[(self.df['yte'] - T) < 5e-7]['Strike']
            ax.scatter(market_k, market_T, market_tv, c='red', alpha=0.5)
        
        if logm:
            ax.set_xlabel('Log-Moneyness (k)')
        else:
            ax.set_xlabel('Strike (K)')
        if vol:
            ax.set_zlabel('Implied Volatility (IV)')
            ax.set_title('Implied Volatility Surface')
        else:
            ax.set_zlabel('Total Variance (TV)')
            ax.set_title('Total Variance Surface')
        ax.set_ylabel('Time to Expiry (T)')
        
        plt.legend()
        
        plt.show()