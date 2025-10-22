import pandas as pd
import prep_input.prep_input as prep
import calibrate_surface.slice as slice
import calibrate_surface.surface as surface
import visualise.visualise as vis
import numpy as np
import os
from pathlib import Path

def main():

    # Set up relative filepaths
    dirname = Path.cwd()
    df_fp = os.path.join(dirname, 'data/spx_quotedata.csv')
    df_prepped_fp = os.path.join(dirname, 'data/spx_quotedata_prepped.csv')
    params_fp = os.path.join(dirname, 'data/calibrated_surface_params.npy')

    # We can either load the prepped spx options df or prepare it manually
    # Manual prep can take some time due to the manual calculation of bid/ask implied vol
    #df = prep.prep_input(df_fp, save=True)
      
    df = pd.read_csv(df_prepped_fp)

    ssvi_surface = surface.Surface(df)
    # We load the pre calibrated parameters. Alternatively we may compute them ourselves
    #ssvi_surface.calibrate_surface(save=True)
    ssvi_surface.load_calibrated_params(params_fp)
    
    # We visualise the surface...
    ssvi_surface.vis_surface(vol=True, logm=True)
    # ... and the individual slices    
    for slice in ssvi_surface.calibrated_slices.values():
        slice.vis_tv(logm=True, vol=True)
    


if __name__ == "__main__":
    main()
    input()

   