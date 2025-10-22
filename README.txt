TOM COLLINSON 21/10/2025

***
This a series of modules with the intention of calibrating and investigating an eSSVI surface

We prepare a series of SPX option quotes, develop a framework to fit an individual slice (1 tenor)
to the quotes, then sequentially fit all tenors available in the SPX dataset. Individual slice
calibration obeys butterfly arbitrage by using a custom loss function which penalises this,
and the entire surface also obeys calendar arbitrage by imposing conditions on the sequentially
calibrated parameters.

The calibrated surface is then used to back out local volatilities using the Dupire formula. This
allows us to evolve stock prices, and hence build a Monte Carlo model for exotic option pricing.
We use the model to price a cliquet (or ratchet) option, which is a series of forward starting options.

Finally, we assess the calibration of our surface.
***

***
MODULES:
---
calibrate_display_surface.py
This module allows us to either prepare, or load pre-prepared SPX option quotes (obtained from CBOE),
then either calibrate the surface to the quotes, or load pre-calibrated parameters.
Finally we may plot the entire surface, and its individual slices. Plots include the market data
which the surface/slice is calibrated to. Calibration is weighted by big-ask spread.
---

---
cliquet_pricer.py
This module prices a simple cliquet option by backing out the local vol from a calibrated eSSVI surface
using the Dupire local volatility formula. This local vol is used to evolve a process following geometric
brownian motion allowing us to simulate index paths, and hence price the option via Monte Carlo methods.
We repeat the simulated index paths,using the realised paths to compute the value of the cliquet option.
---

---
test_surface_errors.py
This module allows us to investigate the error in our calibration. We compare the surface implied
volatility to the market IV. We also convert these IVs into option prices and include the bid-offer
spread in price error plots to assess if our fit is within the 'market error', i.e. the bid-ask. Price
error is plotted in bps (1% of 1%) of the forward price of the options.
---

---
The remaining modules are used to calibrate the slices and surfaces, prepare the SPX input data,
provide Monte Carlo simulation, and compute an option's value given a realised path.
---

***

***
Comments:

The project was fun to implement and used a range of skills and knowledge developed at University and
at work: The classes Simulation Techniques and Stochastic Processes enabled the me to build the pricing
module, and knowledge of volatility surfaces when working in derivatives valuation motivated the project
and gave me significant foundational knowledge.

Analysis of the test_surface_errors output clearly shows our 'formula' (technically eSSVI is not a model)
has a poor fit, especially in the longer tenors. We can look at the individual calibrated slices in
calibrate_display_surface.py and it is clear that the eSSVI slice shape doesn't match market data.
Market data shows implied variance is approximately linear in log moneyness at the wings, which our 
parametrisation does not capture. At short tenors this linearity occurs very close to ATM which the
slices especially struggle to capture.

The theta reparametrisation means we are guaranteed to fit to the ATMF TV, however for longer expiries it
appears our forward value is lower than expected - despite backing out forward prices using put-call parity,
we clearly fit to the left wing, with a much poorer fit on the right wing.

Despite this, we still produce realistic looking IVs/TVs and can compute a semi-realistic cliquet price.
There is no visibility of real cliquet prices online so we cannot assess the accuracy of our results.

Were I to recreate this project, significant attention would be devoted to indiviual slice fitting and data
cleansing. I would accurate forward prices to guarantee good ATM fits before calibrating the entire surface.
Next I would consider introducing new parameters for the wing calibration, e.g. representing the IV-log moneyness gradient,
assuming an asympototically linear fit. Finally I would gather a greater tenor range of market data to calibrate
up to 2 years in the future, then obtain real cliquet prices in order to provide a comparison.

