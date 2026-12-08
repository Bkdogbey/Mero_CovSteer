# Covariance Steering for Stochastic Vehicle Path Planning

Python reproduction of K. Okamoto and P. Tsiotras, [*Optimal Stochastic Vehicle Path Planning Using Covariance Steering*](https://doi.org/10.1109/LRA.2019.2901546), IEEE RA-L, 2019.

The method optimizes a vehicle's mean trajectory and uncertainty under Gaussian chance constraints. Mixed-integer region selection handles obstacle avoidance.

## Run

Create the environment, then run the main script:

```bash
conda env create -f environment.yml
conda activate covsteer
python covsteer.py
```

**Main program:** `covsteer.py`. With licensed **MOSEK**, it optimizes the region assignments; **Clarabel** then solves the continuous covariance-steering problem for the selected route. The script runs the obstacle-free and double-slit comparisons, checks the constraints using Monte Carlo simulation (200,000 trajectories per case), and displays the figures.

Additional commands:

```bash
python covsteer.py --sweep                 # Re-optimize 11 upper-passage widths (MOSEK)
python -m scripts.sweep_figure             # Recreate the report's sweep figure from saved data
python covsteer.py --saved-routes          # Re-solve saved routes using Clarabel, without MOSEK
python -m unittest discover -s tests -v   # Check archived results and plot construction
```

The saved-routes option re-optimizes the controls but **does not** re-optimize or certify the region assignments. The `--sweep` option plots new results without overwriting the saved data.

## Results

| Experiment | Mean-only steering | Covariance steering |
| --- | --- | --- |
| Upper passage width 0.50 | Lower route, \(J=201.68\) | Upper route, \(J=116.42\) |
| Upper passage width 0.20 | Lower route | Lower route, \(J=139.08\) |

At width 0.50, covariance steering reduces expected control energy by **42.3%** relative to mean-only steering. The additional width study finds a route change between **0.250 and 0.225**: the cost of the upper route rises from 118.77 to 199.74, above the fixed lower-route cost of 139.08. This increase is mainly due to mean-control effort.

## Files

```text
covsteer.py                    Main implementation and experiments
environment.yml                Conda environment
results/routes.json            Saved region assignments for the main cases
results/width_sweep.json       Saved 11-width optimization results
scripts/sweep_figure.py        Two-panel sweep figure from saved results
tests/test_saved_results.py    Data and figure regression checks
```

## Scope and limitations

- The system parameters and boundary distributions follow the reference paper. Obstacle geometry was reconstructed from its figures.
- The reference paper uses different objective weights. This implementation minimizes expected control energy, so absolute costs are not directly comparable.
- Mean-only steering omits the terminal covariance constraint, which it cannot satisfy in these examples.
- The chance allowance \(\epsilon=0.001\) applies **per selected face at sampled times**, not to the whole trajectory.
- The sweep records transitions assigned to the upper region R3 and peak *mean* horizontal speed. At width 0.15 no feasible upper-route solution was returned; this is not a general proof of infeasibility.

**Reference:** K. Okamoto and P. Tsiotras, “Optimal Stochastic Vehicle Path Planning Using Covariance Steering,” *IEEE Robotics and Automation Letters*, vol. 4, no. 3, pp. 2276–2281, 2019. [DOI](https://doi.org/10.1109/LRA.2019.2901546).
