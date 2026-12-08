# Covariance Steering for Stochastic Vehicle Path Planning

A Python reproduction of K. Okamoto and P. Tsiotras, **“Optimal Stochastic Vehicle Path Planning Using Covariance Steering,”** *IEEE Robotics and Automation Letters*, 4(3), 2276–2281 (2019). [Original paper](https://doi.org/10.1109/LRA.2019.2901546).

The planner optimizes the vehicle's **mean motion** and **state uncertainty** using an auxiliary-state linear feedback policy. Individual convex-region faces carry Gaussian chance constraints at the planning steps. Mixed-integer region assignments choose a route through obstacles.

This project is a **qualitative reproduction**, not an exact duplication of the paper's numerical costs. The Gaussian boundary conditions and dynamics follow the reference; the geometry is reconstructed from its figures, and this implementation uses a different objective: expected control energy, $J=J_{\mathrm{mean}}+J_{\mathrm{fb}}$.

## Key results

| Upper opening width | Policy | Chosen route | Expected control cost |
| --- | --- | --- | ---: |
| 0.50 | Mean-only steering, $K=0$ | Lower passage | 201.68 |
| 0.50 | Covariance steering | Upper passage | 116.42 |
| 0.20 | Covariance steering | Lower passage | 139.08 |

At width 0.50, covariance steering reduces expected control cost by **42.3%** relative to the mean-only baseline. The baseline omits the terminal covariance constraint because it is infeasible without feedback; the two methods therefore do **not** impose identical terminal covariance requirements.

The independent eleven-width study uses saved data in [`results/width_sweep.json`](results/width_sweep.json). The upper-route cost grows from 118.77 at width 0.250 to 199.74 at width 0.225, passing the fixed lower-route cost of 139.08. This increase is primarily due to **mean-control effort** rather than feedback effort. The route changes between these two tested widths; the exact switching point was not determined. At 0.150 no feasible upper-route solution was returned, which does not establish a general infeasibility threshold.

Monte Carlo validation uses 200,000 trajectories per case (seed 8). It checks selected-face violation frequencies, collisions at planning steps, and extra points between steps. **Risk $\epsilon=0.001$ applies per selected face at sampled times**; this is not a guarantee of a 0.1% whole-trip collision probability. Zero observed collisions in a sample likewise does not establish zero true risk.

## Files

| Path | Purpose |
| --- | --- |
| [`covsteer.py`](covsteer.py) | Main implementation: lifted dynamics, feedback optimization, region selection, Monte Carlo verification, and visualization |
| [`results/routes.json`](results/routes.json) | Saved mixed-integer region schedules for the main experiments |
| [`results/width_sweep.json`](results/width_sweep.json) | Archived eleven-width optimization results, including costs, R3 assignment counts, and peak horizontal speeds |
| [`scripts/sweep_figure.py`](scripts/sweep_figure.py) | Reproduces the final report's **two-panel** width-sweep figure from saved JSON |
| [`notebooks/covsteer_pipeline.ipynb`](notebooks/covsteer_pipeline.ipynb) | Step-by-step teaching notebook (includes duplicated explanatory code) |
| [`covsteer_demo.py`](covsteer_demo.py) | Classroom animation with simplified, fixed slit-crossing schedule |
| [`covsteer_demo_simple.py`](covsteer_demo_simple.py) | Smaller standalone example with saved route schedules |
| [`environment.yml`](environment.yml) | Conda environment specification |

**Source of truth:** `covsteer.py` implements the full solver pipeline; `results/width_sweep.json` holds the archived values reported in the paper. The notebook and demos are teaching aids and should not be used to infer additional optimization guarantees.

## Setup

```bash
conda env create -f environment.yml
conda activate covsteer
```

A [MOSEK academic license](https://www.mosek.com/products/academic-licenses/) is needed to **re-optimize the mixed-integer region assignments**. By default, if a valid MOSEK license is not available, the main script uses the archived region schedules in `results/routes.json` and re-solves the continuous convex problem with **Clarabel**. The saved schedules are not themselves new global-optimality certificates.

## Run the experiments

```bash
# Main experiments, figures, and Monte Carlo verification (200,000 runs/case)
python covsteer.py --saved-routes

# Faster check with fewer simulation samples
python covsteer.py --saved-routes --samples 10000

# Recompute mixed-integer route assignments, with licensed MOSEK
python covsteer.py

# Recompute the full upper-passage width sweep, with licensed MOSEK
python covsteer.py --sweep

# Regenerate the report's two-panel sweep plot without MOSEK
python -m scripts.sweep_figure
python -m scripts.sweep_figure --output results/sweep_report.pdf

# Optional demonstrations
python covsteer_demo_simple.py
python covsteer_demo.py
```

To make figures on a headless machine, use a Matplotlib backend such as `MPLBACKEND=Agg`; the main pipeline is interactive and opens figure windows.

### How the optimizer works

For any fixed region schedule, the remaining optimization in the feedforward controls (V) and gains (K) is convex. The terminal covariance condition is a spectral-norm (semidefinite-representable) constraint, which cannot be passed directly to the mixed-integer SOCP solver. The implementation:

1. Replaces the spectral-norm condition with finitely many directional cone constraints to obtain a mixed-integer **relaxation** and its lower bound.
2. Fixes the route selected by MOSEK, then solves the **exact continuous** spectral-norm problem with Clarabel to obtain a feasible upper bound.
3. Adds additional directions when necessary and checks the relative gap, using a tolerance of `1e-4` and up to 20 iterations.

A near-global solution claim requires valid solver bounds and a sufficiently small reported gap; a Clarabel solve of a saved route alone does not prove global optimality.

### Details needed to interpret the width sweep

The lower route excludes `R3` and is optimized once; each upper-route experiment excludes `R2`. The saved field `pairs_in_slit` counts **transitions assigned to region R3**, not the exact continuous time physically spent inside the opening. The plotted `peak_vx` is the maximum horizontal velocity of the **planned mean** trajectory. The report plot uses `J_cov` as the feedback component $J_{\mathrm{fb}}$. Fresh sweeps now save both metrics so the same plot can be reproduced.

### Numerical assumptions and limitations

- State: $[p_x,p_y,v_x,v_y]^\top$; control: $[a_x,a_y]^\top$; time step 0.2 s and horizon 20.
- Initial distribution: $\mu_0=(-10,0.1,0,0)^\top$, $\Sigma_0=\mathrm{diag}(0.05,0.05,0.001,0.001)$.
- Terminal mean: $\mu_N=0$; terminal covariance **upper bound**: $\Sigma_N=\mathrm{diag}(0.01,0.01,0.001,0.001)$.
- Facewise chance allowance: $\epsilon=10^{-3}$; reconstructed obstacle/region geometry; mean-only baseline omits the terminal covariance constraint.
- Our cost weights: $Q_k=0$, $R_k=I_2$. The reference paper uses different, separate mean and covariance weights; absolute numerical objectives cannot be compared directly.
- Obstacles are checked at discrete planning states. Extra interpolated points in validation improve detection, but are not a continuous-time stochastic safety certificate.

## Citation

K. Okamoto and P. Tsiotras, “Optimal Stochastic Vehicle Path Planning Using Covariance Steering,” *IEEE Robotics and Automation Letters*, vol. 4, no. 3, pp. 2276–2281, 2019. DOI: [10.1109/LRA.2019.2901546](https://doi.org/10.1109/LRA.2019.2901546).
