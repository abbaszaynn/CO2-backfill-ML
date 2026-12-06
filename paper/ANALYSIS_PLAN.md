# Analysis plan: measured data of Hussain et al. (2025)

Written on 6 December 2026, after digitising the published data (`paper/digitize_jcp2025.py`) and before fitting
any model to them. Changes made after seeing results are listed at the end, with the reason for each.

## Situation

No specimen-level data exist beyond what Hussain et al. (2025, J. Clean. Prod. 518, 145950) published (confirmed by
Z. Hussain, December 2026). The paper therefore reanalyses those published measurements. No new specimens, sealed
controls, depth-resolved TGA or prospective batch can be reported; these become recommendations.

## Data

* **UCS**: 30 specimens, c/t 1:8, 800 rpm, 1 L/min, 28 days, 10 injection times x 3 replicates (Fig. 10).
  The top panel of Fig. 10 repeats the 0-min specimens at 20 min. The 20-min specimens are taken from the B-0/B-20
  panel, whose mean (1.32 MPa) matches the text. Sensitivity: top-panel values, and 20 min excluded.
* **Initial setting time**: one value per injection time, with three control replicates (text and Fig. 7).
* **Mini-slump**: one value per time, with three control replicates (Fig. 7 labels). Not used as a constraint:
  the slump window quoted in the source (152-254 mm slump, 68-113 mm mini-slump) is inconsistent with the
  measured mini-slump of 220-335 mm.
* **Carbonation depth**: mean +/- SD at 0, 0.5, 1, 2, 10, 15 and 20 min (text).
* **TGA**: TG curves at 0, 5 and 10 min (Fig. 9a); reported uptake 4.2, 5.8 and 6.5 wt% (Fig. 9b).

## Primary response and models

UCS against injection time (one input). Models: linear; quadratic, cubic and Gaussian-peak curve fits
(least squares); random forest, XGBoost, SVR and MLP (tuned by an inner leave-one-time-out loop over small grids);
GP (Matern 5/2, constant mean); GP with a quadratic trend (universal kriging). GP bounds fixed before fitting:
noise variance >= 0.5 x pooled replicate variance; length-scale floor chosen in the inner loop from {1, 2, 3, 5} min
by inner-fold log predictive density.

## Validation

* Leave-one-time-out (LOTO): all replicates of one time held out together. Metrics on specimens: R2, RMSE, MAE,
  Willmott IA; for models with intervals, 95% coverage (PICP), mean width and interval score (alpha = 0.05).
  Reference: the pure-error RMSE of the replicates (the best any model can do).
* Specimen-level random 5-fold split, repeated 10 times, reported only to show leakage between replicates.
* Peak hold-out: hide 10 min; hide 8 and 10 min; hide 10 and 15 min. Record the located optimum.

## Optimum and decision

* t* from each model: quadratic vertex, cubic and Gaussian-peak maximum (bootstrap over replicates, 2,000 draws);
  GP posterior draws (4,000) on 0-20 min at 0.05 min. Report the median and 95% interval, and the probability
  that each tested time is the best.
* Decisions use the GP variant with the lower LOTO interval score.
* Feasible window: P(UCS >= UCS_req) >= 0.95 and P(initial setting >= 120 min) >= 0.95 (the 2-h delivery
  requirement stated by the source), over UCS_req from 1.0 to 2.6 MPa, since no mine-specific value is available.

## Carbon accounting

CO2 delivered (1.80 g/L x Q x t); maximum uptake for one, three and six cylinders at 100% capture; reported
uptake against these limits; CaCO3 decomposition step (550-750 degC) read from the TG curves, net of B-0;
capture efficiency; Ca-based Steinour bound from the oxide analysis (Fig. 1).

## Next experiments

Expected width of the 95% interval of t* after adding a triplicate at each candidate time (pre-posterior
simulation with the final GP, hyperparameters fixed); greedy batch of three.

## GP against the quadratic

The GP is judged better only if it (1) locates t* better in the peak hold-out tests, or (2) gives LOTO
coverage closer to 0.95 with a lower interval score. The paper reports the outcome either way.

## Changes after seeing results

Recorded 6 December 2026, after the first complete run. No change to the data, models, bounds, validation scheme or
decision rules. The GP used for decisions follows the pre-set rule (lower LOTO interval score): GP with quadratic trend.
Only the following were changed, none of which alters a result:
- Software fixes: the MLP in the random-split demonstration was built with a positional argument that scikit-learn
  rejects; one spreadsheet sheet name contained a character Excel forbids.
- The LOTO results are cached, keyed to the data, so later stages can be rerun without repeating LOTO.
- Presentation: the feasible-window table lists each separate segment of feasible injection times instead of a single
  from-to range, which hid a gap between about 9.3 and 13.7 min.
