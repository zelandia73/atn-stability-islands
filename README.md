# Stability islands in a spatial food web

Small simulation study of how nutrient enrichment and landscape connectivity shape the long-term states
("stability islands") of a meta-food-web, using an allometric trophic network (ATN) model after
Ryser et al. (2021), *Nature Communications* 12:4716.

## Model
- 10 plants and 30 animals; body masses drawn log-uniformly (plants 10^0–10^3, animals 10^2–10^6 mg).
- Who eats whom: Ricker-shaped kernel around a predator:prey mass ratio of 100.
- Allometric attack, handling, metabolism and assimilation; one nutrient with turnover 0.25 and supply S.
- 5 habitat patches on a random geometric graph; animals and plants disperse when their net growth falls below
  their metabolic demand, with loss rising linearly with distance up to a body-mass-dependent maximum.
- Integrated 30,000 h (one step = one hour) with LSODA; extinction threshold 1e-20.

Values the paper's text does not state are marked `my pick` in `src/atn_model.py`
(attack-rate mass exponents, kernel width, Hill exponent, dispersal split rule, plant growth rate).

## What was run
| factor | levels |
|---|---|
| nutrient supply S | 0.16, 1 |
| food web | 2 random webs (seeds 1, 2) |
| landscape | sparse (patches in a 1 x 1 square), dense (0.4 x 0.4) |
| random starts | 4 per setting |

32 runs in total. Higher supplies (S = 6.3, 25, 100) were planned but not run: oscillating runs took several
minutes each and were stopped for time.

## Results so far
![Figure 1](figures/fig1_atn_islands.png)

- Within a setting, the 4 starts nearly always end with the same set of species: 7 of 8 settings give one
  species set; in the eighth (web 2, sparse, S = 0.16) one start keeps one animal fewer.
- Connectivity changes which species persist. In web 1 the dense landscape keeps fewer animals
  (4 vs 10 at S = 0.16; 9 vs 13 at S = 1); in web 2 the dense landscape keeps as many or more (7 vs 6–7; 10 vs 8).
- Raising S from 0.16 to 1 raised the number of persisting animals in all four web x landscape settings,
  and made web 2's steady states oscillate.
- In web 1's sparse landscape at S = 0.16, patches oscillate in anti-phase (mean correlation about -0.5).

Per-run table: `results/atn_islands.csv`.

## Two-patch food chain: when does dispersal synchronise patches?

`two_patch_sync/` holds a smaller, analytically tractable companion model: a three-level Hastings–Powell
food chain (plant, consumer, predator) in each of two patches, with consumers and predators dispersing at
rate D and plants not dispersing. `b1` sets the saturation of plant consumption (higher = more enriched,
chaotic dynamics).

![Synchrony threshold](two_patch_sync/fig_sync_threshold.png)

- **Derivation.** For the difference δ between patches, linearising about the synchronous state gives
  δ' = [J(s(t)) − 2D·Γ] δ, with Γ = diag(0, 1, 1) because plants do not disperse. Synchrony is locally stable
  when the transverse Lyapunov exponent λ⊥(D) of this equation is negative. At D = 0, λ⊥ equals the largest
  Lyapunov exponent of one patch, which serves as a check.
- **Threshold.** In the chaotic regime (b1 = 2.8–5.0), λ⊥ turns negative at D ≈ 0.004–0.005
  (`lyapunov_perp.csv`). At low enrichment (b1 ≤ 2.2) the single patch is periodic and λ⊥ < 0 for any D ≥ 0.
- **Simulation check.** From 6 random starts per D, the patches are in sync 100 % of the time from D = 0.004
  at b1 = 3.0, and from D = 0.001 at b1 = 2.2. Below the threshold at b1 = 3.0 they are in sync only part of the
  time and keep slipping in and out of it (`time_in_sync.csv`).

Reproduce (about 5 minutes): `python two_patch_sync/sync_threshold.py two_patch_sync`
(add `--plot-only` to redraw the figure from the CSVs).

## Reproduce
```bash
pip install -r requirements.txt
python scripts/run_sweep.py   # writes data/runs/*.npz (skips runs already present)
python scripts/analyze.py     # writes results/atn_islands.csv and figures/fig1_atn_islands.png
```

## Limitations
- 5 patches instead of 50; 30,000 h instead of 100,000 h; two nutrient levels only.
- No transition experiments yet (raising/lowering S, removing a top predator, isolating a patch).
- Island labels use simple thresholds (persistence 1e-6; oscillation CV > 0.01; synchrony by mean correlation).

## Reference
Ryser R, Hirt MR, Häussler J, Gravel D, Brose U (2021) Landscape heterogeneity buffers biodiversity of simulated
meta-food-webs under global change through rescue and drainage effects. *Nat Commun* 12:4716.
https://doi.org/10.1038/s41467-021-24877-0
