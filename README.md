# Hydrogen flow through a packed bed of iron ore pellets

Hydrogen shaft furnaces reduce iron ore by blowing hot H2 through a bed of pellets. This project computes the gas flow
between the pellets on representative volumes of random beds, with a Navier-Stokes solver written for it, and asks how
uncertain the pressure drop is, given that no two beds are packed the same way. The gas also carries the water vapour
that the pellets release while they are reduced.

![Gas flowing through three beds](figures/flow.gif)

Hydrogen passing three of the 128 simulated beds at the same gas speed, from left to right; bright is fast. The pellets in
front are hidden to show the gas.

## Status

| Step | State |
| --- | --- |
| Gas properties, random packings with an exact porosity | done, tested |
| In-house Navier-Stokes solver, CPU and GPU | done, tested |
| Validation on five known flows | done, see below |
| Water vapour in the gas, coupled to the reduction of every pellet | done, tested; pellet constants not calibrated |
| Sample-size study on pellet beds | done, see below |
| Grid study on pellet beds | eight packings, 24 against 32 cells per diameter |
| Batch over packing, porosity, pellet size spread and gas speed | pressure drop done, see below; mass transfer needs larger boxes |
| Bayesian calibration of the two Ergun constants, test on packings left out of the fit | done, see below |
| Cross-check of one sphere and one bed in OpenFOAM | case files written, **not yet run** |

## Solver

`bedflow/navier_stokes.py` solves the incompressible Navier-Stokes equations on a staggered finite-volume grid.

- **Space:** second-order central convection and diffusion.
- **Pellets:** cut out of a regular grid, so there is no meshing step. The wall friction uses the exact distance from
  each velocity point to the pellet surface.
- **Time:** Adams-Bashforth convection, explicit diffusion, implicit wall friction. The steady state does not depend on
  the time step.
- **Pressure:** incremental projection with preconditioned conjugate gradients.
- **Speed:** the same solver runs on the CPU (Numba) or on an NVIDIA GPU (CuPy), and a test checks that both agree.

The packing fills a periodic cube: a piece from the middle of a large bed, with no inlet, outlet or side wall. A mean
pressure gradient drives the gas, and the gas speed is the result.

## Validation

![Validation](figures/validation.png)

| Case | Reference | Largest difference on the finest grid |
| --- | --- | --- |
| Channel flow, walls between the grid planes | exact solution | 0.07 %, second order |
| Decaying Taylor-Green vortex | exact solution | 0.01 %, second order |
| Lid-driven cavity, Re 100 and 1000 | Ghia et al. (1982) | 0.5 % and 0.3 % of the lid speed |
| Creeping flow through cubic sphere arrays, 3 to 38 % solid | Sangani & Acrivos (1982) | 0.7 % |
| One sphere in a stream, Re 10 to 100 | standard drag curve | 2.4 % (12 cells per diameter) |

- **Cavity at Re 100:** the solution converges at second order, but to values slightly off the 1982 table, so part of the
  0.5 % probably belongs to the table.
- **One sphere at Re 100:** the drag still falls with refinement, by 2.4 % from 8 to 16 cells per diameter.

Run it with `python scripts/validate.py --gpu`, then `python scripts/plot_validation.py`.

## What the flow looks like

![Flow](figures/flow.png)

One bed of equal pellets at a porosity of 0.42 and a Reynolds number of 19, with 32 cells per diameter. Half of the gas
passes through about a fifth of the gas space. Made with `python scripts/plot_flow.py --gpu`.

## How large must the sample be

![Sample size](figures/sample_size.png)

60 random packings of equal pellets at a porosity of 0.42, each solved at a Reynolds number near 2 and near 40 with 24 cells
per diameter. The two runs give the two Ergun constants of that packing.

- **From 4 diameters per side on** (71 pellets) the averages agree within their scatter: A about 170, B about 1.6. Ergun gives
  150 and 1.75.
- **A box of 2 diameters is misleading.** Its nine pellets settle into the same regular pattern every time, so the results
  hardly scatter, but B comes out 25 % too low.
- **The scatter belongs to the box, not to a real bed.** It falls as the box grows, and a real bed holds far more pellets.
- Only 4 to 10 packings were solved for the larger boxes, so their standard deviations are rough. With 24 cells per
  diameter the slow-flow friction is about 2 to 3 % too low. The mass transfer in the 5 and 6 diameter boxes used one copy of
  the bed along the flow; in another bed that read about 5 % high.

Made with `python scripts/sample_size.py --gpu` (30 min) and `python scripts/plot_sample_size.py`.

## Porosity, pellet size spread and gas speed

![Batch](figures/batch.png)

128 random beds in boxes of 4 diameters, porosity 0.40 to 0.50, size spread 0 to 20 %, each at four Reynolds numbers from 2 to
about 60. Solved on four RTX 6000 GPUs, 5.3 GPU hours in total.

- **Pressure drop follows the Ergun form.** A is 171 ± 10 and B is 1.59 ± 0.11 (mean and standard deviation over the beds).
  Against Ergun's 150 and 1.75 the simulated pressure drop is 14 % higher in slow gas and 1 % higher near Re 60.
- **Porosity matters most:** from 0.50 to 0.40 the pressure drop at Re 30 rises by a factor of about 2.6. The size spread has no
  visible effect once the Sauter diameter is used.
- **Equal porosity is not equal pressure drop:** single beds scatter by about 6 %. This is the scatter of a 4 diameter box.
- **Grid:** 32 instead of 24 cells per diameter changes the friction by less than 1 % and the Sherwood number by -1 to -5 %.
- **Mass transfer is not settled.** Where a gap runs straight through the box, the periodic copies make it an endless
  channel, and the Sherwood number drops to half or less in the worst beds. A real bed has no such channel, so larger boxes
  are needed before this number can be used.
- Two of the 512 runs on the normal grid, both near Re 70, did not become steady.
- A few packings depend on rounding, so the same seed can give a slightly different bed on another computer.

Made with `python scripts/batch.py --gpu` and `python scripts/plot_batch.py`.

## The flow in three of these beds

![Flow in three beds](figures/batch_flow.png)

A dense bed, an open bed, and the bed with the widest straight gap, all at a Reynolds number near 30. The dense bed needs 2.4
times the pressure drop of the open one. In the third bed the gas takes the shortcut. Made with
`python scripts/plot_batch_flow.py --gpu`.

## Bayesian calibration of the Ergun constants

![Bayesian calibration](figures/bayes.png)

`scripts/bayes_ergun.py` fits a hierarchical model: every random bed has its own A and B, drawn from a common population.
The four gas speeds of one bed share one packing, so they are not treated as independent data. The prior is centred on Ergun's
values and wide (150 ± 50 and 1.75 ± 0.5). Sampled with a Metropolis algorithm written for it, four chains, R-hat below 1.01.

| | Ergun (1952) | average bed, 95 % range | scatter between beds |
| --- | --- | --- | --- |
| A | 150 | 168.6 to 172.4 | ± 9.5 |
| B | 1.75 | 1.58 to 1.62 | ± 0.10 |

- **Test:** 32 beds were left out of the fit. 87 % of their points fall inside the 95 % range. With every bed left out once, it
  is 93 %, so the ranges are slightly too narrow. The typical error for a new bed is 6 %, against 10 % with Ergun's constants.
- **Example:** 12 mm pellets, porosity 0.42, H2 at 900 °C and 1 bar, 1.5 m/s. The average bed needs 222 to 227 Pa/m, one bed of
  4 diameters 200 to 249 Pa/m, Ergun gives 208 Pa/m.
- **The ranges cover the random packing only.** They do not include the grid error (A about 2 to 3 % too low), and no measured
  pressure drop was used.

## Speed on the GPU

| Grid | CPU, 24 cores, up to 16 threads | GPU, RTX 5070 Ti Laptop | Speed-up |
| --- | --- | --- | --- |
| 48³ | 3.0 ms per step | 4.0 ms | 0.7 |
| 96³ | 31 ms | 12 ms | 2.6 |
| 160³ | 363 ms | 84 ms | 4.3 |

Both versions are parallel and use double precision. Almost 90 % of a GPU step on the large grid is the pressure solve.
Measured with `python scripts/benchmark_gpu.py`.

## Water vapour and reduction

![Reduction](figures/reduction.png)

Every pellet releases H2O as it is reduced, the gas carries it on, and the pellets downstream get wetter gas and react
more slowly. Once the gas holds about 38 % H2O (1173 K) it cannot reduce FeO any more.

- **Gas:** `bedflow/transport.py` solves convection and diffusion of H2O on the computed flow. The mass transfer between
  gas and pellet is a result, not an input.
- **Pellet:** `bedflow/pellet.py` is a shrinking-core model, an oxide core under a porous iron layer.
- **Example:** 1.5 m/s of H2 at 1173 K and 1 bar, a bed six pellets long. A single pellet in dry H2 is 95 % reduced after
  10 min, the bed after 15 min.

| Check | Result |
| --- | --- |
| Oxygen removed from the pellets against H2O leaving with the gas | 0.05 % |
| Mass transfer to one sphere, Re 20, 8 to 16 cells per diameter | 1.1 to 1.5 % below Clift, Grace & Weber |
| Same at Re 100, 8, 12 and 16 cells per diameter | 9.5, 5.7 and 2.9 % above, still falling with refinement |
| Mass transfer in one bed, Re 8 and 26, 32 cells per diameter | Sh 7.4 and 11.7, between Wakao & Kagei (6.0, 10.0) and Gnielinski (9.4, 14.0) |

Limits of this part:

- **Pellet constants are plausible, not measured.** The rate constant and the diffusion in the iron layer were chosen by
  hand to follow one published curve, and one curve cannot separate the two. Times in minutes are illustrative.
- **Constant gas properties.** The flow is the one of pure H2. Wet gas is several times denser, so the flow is only right
  while the gas is fairly dry.
- **Grid:** at Re 26 the bed value still falls by 4 to 5 % from 24 to 32 cells per diameter, and a few cells next to pellets
  show slightly negative H2O (-0.03 of the range), which shrinks with refinement.
- One overall reaction, constant temperature, no swelling or cracking.

Made with `python scripts/plot_reduction.py --gpu`.

## Why this scale

The pellets are about 12 mm across. At 1173 K and 1 bar the mean free path of H2 is about 0.6 µm, so the Knudsen
number is 5e-5 and the gas is a continuum. The particle Reynolds number is about 11 per m/s of gas speed at 1 bar and
about 68 per m/s at 6 bar, so no turbulence model is used. Near a Reynolds number of 100 the flow takes long to settle,
so every run checks whether it became steady.

## Simplifications

Smooth spheres, constant temperature, gaps of at least 1 % of the diameter instead of contacts, and no
gravity in the packing.

## Use

Python 3.10 or later. The GPU is optional and needs CuPy.

```bash
pip install -r requirements.txt
python -m unittest discover -s tests
python scripts/plot_packing.py
python scripts/validate.py --gpu
python scripts/make_case.py bed cases/bed_s1 --porosity 0.42 --seed 1 --re 50     # OpenFOAM case
```

`--gpu` can be left out everywhere; the runs then take longer. The numbers behind the figures are in `results/`, so
`plot_validation.py`, `plot_sample_size.py`, `plot_batch.py` and `bayes_ergun.py` need no new simulation. The flow fields are too
large to keep here and are solved again by the scripts that draw them.

| Folder | Content |
| --- | --- |
| `bedflow/` | packing, gas properties, flow solver with its CPU and GPU loops, water vapour, pellets |
| `scripts/` | validation, studies, Bayesian fit, figures |
| `tests/` | unit tests |
| `results/` | numbers of all runs |
| `figures/` | figures of this page |

## References

- Ergun (1952): pressure drop of packed beds
- Ghia, Ghia & Shin (1982), J. Comput. Phys. 48, 387-411: lid-driven cavity
- Sangani & Acrivos (1982), Int. J. Multiphase Flow 8, 343-360: drag of sphere arrays, recovered from Table 1 of
  Bogner, Mohanty & Rüde, arXiv:1401.2025
- Clift, Grace & Weber (1978), Bubbles, Drops, and Particles: standard drag curve, and mass transfer to a sphere as
  quoted by Nugraha, Andersson & Andersson (2022), Chem. Eng. Sci. 249, 117292
- Wakao & Kagei (1982) and Gnielinski: packed-bed transfer, as given in the documentation of the Python package `ht`
- Ali et al. (2022), steel research int., doi 10.1002/srin.202200043: activation energy, equilibrium and measured curves
