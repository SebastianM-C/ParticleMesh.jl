# WP-124: the Palaiseau hydrogen experiment in 3D, against the paper's simulation and its measurements

**Summary.**
- The case follows the hydrogen experiment of Monzac et al. (arXiv:2406.17426; 2.7 mJ, 4 fs), with the laser and the gas read from the paper's FBPIC simulation, which gave 10 pC with a peak at 8 MeV. In vacuum our pulse is within 3.4 % of the paper's a₀ from z = −80 to 120 µm.
- Neither the paper's beam nor its curve of a₀ along the gas is reproduced at the density it states: the pulse focuses near z = 0 and not at 39 µm. FBPIC, the paper's code, does the same, also from the paper's starting point with its whole gas profile, grid and particle number (`paper`: focus at 11 µm, 44 pC, no peak at 8 MeV). So neither our solver nor our shortened set-up is the cause.
- If the paper's a₀ is openPMD-viewer's (an assumption), a lower density brings the curve closer: ParticleMesh has a mean distance of 0.04 to 0.06 from it at 0.44 to 0.53 of the stated density, and FBPIC 0.06 to 0.08 at half, where its pulse peaks 5 to 17 µm early. The vacuum curve's distance is 0.21.
- No density gives both the curve and the beam. At half density the runs have at most 1.7 pC, not 10, and FBPIC with the paper's set-up has none. The density alone does not explain the difference, and its cause is not found.
- The measured beams are not reproduced either. For 0.97 pC with a peak at 4.7 MeV our runs have no electron above 1.5 MeV; for 0.34 pC at 2.7 MeV they give 3.2 pC at 4.6 MeV, and none with the a₀ of 0.92 of the text's intensity; for 2 pC at 7 MeV they give 17 pC at 1.6 MeV, and 4.5 pC at 3.6 MeV with 0.92.
- Near the threshold of injection the charge is not converged: at half density 1.34 pC at λ₀/16 and 0.78 pC at λ₀/32, from 176 and 207 macro-electrons.

| | |
|---|---|
| Work package | WP-124 (`trace/wp/WP-124-measured-gas-profile.md`); goals A0, A2, A3, A8 |
| Code | `scripts/palaiseau/palaiseau.jl` at the commit in each run's `manifest.toml` (`a960580a`, `33e78899`, `11b63e93`, all `dirty = false`); `scripts/palaiseau/fbpic_check.py` at the commits in the `manifest.toml` of `wp124-palaiseau-fbpic/` and `wp124-palaiseau-fbpic-paper/` |
| Runs | branch `runs/wp124-palaiseau`: `wp124-palaiseau-3d` (15 runs) and `wp124-palaiseau-fbpic` (8 runs); branch `runs/wp124-palaiseau-paper`: `wp124-palaiseau-fbpic-paper` (`paper` and `paper-g050`); named as in the table |
| Input hashes | SHA-256 of `lib/Wakefields/cases/palaiseau-3d.toml` `026947a0…`, of `lib/Wakefields/data/palaiseau_a0.toml` `c5f3a96e…` and of `palaiseau_gas.toml` `bdb2c29e…`; the outputs' are in the three `published.toml` |
| Environment | ParticleMesh: Julia 1.13.5, one rented NVIDIA RTX PRO 6000 Blackwell Server Edition, Float32, M4, no compensated gather, one electron per cell unless said. FBPIC 0.27.1: one rented NVIDIA A100-SXM4-80GB, packages in the `packages.txt` beside its manifests |
| Figure | `wp-124-palaiseau/palaiseau-3d.png` with its JSON sidecar |
| Status | measured, one run per row |
| Review | numerics-reviewer, claude-opus-5-6, 2026-12-25; findings and answers in `wp-124-palaiseau/review.md`; it did not see `paper` and `paper-g050`, which followed from it |

## Results

![The pulse's a₀ along the gas, its spectrum at z = 75 µm, and the charge against the density](wp-124-palaiseau/palaiseau-3d.png)

| run | code | plateau, 10²⁰ cm⁻³ | a₀ | gas at the start | λ₀/Δx | largest field at ω₀, at z (µm) | largest a₀, at z (µm) | mean distance from the paper's a₀ | frequency at z = 75 µm, ω₀ | charge, pC | mean, MeV | peak, MeV | highest, MeV |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ion | FBPIC | 1.5 | 1.03 | neutral | 32 | 2.11, 11.0 |  |  |  | 63.11 | 2.7 | 1.6 | 16.0 |
| ion-g100 | FBPIC | 1.5 | 1.03 | neutral | 32 | 2.2, 11.0 | 5.88, 11.0 | 0.582 | 0.91 | 66.85 | 2.8 | 1.6 | 15.7 |
| paper | FBPIC | 1.5 | 1.03 | neutral | 39 | 1.86, 11.0 | 4.46, 11.0 | 0.539 | 0.92 | 43.68 | 2.9 | 1.6 | 13.3 |
| pre | FBPIC | 1.5 | 1.03 | ionized | 32 | 1.78, 0.0 |  |  |  | 49.26 | 3.0 | 1.6 | 13.5 |
| fbpic | ParticleMesh | 1.5 | 1.03 | ionized | 16 | 1.82, 4.0 |  |  |  | 26.15 | 3.0 | 1.6 | 11.8 |
| fbpic-fine | ParticleMesh | 1.5 | 1.03 | ionized | 32 | 1.94, 2.0 |  |  |  | 33.14 | 3.2 | 1.6 | 11.7 |
| fbpic-ppc4 | ParticleMesh | 1.5 | 1.03 | ionized | 16 | 1.79, 0.0 |  |  |  | 35.06 | 2.8 | 1.6 | 11.6 |
| fbpic-trans | ParticleMesh | 1.5 | 1.03 | ionized | 16 | 2.36, 14.0 |  |  |  | 20.31 | 2.8 | 1.6 | 13.7 |
| yee | ParticleMesh, Yee | 1.5 | 1.03 | ionized | 16 | 1.77, -1.0 |  |  |  | 16.89 | 2.8 | 1.6 | 9.2 |
| a0.92 | ParticleMesh | 1.15 | 0.92 | ionized | 16 | 1.62, 19.0 |  |  |  | 4.5 | 4.4 | 3.6 | 8.2 |
| measured | ParticleMesh | 1.15 | 1.03 | ionized | 16 | 1.69, 11.0 |  |  |  | 17.03 | 3.9 | 1.6 | 12.7 |
| ion-g070 | FBPIC | 1.05 | 1.03 | neutral | 32 | 1.49, 9.0 | 2.88, 32.0 | 0.285 | 0.41 | 30.71 | 3.8 | 1.6 | 13.7 |
| ion-g060 | FBPIC | 0.9 | 1.03 | neutral | 32 | 1.37, 14.0 | 2.21, 27.0 | 0.184 | 0.76 | 8.18 | 4.0 | 3.6 | 8.1 |
| gas0.533 | ParticleMesh | 0.8 | 1.03 | ionized | 16 | 1.36, 24.0 | 1.85, 35.0 | 0.05 | 0.62 | 3.19 | 5.0 | 4.6 | 7.9 |
| gas0.533-a0.92 | ParticleMesh | 0.8 | 0.92 | ionized | 16 | 1.15, 35.0 | 1.44, 32.0 | 0.137 | 0.72 | 0.0 |  |  |  |
| half | FBPIC | 0.75 | 1.03 | ionized | 32 | 1.24, 22.0 |  |  |  | 1.61 | 5.4 | 5.6 | 5.9 |
| ion-g050 | FBPIC | 0.75 | 1.03 | neutral | 32 | 1.24, 19.0 | 1.74, 22.0 | 0.075 | 0.64 | 0.58 | 5.1 | 5.1 | 6.8 |
| paper-g050 | FBPIC | 0.75 | 1.03 | neutral | 39 | 1.14, 21.0 | 1.53, 23.0 | 0.08 | 0.7 | 0.0 |  |  |  |
| pre-g050 | FBPIC | 0.75 | 1.03 | ionized | 32 | 1.24, 22.0 | 1.7, 34.0 | 0.057 | 0.67 | 1.68 | 5.4 | 5.6 | 5.9 |
| gas0.5-a | ParticleMesh | 0.75 | 1.03 | ionized | 16 | 1.31, 28.0 | 1.76, 36.0 | 0.039 | 0.66 | 1.34 | 6.6 | 6.6 | 7.4 |
| gas0.5-fine | ParticleMesh | 0.75 | 1.03 | ionized | 32 | 1.29, 30.0 | 1.75, 34.0 | 0.042 | 0.66 | 0.78 | 6.9 | 7.1 | 7.5 |
| gas0.44 | ParticleMesh | 0.66 | 1.03 | ionized | 16 | 1.2, 29.0 | 1.57, 32.0 | 0.058 | 0.69 | 0.0 |  |  |  |
| gas0.44-a0.92 | ParticleMesh | 0.66 | 0.92 | ionized | 16 | 1.02, 32.0 | 1.28, 36.0 | 0.189 | 0.78 | 0.0 |  |  |  |

- The beam is that of the electrons above 1.5 MeV that move forward, at the end of the run (z = 157 to 165 µm). The paper counts from 100 keV, and 8 % of its simulated spectrum lies below 1.5 MeV. It does not say where it reads its charge, which falls along the gas: the largest value on the way is 1.4 to 2.6 times the one at the end at half density and up to 5.8 times at the higher ones. At half density it is at most 2.8 pC.
- "Largest field" is the laser's field component on the axis in units of a₀ at ω₀. "a₀" is openPMD-viewer's `get_a0`: the envelope's peak over the pulse's own main frequency, which grows as the pulse shifts to the red. The paper writes a₀ = eE/mₑcω without saying which ω. With the field at ω₀ no run with a₀ = 1.03 comes near the paper's curve: the mean distances are 0.23 or more, against 0.21 for the vacuum curve.
- The runs without the a₀ columns were made before the scripts recorded them. At the stated density that is every ParticleMesh run, so there the comparison with the paper rests on the field.
- `fbpic-fine` has λ₀/32, `fbpic-ppc4` four electrons per cell, `fbpic-trans` λ₀/16 across, `yee` the Yee solver with the compensated gather. They focus between z = −1 and 14 µm and give 17 to 35 pC.
- `paper` and `paper-g050` have what the paper states: neutral hydrogen, the laser from z = −180 µm, the whole curve of the gas, Δz = 20.6 nm and Δr twice that, and 32 particles per cell. Assumed are a pulse without chirp, the carrier phase, the split of the 32 as 2 × 2 × 8, a window of 25.6 µm and a box of 40 µm radius with gas out to 20 µm. What each result would mean was written before the runs (`wp124-palaiseau-fbpic-paper/expectations.md`). By that text the start, the thin gas, the grid and the box are ruled out, and half density misses both the curve (its peak is 16 µm early) and the beam. Within 100 mrad and above 0.1 MeV, the paper's screen, `paper` has 24 pC at the end and `paper-g050` none.
- At half density `paper-g050` has no electron above 1.5 MeV where `ion-g050` has 0.6 pC and `pre-g050` 1.7: half density is at the threshold of injection.
- `gas0.5`, not in the table, repeats `gas0.5-a` with the same field and charge in every digit. FBPIC's two pairs of equal settings differ in charge by 6 % (`ion`, `ion-g100`) and 4 % (`half`, `pre-g050`).
- In the paper's Figure 6(c) the pulse's spectrum at z = 75 µm is saturated on the axis from 0.53 to 0.80 ω₀ and from 0.92 to 1.00 ω₀. The main frequency of every run up to 0.9·10²⁰ cm⁻³ lies in the first patch, and that of FBPIC at the stated density at the lower end of the second. Both FBPIC spectra have two lobes: at half density the larger is in the first patch, at the stated density in the second. A saturated image does not show which of the paper's two is larger, so it does not decide between them.
- The measured beams are those of the paper's Figures 5(a), 5(b) and 3. a₀ = 0.92 is the text's vacuum intensity of 1.8·10¹⁸ W/cm²; 1.03 is the vacuum curve of its simulation.

## Not shown

- What separates the paper's simulation from ours. The vacuum curve fixes the focus, the waist and a₀. The pulse's duration, chirp and carrier phase were not varied, and its energy is 2.5 mJ against 2.7. The paper does not give its chirp and phase, so its input file would be the way to settle this.
- Why a lower density would have been used, if it was. The paper gives a plateau of 1.5·10²⁰ and a peak of 2·10²⁰ cm⁻³ after ionization. In its Figure 6(d) helium and nitrogen rise together with hydrogen up to z ≈ 0, so the cause would act on all three gases.
- A converged charge near the threshold, the carrier phase's effect, and the experiment's own tuning: for each density the authors moved the jet against the focus and tuned the chirp, and the gas profile is that of a similar jet.

## Where the data is

`scripts/rundata/run-data.sh fetch reports/wp-124-palaiseau/wp124-palaiseau-3d/published.toml` (and the same for `-fbpic` and `-fbpic-paper`) puts the runs into `scripts/runs/`. `julia +1.13 --project=scripts scripts/palaiseau/palaiseau.jl table <run dir>...` prints the table and `compare reports/wp-124-palaiseau <run dir>...` draws the figure.
