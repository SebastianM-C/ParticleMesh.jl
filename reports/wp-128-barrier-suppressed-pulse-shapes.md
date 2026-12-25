# WP-128: the best 3D pulse shape under the barrier-suppressed ionization rate

**Summary.**
- The best shape does not move. With the focus up to 110, searches under ADK's rate and under Tong and Lin's barrier-suppressed one end at nearly the same focus, z12, GDD and TOD, for J (the trapped energy) and for S = √Q·E/ΔE (WP-118's beam metric).
- Using ADK's best shape under Tong and Lin's rate costs 0.2 % of J inside WP-087's bounds, and less than 0.1 % in each of the other three searches (means over four carrier phases). At λ₀/24 along x it costs 0.3 % or less.
- At a fixed shape the new rate raises J by 7 % and S by 3 % at J's optima, and J by 10 % and S by 5 % at S's. The dopant's counted charge rises by the same 7 and 10 %, and the mean energy hardly changes.
- The charge behind the first bucket, which neither J nor S counts, comes from the plasma and does not depend on the rate: 0.7 to 0.9 pC at J's optima, and none at S's on this grid. On a finer one S's optima have it too: 0.2 pC in the mean at λ₀/24 along x, and 0.5 to 1.7 pC in WP-118's review.
- J's duals match central differences under the new rate about as well as under ADK's. S's duals do not match S's own slopes under the new rate, in the whole box or in half of it, so S's optima here rest on values.

| | |
|---|---|
| Work package | WP-128 (`trace/wp/WP-128-barrier-suppressed-pulse-shapes.md`); goals A0, A3, A7 |
| Commit | `5865b665`, `dirty = false` |
| Runs | `wp128-barrier-suppressed` on `runs/wp128-barrier-suppressed-rtxpro6000`: the manifests in `manifests/`, the searches' paths in `search-*.json`, the check of the half box in `mirrorcheck2.json`. The driver is `logs/wp128-gpu.sh` of the run data. It was extended twice between calls, and every call continued the records of the one before |
| Input hashes | none: the inputs are fixed by the commit; every output's SHA-256 is in `published.toml` |
| Environment | Julia 1.13.5; one rented NVIDIA RTX PRO 6000 Blackwell Server Edition, AMD EPYC 9555 host; KernelAbstractions CUDA, Reference mode, Float32, λ₀/16 unless stated, compensated gather, 128 cells across, `wait=36 tail=1e-3 length_wavelengths=18` (J's optimizations by gradients use the case's own window) |
| Rates | ADK with FBPIC's conventions, and Tong and Lin's with the conventions its parameters were fitted with (`case_levels`, WP-101) |
| Status | measured, one run per point; not independently reviewed |

## Results

`J` is the best of three starts of L-BFGS-B with duals inside WP-087's bounds (GDD ±12, TOD ±30). The others are searches by values alone, at focus 110 and carrier phase 0: `S` inside WP-118's bounds, `Swide` with z12 down to −0.2, and `Jwide` with the GDD up to 30 and the TOD from −90 to 60. `_adk` and `_tl` name the rate a shape was optimized under, and the column `rate` the one it was scored under. The values are means over the carrier phases 0, π/4, π/2 and 3π/4 with the range, printed by `scripts/optim/pulse3d_scores.jl`. The searches by values and this table ran in half the box (`mirror=1`):

| shape | box (cells) | focus, z12, GDD, TOD, rms of the other modes | rate | J | S | S, dopant only | counted charge (pC) | S's E (mₑc²) | charge above u_x = 5 behind the first bucket (pC) | of it the plasma's (pC) |
|---|---|---|---|---|---|---|---|---|---|---|
| reference | 128 | 80.0, 0.0, 0.0, 0.0, 0.0 | ADK | 0.0136 (0.00965–0.0175) | 0.0646 (0.051–0.0758) | 0.0646 (0.051–0.0758) | 0.00141 (0.000993–0.00182) | 5.45 (5.17–5.77) | 0.0 (0.0–0.0) | 0.0 (0.0–0.0) |
| reference | 128 | 80.0, 0.0, 0.0, 0.0, 0.0 | Tong–Lin | 0.0156 (0.0114–0.0198) | 0.0692 (0.0553–0.0806) | 0.0692 (0.0553–0.0806) | 0.00162 (0.00117–0.00206) | 5.46 (5.18–5.78) | 0.0 (0.0–0.0) | 0.0 (0.0–0.0) |
| J_adk | 128 | 110.0, -0.0697, 5.25, 30.0, 0.0 | ADK | 0.598 (0.575–0.62) | 0.314 (0.305–0.318) | 0.314 (0.305–0.318) | 0.0328 (0.0317–0.0339) | 11.0 (10.8–11.3) | 0.942 (0.301–1.39) | 0.942 (0.301–1.39) |
| J_adk | 128 | 110.0, -0.0697, 5.25, 30.0, 0.0 | Tong–Lin | 0.639 (0.617–0.661) | 0.324 (0.316–0.328) | 0.324 (0.316–0.328) | 0.0352 (0.0341–0.0362) | 11.0 (10.8–11.2) | 0.942 (0.301–1.39) | 0.942 (0.301–1.39) |
| J_tl | 128 | 110.0, -0.0722, 5.37, 30.0, 0.0 | ADK | 0.598 (0.577–0.62) | 0.315 (0.306–0.319) | 0.315 (0.306–0.319) | 0.0327 (0.0316–0.0338) | 11.1 (10.9–11.4) | 0.942 (0.362–1.39) | 0.942 (0.362–1.39) |
| J_tl | 128 | 110.0, -0.0722, 5.37, 30.0, 0.0 | Tong–Lin | 0.64 (0.62–0.661) | 0.325 (0.317–0.329) | 0.325 (0.317–0.329) | 0.035 (0.034–0.0361) | 11.1 (10.9–11.3) | 0.942 (0.362–1.39) | 0.942 (0.362–1.39) |
| Jwide_adk | 128 | 110.0, -0.0709, 4.55, 42.0, 0.0 | ADK | 0.601 (0.575–0.627) | 0.319 (0.312–0.324) | 0.319 (0.312–0.324) | 0.0328 (0.0317–0.0339) | 11.1 (10.9–11.3) | 0.728 (0.0703–1.22) | 0.728 (0.0703–1.22) |
| Jwide_adk | 128 | 110.0, -0.0709, 4.55, 42.0, 0.0 | Tong–Lin | 0.643 (0.619–0.668) | 0.329 (0.323–0.334) | 0.329 (0.323–0.334) | 0.0351 (0.0341–0.0362) | 11.1 (10.9–11.3) | 0.728 (0.0703–1.22) | 0.728 (0.0703–1.22) |
| Jwide_tl | 128 | 110.0, -0.0711, 4.42, 41.9, 0.0 | ADK | 0.6 (0.574–0.627) | 0.318 (0.312–0.323) | 0.318 (0.312–0.323) | 0.0327 (0.0316–0.0339) | 11.1 (10.9–11.3) | 0.711 (0.0603–1.2) | 0.711 (0.0603–1.2) |
| Jwide_tl | 128 | 110.0, -0.0711, 4.42, 41.9, 0.0 | Tong–Lin | 0.643 (0.618–0.668) | 0.329 (0.323–0.334) | 0.329 (0.323–0.334) | 0.0351 (0.0341–0.0362) | 11.1 (10.9–11.3) | 0.711 (0.0603–1.2) | 0.711 (0.0603–1.2) |
| S_adk | 128 | 110.0, -0.1, 21.5, -67.7, 0.0 | ADK | 0.489 (0.485–0.492) | 0.421 (0.42–0.423) | 0.421 (0.42–0.423) | 0.0241 (0.0237–0.0244) | 12.6 (12.5–12.7) | 0.0 (0.0–0.0) | 0.0 (0.0–0.0) |
| S_adk | 128 | 110.0, -0.1, 21.5, -67.7, 0.0 | Tong–Lin | 0.539 (0.536–0.542) | 0.441 (0.44–0.442) | 0.441 (0.44–0.442) | 0.0266 (0.0262–0.0269) | 12.6 (12.5–12.6) | 0.0 (0.0–0.0) | 0.0 (0.0–0.0) |
| S_tl | 128 | 110.0, -0.1, 21.6, -67.1, 0.0 | ADK | 0.485 (0.481–0.488) | 0.421 (0.42–0.423) | 0.421 (0.42–0.423) | 0.0239 (0.0235–0.0242) | 12.6 (12.5–12.6) | 0.0 (0.0–0.0) | 0.0 (0.0–0.0) |
| S_tl | 128 | 110.0, -0.1, 21.6, -67.1, 0.0 | Tong–Lin | 0.535 (0.531–0.538) | 0.441 (0.44–0.442) | 0.441 (0.44–0.442) | 0.0264 (0.026–0.0267) | 12.5 (12.5–12.6) | 0.0 (0.0–0.0) | 0.0 (0.0–0.0) |
| Swide_adk | 128 | 110.0, -0.129, 20.9, -69.5, 0.0 | ADK | 0.437 (0.434–0.44) | 0.429 (0.426–0.431) | 0.429 (0.426–0.431) | 0.0203 (0.02–0.0206) | 13.3 (13.2–13.4) | 0.0 (0.0–0.0) | 0.0 (0.0–0.0) |
| Swide_adk | 128 | 110.0, -0.129, 20.9, -69.5, 0.0 | Tong–Lin | 0.486 (0.482–0.489) | 0.45 (0.448–0.453) | 0.45 (0.448–0.453) | 0.0226 (0.0222–0.0229) | 13.3 (13.2–13.4) | 0.0 (0.0–0.0) | 0.0 (0.0–0.0) |
| Swide_tl | 128 | 110.0, -0.129, 20.9, -68.8, 0.0 | ADK | 0.436 (0.433–0.44) | 0.429 (0.426–0.431) | 0.429 (0.426–0.431) | 0.0202 (0.0199–0.0205) | 13.3 (13.2–13.4) | 0.0 (0.0–0.0) | 0.0 (0.0–0.0) |
| Swide_tl | 128 | 110.0, -0.129, 20.9, -68.8, 0.0 | Tong–Lin | 0.485 (0.482–0.489) | 0.45 (0.448–0.453) | 0.45 (0.448–0.453) | 0.0225 (0.0222–0.0229) | 13.3 (13.2–13.4) | 0.0 (0.0–0.0) | 0.0 (0.0–0.0) |

Tong and Lin's rate over ADK's at the same shape and carrier phase, mean and range of the ratio:

| shape | J | S | S, dopant only | dopant's counted charge |
|---|---|---|---|---|
| reference | 1.15 (1.13–1.18) | 1.07 (1.06–1.09) | 1.07 (1.06–1.09) | 1.15 (1.13–1.18) |
| J_adk | 1.07 (1.06–1.07) | 1.03 (1.03–1.04) | 1.03 (1.03–1.04) | 1.07 (1.07–1.08) |
| J_tl | 1.07 (1.07–1.08) | 1.03 (1.03–1.04) | 1.03 (1.03–1.04) | 1.07 (1.07–1.08) |
| Jwide_adk | 1.07 (1.07–1.08) | 1.03 (1.03–1.04) | 1.03 (1.03–1.04) | 1.07 (1.07–1.08) |
| Jwide_tl | 1.07 (1.07–1.08) | 1.03 (1.03–1.04) | 1.03 (1.03–1.04) | 1.07 (1.07–1.08) |
| S_adk | 1.1 (1.1–1.1) | 1.05 (1.04–1.05) | 1.05 (1.04–1.05) | 1.1 (1.1–1.11) |
| S_tl | 1.1 (1.1–1.1) | 1.05 (1.04–1.05) | 1.05 (1.04–1.05) | 1.11 (1.1–1.11) |
| Swide_adk | 1.11 (1.11–1.11) | 1.05 (1.05–1.05) | 1.05 (1.05–1.05) | 1.11 (1.11–1.12) |
| Swide_tl | 1.11 (1.11–1.11) | 1.05 (1.05–1.05) | 1.05 (1.05–1.05) | 1.11 (1.11–1.12) |

![J and S of each law's optima under both laws](wp-128-barrier-suppressed-pulse-shapes/cross/pulse3d_scores.png)

- The same table at λ₀/24 along x is `cross24/scores.md`. S is 3 % lower there at S's optima, and the ratios between the rates are the same within 0.01.
- WP-087's and WP-118's own optima (`scores/scores.md`) behave alike: r5 stays the best of J's four and r4 of S under both rates. The two dopant-only optima at focus 140 and 152 gain 3 % in the dopant's S. Their J and S of all electrons change by 0.4 % at most, because the plasma's own electrons dominate them.
- With the TOD past WP-087's bound of 30, J gains 0.4 %. With z12 past WP-118's bound of −0.1, S gains 2 %. Both hold under either rate.

## The gradients

Central differences of J along its gradient and two random directions, relative to the duals, at the best start's optimum (the whole box for Tong and Lin's rate, half of it for ADK's):

| step (scaled parameters) | Tong–Lin | ADK |
|---|---|---|
| 2⁻³ | −4.9, −2.9, −2.0 % | −4.3, −2.3, −1.7 % |
| 2⁻⁵ | −0.8, −0.6, −2.6 % | −0.8, −2.4, +0.7 % |
| 2⁻⁷ | −4.4, −8.6, −4.8 % | +2.5, +3.1, +0.5 % |

S's partials at WP-118's optimum r4 under Tong and Lin's rate, in the scaled parameters. "Shifted" is the same point with the GDD changed by ±0.1 % and ±1 %:

| | focus | z12 | GDD | TOD |
|---|---|---|---|---|
| duals, whole box | 1.01 | −0.083 | 0.027 | −0.002 |
| duals, half box | 1.09 | −0.121 | 0.037 | −0.002 |
| duals, whole box, shifted | 0.26 to 0.92 | −0.043 to 0.294 | −0.081 to 0.016 | 0.003 to 0.007 |
| duals, half box, shifted | 0.59 to 1.01 | −0.085 to 0.122 | −0.043 to 0.026 | 0.004 to 0.007 |
| values, steps 0.003 to 0.03 | not run | −0.034 to −0.044 | −0.008 to 0.005 | 0.001 to 0.012 |

S itself moves by less than 0.04 % over these shifts. So the 7.6 % between the whole and the half box (`mirror=1`, WP-125) is well inside the scatter of S's duals within the whole box, and is no evidence against the mirror plane. The two boxes agree to 0.09 % in the values and 0.25 % in J's partials. The cause of the scatter is not known.

## Not shown

- The absolute S. WP-118's review found it 11 and 14 % higher at two phases with Δy and Δz halved. Here only Δx was refined.
- An optimization past focus 110, where the plasma injects its own electrons.
- The check of S's gradient by central differences at the end of its search under Tong and Lin's rate (5 of 36 runs), and S's search by gradients under ADK's rate: the rental ended first. WP-118 did the second.
- That either rate gives the charge of an experiment. N⁶⁺ → N⁷⁺ has no reference rate (WP-101), and the ionization takes no energy from the field.

## Where the data is

The tables, manifests, search paths and the check of the half box are in the directory next to this file. The records of the 982 runs, their logs and the driver (8 MB) are on the branch `runs/wp128-barrier-suppressed-rtxpro6000`; `scripts/rundata/run-data.sh fetch reports/wp-128-barrier-suppressed-pulse-shapes/published.toml` brings them back and checks their hashes.
