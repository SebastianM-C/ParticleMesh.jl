# WP-125: the 3D pulse case on half the box

**Summary.**
- With a mirror plane through the laser's axis and polarization, a whole run of the 3D pulse-shape case is 1.61 to 1.62 times faster on an RTX PRO 6000, and 1.71 times with duals of four parameters: 2.5 s and 9.6 s instead of 4.0 s and 16.5 s. The state takes half the memory.
- J differs from the whole box's by 0.01 to 0.05 %, and the four partials at the base pulse by 0.01 to 0.06 %.
- It fits a pulse symmetric about the plane: nine of the case's fourteen parameters (`free=even`). The other five wavefront modes are refused.

| | |
|---|---|
| Work package | WP-125; goals A2, A4, A8 |
| Code | `scripts/fast3d/trims.jl` at commit `6df60d4a`, `dirty = false` |
| Run | `wp-125-mirror-plane-3d/wp125-mirror-rtxpro6000` (`result.toml`, `manifest.toml`, whose `run_id` is `trims` and whose `work_package` is the script's, WP-121) |
| Input hashes | none; the output's SHA-256 is in the manifest |
| Environment | Julia 1.13.5; one rented NVIDIA RTX PRO 6000 Blackwell Server Edition (600 W), AMD EPYC 9555 host, four Julia threads, nothing else on the card |
| Status | measured, two timed runs per row, the second shown; no independent review |

## Results

λ₀/16, Float32, `Reference()`. The time is that of the steps, with the device synchronized at both ends. `trimmed` is the case as `cases/pulse-3d.toml` has it, on 192 × 128 × 128 cells, and `mirror` the same on 192 × 128 × 64. `focus110-chirped` is focus 110, z₁₂ −0.05, GDD 10.48, TOD −30.

| point | variant | steps | run, s | ms per step | times faster | J | J against the first |
|---|---|---|---|---|---|---|---|
| base | trimmed | 887 | 3.98 | 4.48 | 1.0 | 0.01750263199210167 | 0.0 % |
| base | mirror | 887 | 2.46 | 2.77 | 1.62 | 0.01749739609658718 | -0.03 % |
| base-dual4 | trimmed | 887 | 16.49 | 18.6 | 1.0 | 0.01750262640416622 | 0.0 % |
| base-dual4 | mirror | 887 | 9.62 | 10.85 | 1.71 | 0.017497384920716286 | -0.03 % |
| focus110-chirped | trimmed | 887 | 3.98 | 4.49 | 1.0 | 0.5469436049461365 | 0.0 % |
| focus110-chirped | mirror | 887 | 2.46 | 2.77 | 1.62 | 0.5467627048492432 | -0.033 % |
| gdd-12-tod-30 | trimmed | 887 | 3.98 | 4.48 | 1.0 | 0.004618134815245867 | 0.0 % |
| gdd-12-tod-30 | mirror | 887 | 2.46 | 2.77 | 1.62 | 0.004617662634700537 | -0.01 % |
| gdd12-tod-30 | trimmed | 887 | 3.91 | 4.41 | 1.0 | 0.024604633450508118 | 0.0 % |
| gdd12-tod-30 | mirror | 887 | 2.43 | 2.74 | 1.61 | 0.024592585861682892 | -0.049 % |
| gdd12-tod30 | trimmed | 887 | 3.94 | 4.45 | 1.0 | 0.020531952381134033 | 0.0 % |
| gdd12-tod30 | mirror | 887 | 2.44 | 2.75 | 1.62 | 0.02052285335958004 | -0.044 % |

The partials of J at the base pulse (`base-dual4`), and the bytes of the state:

| variant | focus | z₁₂ | GDD | TOD | state, GiB (plain / duals) |
|---|---|---|---|---|---|
| trimmed | 3.26923e-3 | -0.430918 | 1.22723e-3 | 1.91532e-4 | 2.07 / 6.98 |
| mirror | 3.26850e-3 | -0.430892 | 1.22646e-3 | 1.91450e-4 | 1.05 / 3.53 |

On the same card, half a box is the whole box to roundoff in 2D and 3D (T-1597, 134 checks, at commit `441daf4a`), and the 621 CUDA digests of runs without a mirror plane are the same at `6df60d4a` and on main at `1894a6e8`. The partials carry more roundoff than the values: in T-1593 up to 683 eps in `Dual{Float32,3}` and 885 in `Dual{Float64,3}`, against 5 and 8 for the values. The whole box has as much without a half box, 891 and 234 eps between its own two halves, the largest at the same place.

## Not shown

- Where the rest of the factor 2 goes: no kernel was timed on its own.
- The partials at the chirped pulses, and in the other five parameters that keep the symmetry.
- Other cards. On an RTX 5090 the whole box takes 3.9 s and 16.5 s (`wp-121-trims-3d.md`), but the half box was not run there.

## Where the data is

In the directory next to this file. `julia +1.13 --project=scripts scripts/fast3d/trims.jl table reports/wp-125-mirror-plane-3d/wp125-mirror-rtxpro6000` prints the first table.
