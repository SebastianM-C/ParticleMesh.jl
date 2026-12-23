# WP-120 and WP-121: the 3D pulse case without the vacuum's particles and without idle time

**Summary.**
- Leaving out the vacuum's weightless electrons (WP-120) makes a whole run of the 3D pulse-shape case 1.17 to 1.18 times faster on an RTX 5090, and 1.23 times with duals of four parameters. J is the same in every bit at all five pulses, and so are the four partials.
- With the case's trims as well (WP-121) it is 1.46 to 1.51 times faster, 1.54 times with duals: 3.9 s and 16.5 s instead of 5.7 s and 25.6 s.
- The trims move J by 0.05 to 0.40 %, and the base pulse's partials by 2 to 4 %.
- At the base pulse nearly all of that comes from the shift by 30, not from the shorter window, which alone moves J by 10⁻⁵ of itself and the partials by up to 2·10⁻⁴. 30 is not a whole number of time steps, so the last step lands 0.15 later against the pulse. At the corner GDD 12, TOD −30, whose front the shorter window cuts at 0.7 % of the peak, the window alone moves J by 0.35 %.

| | |
|---|---|
| Work packages | WP-120, WP-121; goals A2, A3, A4, A7 |
| Code | `scripts/fast3d/trims.jl` at commit `f1048d2e`, with the packages of that commit and, for `file`, of main at `7a9d6d6d`; both `dirty = false` |
| Runs | `wp-121-trims-3d/wp121-trims-main`, `wp-121-trims-3d/wp121-trims-branch` (`result.toml`, `manifest.toml`) |
| Input hashes | none; the outputs' SHA-256 are in the manifests |
| Environment | Julia 1.13.5; one rented NVIDIA GeForce RTX 5090 (575 W), AMD EPYC 9554 host, four Julia threads, nothing else on the card |
| Status | measured, one timed run per row after a warm-up run, no independent review |

## Results

λ₀/16, Float32, `Reference()`. The time is that of the steps, with the device synchronized at both ends. `file` is main's case, with the vacuum's particles. The others are without them: `untrimmed` is the same case, `early` has the shift by 30 alone, `short` the window of 12 λ₀ alone, and `trimmed` both, as `cases/pulse-3d.toml` has them. `focus110-chirped` is focus 110, z₁₂ −0.05, GDD 10.48, TOD −30.

| point | variant | steps | run, s | ms per step | times faster | J | J against the first |
|---|---|---|---|---|---|---|---|
| base | file | 985 | 5.71 | 5.79 | 1.0 | 0.01747097261250019 | 0.0 % |
| base | untrimmed | 985 | 4.86 | 4.93 | 1.17 | 0.01747097261250019 | 0.0 % |
| base | early | 887 | 4.52 | 5.1 | 1.26 | 0.017502514645457268 | 0.181 % |
| base | short | 985 | 4.21 | 4.28 | 1.35 | 0.017471104860305786 | 0.001 % |
| base | trimmed | 887 | 3.91 | 4.41 | 1.46 | 0.01750263199210167 | 0.181 % |
| base-dual4 | file | 985 | 25.55 | 25.93 | 1.0 | 0.017470985651016235 | 0.0 % |
| base-dual4 | untrimmed | 985 | 20.82 | 21.14 | 1.23 | 0.017470985651016235 | 0.0 % |
| base-dual4 | early | 887 | 19.53 | 22.01 | 1.31 | 0.01750250905752182 | 0.18 % |
| base-dual4 | short | 985 | 17.57 | 17.84 | 1.45 | 0.017471089959144592 | 0.001 % |
| base-dual4 | trimmed | 887 | 16.54 | 18.65 | 1.54 | 0.01750262640416622 | 0.181 % |
| focus110-chirped | file | 985 | 5.74 | 5.83 | 1.0 | 0.5475497245788574 | 0.0 % |
| focus110-chirped | untrimmed | 985 | 4.9 | 4.98 | 1.17 | 0.5475497245788574 | 0.0 % |
| focus110-chirped | early | 887 | 4.58 | 5.16 | 1.25 | 0.5469371676445007 | -0.112 % |
| focus110-chirped | short | 985 | 4.2 | 4.27 | 1.37 | 0.5474914312362671 | -0.011 % |
| focus110-chirped | trimmed | 887 | 3.93 | 4.43 | 1.46 | 0.5469436049461365 | -0.111 % |
| gdd-12-tod-30 | file | 985 | 5.92 | 6.01 | 1.0 | 0.004620419815182686 | 0.0 % |
| gdd-12-tod-30 | untrimmed | 985 | 5.01 | 5.09 | 1.18 | 0.004620419815182686 | 0.0 % |
| gdd-12-tod-30 | early | 887 | 4.59 | 5.18 | 1.29 | 0.00461795087903738 | -0.053 % |
| gdd-12-tod-30 | short | 985 | 4.22 | 4.29 | 1.4 | 0.0046209972351789474 | 0.012 % |
| gdd-12-tod-30 | trimmed | 887 | 3.91 | 4.41 | 1.51 | 0.004618134815245867 | -0.049 % |
| gdd12-tod-30 | file | 985 | 5.68 | 5.77 | 1.0 | 0.024505801498889923 | 0.0 % |
| gdd12-tod-30 | untrimmed | 985 | 4.83 | 4.9 | 1.18 | 0.024505801498889923 | 0.0 % |
| gdd12-tod-30 | early | 887 | 4.51 | 5.09 | 1.26 | 0.024530969560146332 | 0.103 % |
| gdd12-tod-30 | short | 985 | 4.14 | 4.2 | 1.37 | 0.024590423330664635 | 0.345 % |
| gdd12-tod-30 | trimmed | 887 | 3.85 | 4.34 | 1.48 | 0.024604633450508118 | 0.403 % |
| gdd12-tod30 | file | 985 | 5.73 | 5.81 | 1.0 | 0.020555954426527023 | 0.0 % |
| gdd12-tod30 | untrimmed | 985 | 4.88 | 4.95 | 1.17 | 0.020555954426527023 | 0.0 % |
| gdd12-tod30 | early | 887 | 4.54 | 5.11 | 1.26 | 0.020548013970255852 | -0.039 % |
| gdd12-tod30 | short | 985 | 4.17 | 4.24 | 1.37 | 0.020541416481137276 | -0.071 % |
| gdd12-tod30 | trimmed | 887 | 3.89 | 4.38 | 1.47 | 0.020531952381134033 | -0.117 % |

The partials of J at the base pulse (`base-dual4`):

| variant | focus | z₁₂ | GDD | TOD |
|---|---|---|---|---|
| file | 3.19637e-3 | -0.412946 | 1.19639e-3 | 1.98979e-4 |
| untrimmed | 3.19637e-3 | -0.412946 | 1.19639e-3 | 1.98979e-4 |
| short | 3.19659e-3 | -0.413005 | 1.19616e-3 | 1.99001e-4 |
| early | 3.26932e-3 | -0.430964 | 1.22774e-3 | 1.91476e-4 |
| trimmed | 3.26923e-3 | -0.430918 | 1.22723e-3 | 1.91532e-4 |

## Not shown

- The gain on a step in the middle of the run: by then the vacuum has left the window, and WP-084's trapped case takes 6.21 ms per step with and without WP-120 (`scripts/fast3d/trapped.jl`, 20 steps from step 600).
- The engine change after these runs, which gives a vacuum slot with a superluminal draw a valid momentum. It adds one selection per loaded particle and was tested on the same card, not timed.
- The partials at the chirped pulses, and other resolutions.
- A 3D run at the same read-out time as before. In 2D a shift by a whole number of steps leaves the base pulse's J within 0.01 % (T-1551), where 30 moves it by 0.36 %.

## Where the data is

In the two directories next to this file. `julia +1.13 --project=scripts scripts/fast3d/trims.jl table reports/wp-121-trims-3d/wp121-trims-main reports/wp-121-trims-3d/wp121-trims-branch` prints the first table.
