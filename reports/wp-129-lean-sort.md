# WP-129: the sort before the push, and one set of current sums for all species

**Summary.**
- Whole runs of the 3D pulse-shape case are 1.05 to 1.07 times faster on an RTX PRO 6000 Blackwell, 1.06 times over the five pulses together and 1.06 times with 4 partials: 3.8 s instead of 4.0 s, and 15.6 s instead of 16.5 s.
- In the trapped 3D case a step takes 6.22 ms instead of 6.51 ms, and 25.4 ms instead of 26.6 ms with 4 partials.
- The sort takes 0.14 ms less per step (0.29 ms with 4 partials) and the current 0.17 ms less (0.71 ms). Push, window and fields take the same time within 0.02 ms.
- J moves by 7·10⁻⁷ of itself or less, and its partials by up to 5·10⁻⁶: the species of a state share one scale for the current's integers, which changes the last digits.

| | |
|---|---|
| Work package | WP-129 (`trace/wp/WP-129-lean-sort-shared-sums.md`); goals A2, A4, A7, A8 |
| Code | `scripts/fast3d/trims.jl` and `scripts/fast3d/trapped.jl`; `main` at commit `1894a6e8`, the change at commit `4804d780`; `dirty = false` in every manifest |
| Runs | `wp-129-lean-sort/`: `trims-<n>-*` the whole runs in the order they ran, `phases-p0-*` and `phases-p4-*` the trapped case without and with 4 partials; each with `result.toml` and `manifest.toml` |
| Input hashes | SHA-256 of `result.toml` in each `manifest.toml` |
| Environment | Julia 1.13, CUDA backend, one rented NVIDIA RTX PRO 6000 Blackwell Server Edition (driver 580.196.07, 600 W limit; clocks not locked), AMD EPYC 9555 host, nothing else running on the card |
| Status | measured, two runs per row for the whole runs, one for the trapped case; no independent review |

## Results

`trims.jl table`: the case as `cases/pulse-3d.toml` has it, λ₀/16, Float32, `Reference()`, a sort in one step of four. The time is that of the steps, with the device synchronized at both ends, after a run that compiles. The rows of a point are in the order the runs ran: `main`, the change, the change, `main`; the ratios are against the first.

| point | variant | steps | run, s | ms per step | times faster | J | J against the first |
|---|---|---|---|---|---|---|---|
| base | trimmed | 887 | 4.16 | 4.69 | 1.0 | 0.01750263199210167 | 0.0 % |
| base | trimmed | 887 | 3.83 | 4.31 | 1.09 | 0.017502620816230774 | -0.0 % |
| base | trimmed | 887 | 3.91 | 4.41 | 1.06 | 0.017502620816230774 | -0.0 % |
| base | trimmed | 887 | 4.06 | 4.57 | 1.03 | 0.01750263199210167 | 0.0 % |
| base-dual4 | trimmed | 887 | 16.5 | 18.6 | 1.0 | 0.01750262640416622 | 0.0 % |
| base-dual4 | trimmed | 887 | 15.56 | 17.54 | 1.06 | 0.017502646893262863 | 0.0 % |
| base-dual4 | trimmed | 887 | 15.56 | 17.54 | 1.06 | 0.017502646893262863 | 0.0 % |
| base-dual4 | trimmed | 887 | 16.5 | 18.6 | 1.0 | 0.01750262640416622 | 0.0 % |
| focus110-chirped | trimmed | 887 | 3.99 | 4.5 | 1.0 | 0.5469436049461365 | 0.0 % |
| focus110-chirped | trimmed | 887 | 3.79 | 4.28 | 1.05 | 0.5469438433647156 | 0.0 % |
| focus110-chirped | trimmed | 887 | 3.79 | 4.28 | 1.05 | 0.5469438433647156 | 0.0 % |
| focus110-chirped | trimmed | 887 | 3.99 | 4.49 | 1.0 | 0.5469436049461365 | 0.0 % |
| gdd-12-tod-30 | trimmed | 887 | 4.02 | 4.53 | 1.0 | 0.004618134815245867 | 0.0 % |
| gdd-12-tod-30 | trimmed | 887 | 3.8 | 4.28 | 1.06 | 0.004618134815245867 | 0.0 % |
| gdd-12-tod-30 | trimmed | 887 | 3.8 | 4.28 | 1.06 | 0.004618134815245867 | 0.0 % |
| gdd-12-tod-30 | trimmed | 887 | 3.98 | 4.49 | 1.01 | 0.004618134815245867 | 0.0 % |
| gdd12-tod-30 | trimmed | 887 | 4.05 | 4.56 | 1.0 | 0.024604633450508118 | 0.0 % |
| gdd12-tod-30 | trimmed | 887 | 3.74 | 4.21 | 1.08 | 0.02460465021431446 | 0.0 % |
| gdd12-tod-30 | trimmed | 887 | 3.74 | 4.22 | 1.08 | 0.02460465021431446 | 0.0 % |
| gdd12-tod-30 | trimmed | 887 | 3.94 | 4.45 | 1.03 | 0.024604633450508118 | 0.0 % |
| gdd12-tod30 | trimmed | 887 | 3.97 | 4.47 | 1.0 | 0.020531952381134033 | 0.0 % |
| gdd12-tod30 | trimmed | 887 | 3.75 | 4.22 | 1.06 | 0.020531952381134033 | 0.0 % |
| gdd12-tod30 | trimmed | 887 | 3.75 | 4.23 | 1.06 | 0.020531952381134033 | 0.0 % |
| gdd12-tod30 | trimmed | 887 | 3.94 | 4.45 | 1.01 | 0.020531952381134033 | 0.0 % |

`trapped.jl table`, in ms: `main` first, then the change. The phases are means of 20 steps from step 600 with a device synchronization after each phase; "run" is the time per step over the rest of the 985 steps, without synchronization between phases. The case has 7.2 million plasma electrons and 26 thousand from ionization.

| case | type | step | push | sort | window | deposit | fields | sum | times faster | run, ms per step | times faster | J, rel. to reference | births delayed |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 3D | Float32 | reference-sort4 | 1.15 | 0.82 | 0.37 | 2.44 | 0.69 | 5.46 | 1.0 | 6.51 | 1.0 |  | 0 |
| 3D | Float32 | reference-sort4 | 1.14 | 0.67 | 0.36 | 2.27 | 0.69 | 5.13 | 1.07 | 6.22 | 1.05 | 2.5e-7 | 0 |
| 3D | Dual{Float32,4} | reference-sort4 | 4.58 | 1.54 | 1.37 | 12.64 | 3.04 | 23.18 | 1.0 | 26.59 | 1.0 |  | 0 |
| 3D | Dual{Float32,4} | reference-sort4 | 4.58 | 1.25 | 1.38 | 11.92 | 3.05 | 22.19 | 1.04 | 25.37 | 1.05 | 4.8e-6 | 0 |

- The sort moves 11 arrays instead of 17, and only the alive particles. It sorts by the cell each particle is about to reach, so that the current finds the order as fresh as when the sort stood behind the push.
- The zero fill of the integer sums and their conversion to floats, which run over the whole grid, run once per step instead of once per species. With 4 partials each component has five sums instead of one.

## Verification

- `Reference()` on the CPU backend: the particles and fields of a run have the same bits at every sort period, with tiles, with `resort`, with a window, its refills and ionization, in 1D, 2D and 3D (T-1393, T-1492, T-1566, T-1630, T-1631, T-1633), and the shared current those of one species with all the particles, also with opposite charges (T-1634). This holds while the slots in use of all species together stay between the same two powers of two, since the integers' scale depends on their number.
- With one species a run has `main`'s bits, on the CPU backend and on this card. Of the digests of `scripts/digest/digest.jl`, all of the engine's agree with `main`'s: 351 on this card, 639 on the CPU.
- With several species the fields of the short 3D runs differ from `main`'s by at most 6 eps of the largest field on this card, those of the two-stream runs by up to 204 eps and those of the Weibel runs by up to 783 eps. That is rounding too: in these runs the field is what two cancelling beams leave, 10⁻⁴ next to beam currents of 0.05 and 0.15, and on the CPU backend the difference is at most 0.05 eps as an absolute number, grows about linearly with the steps, and is the same number of eps in Float32 and Float64. `main`'s own `Fast()` and `Reference()` differ by 1100 to 76000 eps of the largest field there.
- The engine's new tests pass on this card (625 checks: T-1630, T-1631, T-1634, T-1635).
- Enzyme's reverse mode through the lean sorts and one deposit of two species gives the bits of full sorts and a deposit each (T-1632), and the pullback of the lean sort leaves no adjoint to the old positions (T-1638).

## Not shown

- Other cards, 2D, and a run with one species, where nothing is shared.
- The mirror plane (WP-125) together with this change: `main` at `1894a6e8` does not have it.
- A species much lighter than the heaviest loses digits in Float32, as the docstring of `EMNumerics` says for `sort_every`: with 2²⁰ slots its current is off by 3.5·10⁻⁷ of itself at 10⁻⁴ of the weight and by 2.7·10⁻⁵ at 10⁻⁶, where `main` has 2·10⁻⁷. The 3D case's dopant electrons were not looked at by themselves.
