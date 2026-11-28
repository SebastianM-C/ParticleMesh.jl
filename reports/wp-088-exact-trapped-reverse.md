# WP-088: the trapped-beam step's reverse pass without its open disagreements

**Summary.**
- The drift of #548 does not reproduce on today's code. On an RTX 5090, the checkpointed reverse gradient with 40 steps per segment, in one Enzyme call or in 40 one-step calls, agrees with the one at 20 steps to 4.4·10⁻⁵ relative or better. All three agree with Dual{1} to 6.8·10⁻⁵ in the waist, focus and density. One call through n steps agrees with n chained one-step calls to 2.0·10⁻⁶ at n = 40 (`trapped.jl segcheck`). WP-078 measured 10 % at C = 40 with its hand-rolled segment loop on older code. That loop and that code are gone: WP-080's `checkpoint_for` reverses one step per call. The cause of the old drift was not looked for.
- The whole run's gradient is not shown to agree with duals to roundoff, because no Dual run follows the Float32 run: the Float32 J is the same to the last digit on both cards, while the Dual{1} run's J sits 1.3·10⁻⁶ below it and the Dual{4} runs' 0.9 and 1.8·10⁻⁶ below (table). Against Dual{1} the reverse is within 6.8·10⁻⁵. Dual{4} sits 1.0 to 1.4·10⁻³ from both in the waist and 2.9 to 4.2·10⁻⁴ in the density. Followed in #622.
- The flag-sum workaround of #565 is not needed: #576 replaced both flag sums with `add_count!`, declared inactive, and every reverse run here loads only `active_reduce.jl`.
- The per-piece dot-product mismatches of #566 were the check's own, not Enzyme's. `current!`'s came from checking it at the step's start (WP-078's harness). Checked after the pieces of the step that precede it (`PM_CHECK_CTX=1`), it agrees to 7.3·10⁻⁸. The births' came from the forward side. At a birth step every alive atom without a birth has w = a.w·pending exactly zero (pending is zero, or a.w is, outside the dopant), and ForwardDiff 1.4.6 takes `Dual(0, ẇ) > 0` as true for ẇ > 0, so a random tangent there gives the Dual run births the Float32 run does not have (#604). On the CPU at λ₀/8 (`probes/dual_primal.jl` with `PM_CHECK_KINKS=1`): 2177 extra births with a tangent on every array, 1185 with one on `pending` only (`PM_CHECK_ONLY=pending`). With no tangent on those atoms, the Dual run equals the Float32 run bitwise after every piece of the step (`probes/dual_primal.jl`, CPU, λ₀/8), and on the RTX 4080 SUPER the births agree to 3.3·10⁻⁷ and the whole step to 9.5·10⁻⁸. Leaving the kinks out removes the tangent on `pending`, the atoms' weights and the bound populations from 31327 of the 32040 alive atoms, so those arrays are checked on the 713 atoms with a birth only.
- `probes/ionize_probe.jl` checked the reverse of the ionization on the 5090 without a Dual reference: with one indicator seed at a time and with random seeds on `pending`, `emitted` and the electrons' weights, every atom's adjoint of `pending`, `emitted` and the weights matches the one the kernel's code implies (largest difference 7.5·10⁻⁹), and seeds of ones on each of the 20 other arrays of the frame and the fields reach none of them.

| | |
|---|---|
| Work package | WP-088 (`trace/wp/WP-088-exact-trapped-reverse.md`); goals A0, A7, A8 |
| Commits | RTX 5090 runs `094948ed`: a local merge, on the 5090, of this branch at `f77d2795` with #576's head `cdf4f0db`, before #576 merged; it is not on GitHub, and its inputs are hashed in each manifest. RTX 4080 SUPER: the dot-product checks of births and `ionize_k` and the Dual{1} runs at `7cb03ee1`, the step check and the C = 20 gradient at `f507bae6` (one line of `probes/trapped_pieces.jl` apart) |
| Runs | `runs/wp088-gpu` (`wp-088-exact-trapped-reverse/published.toml`; `run-data.sh fetch` it): `5090/wp088-5090` (`scripts/enzyme/wp088_batch.sh`: three gradients, `segcheck`, the checks), `5090/wp088-ionize*.log` (`probes/ionize_probe.jl`), `4080/wp088-4080` and `4080/wp088-4080-b` (the same scripts through a Julia driver). Host names and home paths in the logs are redacted |
| Input hashes | SHA-256 of every input in each run's `manifest.toml` under `wp-088-exact-trapped-reverse/runs/` |
| Environment | Enzyme 0.13.221, KernelAbstractions 0.10.8, ForwardDiff 1.4.6; RTX 5090 with an AMD Ryzen 9 9950X host, Julia 1.13.4; RTX 4080 SUPER with an Intel Core i9-14900K host, Julia 1.13.3; Float32, Reference mode, `CompensatedGather(k = 1)`, λ₀/32, Δy = π/8 |
| Status | measured, not independently reviewed |

## Setup

The case is WP-078's: WP-065's trapped-beam case at its base point, 1799 steps. `trapped.jl grad` reverses checkpointed segments of C steps from the last (`steps_per_call` < C: each segment reversed one step at a time from device copies), and runs a Dual{4} in the same process. `trapped.jl cost method=dual1 dir=j` is one Dual{1} run in parameter j. The dot-product check (`probes/trapped_pieces.jl <piece> 180 32 2 check`) puts a random tangent v on every floating-point array of the state at step 1080 (but the scratch arrays and, since `16c3b12`, the births' kinks) and a random adjoint r on every array after the piece, and compares ⟨Jᵀr, v⟩ from the reverse with ⟨r, Jv⟩ from the Dual run, both minus ⟨r, v⟩. Each piece runs after the pieces of the step that precede it.

## Results

`julia +1.13 --project=scripts scripts/enzyme/wp088_report.jl scripts/runs/wp088-gpu reports/wp-088-exact-trapped-reverse.md`, unchanged (the second argument checks that every line below is in this report):

| gradient | card | commit | J of the run's primal | dJ/dτ | dJ/dw | dJ/dfocus | dJ/dn | largest relative difference from Dual{1} (w, focus, n) |
|---|---|---|---|---|---|---|---|---|
| reverse, C = 20, 20 step(s) per call, device checkpoints | RTX 5090 | 094948ed | 0.0260086562 | -6.169066e-03 | 7.674772e-04 | 2.037848e-03 | 1.651647e+00 | 3.3e-05 |
| Dual{4} (same process) | RTX 5090 | 094948ed | 0.0260086097 | -6.169453e-03 | 7.666537e-04 | 2.037828e-03 | 1.652174e+00 | 1.0e-03 |
| reverse, C = 40, 40 step(s) per call, device checkpoints | RTX 5090 | 094948ed | 0.0260086562 | -6.169002e-03 | 7.674822e-04 | 2.037850e-03 | 1.651613e+00 | 4.5e-05 |
| reverse, C = 40, 1 step(s) per call, device checkpoints | RTX 5090 | 094948ed | 0.0260086562 | -6.168871e-03 | 7.674915e-04 | 2.037850e-03 | 1.651575e+00 | 6.8e-05 |
| reverse, C = 20, 20 step(s) per call, host checkpoints | RTX 4080 SUPER | f507bae6 | 0.0260086562 | -6.169068e-03 | 7.674729e-04 | 2.037849e-03 | 1.651648e+00 | 2.7e-05 |
| Dual{4} (same process) | RTX 4080 SUPER | f507bae6 | 0.0260086320 | -6.169739e-03 | 7.664178e-04 | 2.037804e-03 | 1.652344e+00 | 1.3e-03 |
| Dual{1}, one run per parameter | RTX 4080 SUPER | 7cb03ee1 | 0.0260086227 |  | 7.674522e-04 | 2.037862e-03 | 1.651688e+00 |  |

| piece | card | commit | tangent | births' kinks | ⟨Jᵀr,v⟩−⟨r,v⟩ | ⟨r,Jv⟩−⟨r,v⟩ | relative |
|---|---|---|---|---|---|---|---|
| current | RTX 5090 | 094948ed | every array |  | -5.836006e+03 | -5.836006e+03 | 7.32e-08 |
| ionize | RTX 5090 | 094948ed | on pending only | tangent on them | -1.374991e+01 | +1.061101e+02 | 1.13e+00 |
| ionize | RTX 5090 | 094948ed | every array | tangent on them | +5.164578e+01 | +2.732954e+00 | 1.79e+01 |
| ionize_nobirth | RTX 5090 | 094948ed | every array |  | +2.419198e-01 | +2.419210e-01 | 4.66e-06 |
| step | RTX 5090 | 094948ed | every array | tangent on them | +3.322501e+03 | +5.738156e+03 | 4.21e-01 |
| ionize | RTX 4080 SUPER | 7cb03ee1 | on pending only | left out | -1.374991e+01 | -1.374990e+01 | 3.29e-07 |
| ionize | RTX 4080 SUPER | 7cb03ee1 | every array | left out | +5.164578e+01 | +5.164576e+01 | 3.33e-07 |
| ionize_k | RTX 4080 SUPER | 7cb03ee1 | every array | left out | +5.164578e+01 | +5.164576e+01 | 3.51e-07 |
| step | RTX 4080 SUPER | 7cb03ee1 | every array | tangent on them | +3.322501e+03 | +5.738156e+03 | 4.21e-01 |
| step | RTX 4080 SUPER | f507bae6 | every array | left out | +3.278909e+03 | +3.278909e+03 | 9.50e-08 |

One call through n steps against n chained calls, from step 900 (RTX 5090, 094948ed, seed 7):

| n | largest relative difference over the start state's arrays | that array | replay gap |
|---|---|---|---|
| 1 | 1.79e-07 | st.modifiers.2.node.3 | 1.19e-07 |
| 2 | 3.41e-07 | st.modifiers.2.node.3 | 2.38e-07 |
| 5 | 3.01e-07 | st.modifiers.2.node.3 | 1.07e-06 |
| 10 | 4.31e-07 | st.fields.Bz | 1.43e-06 |
| 20 | 8.93e-07 | st.fields.Bz | 3.89e-06 |
| 30 | 1.42e-06 | st.fields.Bz | 1.20e-05 |
| 40 | 1.98e-06 | st.fields.Bz | 1.73e-05 |

## Not shown

- Dual{1} in the duration and a Dual{1} run on the 5090 beside its C = 40 gradient: the 4080 cannot hold the C = 40 reverse (out of memory in the reverse, `4080/wp088-4080-b/02-*.log`), and a job for the 5090's queue was not submitted. dJ/dτ is compared only with Dual{4} (1.1·10⁻⁴ or better).
- Why the Dual runs' primals differ from the Float32 run's and from each other, and why Dual{4} differs between the cards: #622.
- Why the reverse gradients at C = 20, C = 40 and C = 40 one step per call differ by up to 4.4·10⁻⁵ when repeated runs of one setting differ by about 10⁻⁶ (WP-078, #529). The replay gap of `segcheck` (the reverse's forward sweep against the stored primal, 1.7·10⁻⁵ after 40 steps) is one candidate; it was not tested.
- The other pieces' checks (sharpen, push, retire, solve, window) on their own: the step's check covers them together.
- Whether a gradient run with parameter tangents ever meets the births' kink: #604.
