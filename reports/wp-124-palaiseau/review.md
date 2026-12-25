# Review of `reports/wp-124-palaiseau.md`

A fresh numerics-reviewer (claude-opus-5-6, 2026-12-25) recomputed every cell of the table from the runs' `result.json`, both scripts' a₀ against openPMD-viewer 1.11.0's `get_a0`, the unit conversions and the numbers quoted from the paper, and found them right. No simulation was repeated. Its findings on the first text, and what was done:

| finding | answer |
|---|---|
| 1. The table's names of the runs are empty: the script takes the name of a path that ends in a slash. | Fixed in `palaiseau.jl`; table and sidecar made again. |
| 2. The paper's Figure 6(c) has two saturated patches in hydrogen, and the text named one. The first contains the frequencies of all runs from 0.66 to 0.9·10²⁰ cm⁻³; the second is next to FBPIC's at the stated density. | The claim is out of the summary, both patches are in the figure and the notes, and the frequency at z = 75 µm is the nearest sample instead of an interpolation across a jump. |
| 3. "Half the density" was written as a fact. The best density is not sharp, FBPIC's pulse peaks 5 to 17 µm early there, and no density gives both the curve and the beam. | The summary and WP-124 call it a candidate and say that the cause is not found. |
| 4. The result rests on the assumption that the paper's a₀ is openPMD-viewer's, and at the stated density ParticleMesh recorded only the field. | Both said, the assumption in the summary. |
| 5. The charge depends on where along the gas it is read. | A note gives the spread. |
| 6. The pulse carries 2.5 mJ, not 2.7. | In "Not shown". |
| 7. Measured beams: "trap nothing" is "no electron above 1.5 MeV"; the energies and the reason for a₀ = 0.92 were missing; Figure 3(a) prints 2.0 pC. | Corrected. |
| 8. Small numbers and wording: FBPIC's distance is 0.06 to 0.07, the runs end at 157 to 165 µm, `gas0.5` repeats the field, the field is one component. | Corrected. |
| 9. The header had no hashes of the inputs. | Added. |
| 10. The work package was marked done without saying what separates the simulations. | It stays active, with that as what is left. |

The run it recommended next, FBPIC with neutral gas at the stated density, the laser started at z = −180 µm, the whole gas profile and Δz = 20.6 nm, is `paper` in the report, added after the review with `paper-g050`. The scan of the pulse's duration that it named after that was not run.
