# What the two runs of box8.sh would mean (written 2026-12-25, before they ran)

From the paper: neutral hydrogen with ADK, the laser from z = -180 um, dz = 20.6 nm, dr = 2 dz, three modes, 32 particles per cell, 4.2 fs, and the gas curve as drawn in Figure 6(d) (peak 2.09e20 as read, "2e20" in the text).
Assumed: the pulse has no chirp and carrier phase 0; waist, focus and a0 from the drawn vacuum curve (2.5 mJ, the text has 2.7); 2 x 2 x 8 as the split of the 32; a window of 25.6 um; a box of 40 um radius with gas out to 20 um.

"The curve fits": mean distance from the paper's a0 (openPMD-viewer's definition, z = -80 to 154 um) at most 0.08 and the peak within 10 um of 39 um. "The beam fits": 5 to 20 pC above 1.5 MeV, or in the 100 mrad cone above 0.1 MeV, with a spectral peak at 6 to 10 MeV.

1. Stated density, curve and beam fit: the difference was our start, the thin gas or the box. The half-density idea is dropped, and ParticleMesh's case gets the same start and gas.
2. Stated density, focus still near z = 0 and distance above 0.3: start, thin gas, grid and box are not the cause. What is left is the density, or something the paper does not give (chirp, phase).
3. Half density, curve and beam fit: a lower density in the paper's run is then the likely explanation, still only its authors could confirm it.
4. Half density, curve fits but the beam does not (as before): the density alone does not explain the paper, and I stop there.
Anything between these is reported as undecided. FBPIC's charge changes by about 5 % between equal runs, so smaller differences mean nothing.
The spectrum at z = 75 um is compared with both saturated patches of Figure 6(c), 0.53 to 0.80 and 0.92 to 1.00.
