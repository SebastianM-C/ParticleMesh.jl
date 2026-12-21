+++
id = "WP-113"
status = "done"
goals = ["A5", "A6", "A9"]
depends_on = ["WP-003", "WP-017", "WP-019", "WP-092"]
adds_dependencies = ["HDF5"]
+++
# WP-113: the other codes' generators and readers as `CrossCode`, the linear theory and its fits as `LinearModes`

Move the Smilei and PIConGPU input generators and output readers of `scripts/crosscode` and `scripts/lwfa` into `lib/CrossCode`, and the dispersion roots, rate fits and seed ensembles into `lib/LinearModes`, which the electromagnetic module's tests then load instead of files under `scripts/`, neither package loading ParticleMesh (the LWFA cases' columns, `CrossCode.LWFA`, take their methods from an extension that loads with Wakefields). It works when every generator writes the bytes it wrote before the move and the committed cross-code records still recompute from their data.

Outcome: every generator writes the bytes it wrote before (T-1461 for `scripts/crosscode`'s 871 inputs, T-1465 for the LWFA and ionization cases' 1039), and the move found one relation, the 1D Weibel dispersion, that only a full EM run checked (now T-1463 in `LinearModes`).
