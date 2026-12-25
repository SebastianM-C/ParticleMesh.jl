"""The Palaiseau case (WP-124, lib/Wakefields/cases/palaiseau-3d.toml) in FBPIC, the code of the paper's own simulations,
to tell a difference of the set-up from one of the solver.

Ran with FBPIC 0.27.1 on an A100 (driver 580) with python 3.12, numba 0.65.1, cupy 14.3.0, numpy 2.4.6 and conda-forge's CUDA 12.6
(cuda-cudart-dev and cuda-nvvm, CUDA_PATH at the environment's targets/x86_64-linux); its GPU kernels are sensitive to these.

    python fbpic_check.py <case.toml> <run dir> [ionize=0|1] [ppl=32] [length=32] [rmax=20] [z_end=156] [ppc=2x2x8] [gas=1] [cuda=1] [every=100]
                          [table=<palaiseau_gas.toml>] [start=-95] [dz=0] [gas_r=0]

The gas table, the laser and the window's margins are the case file's. `ionize=0` starts from the case's ionized
electrons, `ionize=1` from neutral hydrogen atoms that the laser ionizes (ADK), as the paper's runs do. The grid has ppl cells per
wavelength along z and half as many along r, and three azimuthal modes. For the paper's own set-up, `table` takes the whole curve
of the gas instead of the case's points, `start` is the laser's first z (um), `dz` the cell in nm instead of ppl's (the paper has 20.6)
and `gas_r` the gas column's radius (um; 0 fills the box). Writes result.json with the keys of
palaiseau.jl's that both have: the largest |E_x| on the axis (as a0) and the charge above 1.5 MeV (pC) along the
gas, and the electrons above it at the end; `cone_charge` is that above 0.1 MeV within 100 mrad in x and y, the paper's screen, and `spectrum_map`
|E_x(k_z, r)| over its largest value when the pulse passes z = 75 um, the paper's Figure 6(c). partial.json holds the series while it runs.
"""
import json, os, sys, time, tomllib
import numpy as np
from scipy.constants import c, e, m_e, epsilon_0
from scipy.signal import hilbert
from fbpic.main import Simulation
from fbpic.lpa_utils.laser import add_laser_pulse, GaussianLaser

case_path, out = sys.argv[1], sys.argv[2]
o = dict(ionize="0", ppl="32", length="32", rmax="20", z_end="156", ppc="2x2x8", gas="1", cuda="1", every="100", table="", start="-95", dz="0", gas_r="0")
keys = dict(a.split("=", 1) for a in sys.argv[3:])
assert keys.keys() <= o.keys(), f"unknown keys: {keys.keys() - o.keys()}"
o.update(keys)
os.makedirs(out, exist_ok=True)
case = tomllib.load(open(case_path, "rb"))
laser, plasma = case["laser"], case["plasma"]
lambda0 = laser["wavelength"]
k0 = 2 * np.pi / lambda0
z_of = lambda x: x / k0 - 90e-6                                     # the case's x (c/omega0) on the paper's z axis
n_c = epsilon_0 * m_e * (c * k0) ** 2 / e**2
density = float(o["gas"]) * plasma["density"] * n_c
points, values = z_of(np.array(plasma["profile"]["positions"])), np.array(plasma["profile"]["values"])
if o["table"]:                                                      # the same units: 1e20 cm^-3
    gas = tomllib.load(open(o["table"], "rb"))
    points, values = np.array(gas["z_um"]) * 1e-6, np.array(gas["density_1e20_cm3"])
profile = lambda z, r: np.interp(z, points, values)                 # the corners straight, not rounded

dz = float(o["dz"]) * 1e-9 or lambda0 / int(o["ppl"])
dr = 2 * dz
Nz, Nr = round(float(o["length"]) * lambda0 / dz), int(float(o["rmax"]) * 1e-6 / dr)
z0 = float(o["start"]) * 1e-6                                       # the pulse at the start, ahead of the gas
zmax = z0 + 40 / k0                                                 # the front is 40 c/omega0 ahead of it, as in the case
zmin = zmax - Nz * dz
nz, nr, nt = (int(n) for n in o["ppc"].split("x"))
cuda = o["cuda"] == "1"
sim = Simulation(Nz, zmax, Nr, Nr * dr, 3, dz / c, zmin=zmin, n_order=32, use_cuda=cuda, particle_shape="cubic",
                 boundaries={"z": "open", "r": "reflective"}, n_e=None, verbose_level=1)
assert not cuda or sim.use_cuda, "no GPU found"
species = dict(n=density, dens_func=profile, p_nz=nz, p_nr=nr, p_nt=nt, p_zmin=points[0], p_rmax=min(float(o["gas_r"]) * 1e-6 or np.inf, (Nr - 4) * dr))
if o["ionize"] == "1":
    electrons = sim.add_new_species(q=-e, m=m_e)
    atoms = sim.add_new_species(q=0, m=1.6735e-27, **species)
    atoms.make_ionizable("H", target_species=electrons, level_start=0)
else:
    electrons = sim.add_new_species(q=-e, m=m_e, **species)
add_laser_pulse(sim, GaussianLaser(laser["a0"], laser["waist"] / k0, laser["duration"] / (c * k0), z0, zf=z_of(laser["focus"]), lambda0=lambda0))
sim.set_moving_window(v=c)

host = lambda a: a.get() if hasattr(a, "get") else np.asarray(a)
E0 = m_e * c**2 * k0 / e
MeV = 0.51099895


def pulse():
    """The largest |E_x| at the innermost radius on theta = 0 in units of a0 at the initial frequency, its z, and the pulse's
    a0 and main frequency (in omega0) as openPMD-viewer's get_a0 has them: the envelope's peak over the spectrum's peak frequency."""
    g = sim.fld.interp
    ex = sum((1 if m == 0 else 2) * host(g[m].Er).real[:, 0] for m in range(3))
    i = np.argmax(abs(ex))
    k = 2 * np.pi * np.fft.rfftfreq(len(ex), dz)
    main = k[np.argmax(abs(np.fft.rfft(ex)))] / k0
    return abs(ex[i]) / E0, host(g[0].z)[i], (abs(hilbert(ex)).max() / E0 / main if main > 0 else 0.0), main


def spectrum_map():
    g = sim.fld.interp
    ex = sum((1 if m == 0 else 2) * host(g[m].Er).real for m in range(3))
    s, k = abs(np.fft.rfft(ex, axis=0)), 2 * np.pi * np.fft.rfftfreq(len(ex), dz) / k0
    s, k, r = s[k < 2.7, :: max(1, round(0.2e-6 / dr))], k[k < 2.7], host(g[0].r)[:: max(1, round(0.2e-6 / dr))]
    return dict(k=k.tolist(), r_um=(r * 1e6).tolist(), t_ps=float(sim.time * 1e12), amplitude=[[float(f"{x:.3g}") for x in row] for row in s / s.max()])


def momenta():
    ux, uy, uz, w = (host(a) for a in (electrons.ux, electrons.uy, electrons.uz, electrons.w))
    return ux, uy, uz, w, (np.sqrt(1 + ux**2 + uy**2 + uz**2) - 1) * MeV


def cone_charge():
    ux, uy, uz, w, energy = momenta()
    return float(w[(energy > 0.1) & (uz > 0) & (abs(ux) < 0.1 * uz) & (abs(uy) < 0.1 * uz)].sum() * e * 1e12)


def fast():
    ux, uy, uz, w, energy = momenta()
    k = (energy > 1.5) & (uz > 0)
    return dict(energy=energy[k], y=1e3 * ux[k] / uz[k], z=1e3 * uy[k] / uz[k], charge=w[k] * e * 1e12)


series = {k: [] for k in ("t", "z_um", "a", "a_viewer", "main_frequency", "fast_charge", "fast_max_MeV", "cone_charge")}
steps = int((float(o["z_end"]) * 1e-6 + 10e-6 - z0) / dz)           # 10 um for the pulse's lag behind c
every = int(o["every"])
spectrum75 = None
t0 = time.time()
for done in range(0, steps, every):
    sim.step(every, show_progress=False)
    a, z, a_viewer, main = pulse()
    assert np.isfinite(a), "the fields are not finite"
    f = fast()
    for k, v in dict(t=float(sim.time * c * k0), z_um=float(z * 1e6), a=float(a), a_viewer=float(a_viewer), main_frequency=float(main), fast_charge=float(f["charge"].sum()),
                     fast_max_MeV=float(f["energy"].max(initial=0)), cone_charge=cone_charge()).items():
        series[k].append(v)
    if spectrum75 is None and z > 75e-6:
        spectrum75 = spectrum_map()
    json.dump(dict(series=series), open(os.path.join(out, "partial.json"), "w"))
    print(f"step {done + every} of {steps}: z = {z * 1e6:.1f} um, a = {a:.3f}, above 1.5 MeV {series['fast_charge'][-1]:.3g} pC, "
          f"{1e3 * (time.time() - t0) / (done + every):.1f} ms per step", flush=True)
f = fast()
if len(f["energy"]) > 200_000:                                      # keeps the file small; the weights carry the rest
    keep = np.random.default_rng(1).choice(len(f["energy"]), 200_000, replace=False)
    f = {k: v[keep] * (len(v) / 200_000 if k == "charge" else 1) for k, v in f.items()}
spectrum = np.histogram(f["energy"], bins=np.arange(0, max(12, f["energy"].max(initial=0)) + 0.25, 0.25), weights=f["charge"] / 0.25)[0]
result = dict(code="FBPIC", options=o, steps=steps, dz_um=dz * 1e6, dr_um=dr * 1e6, Nz=Nz, Nr=Nr, series=series, spectrum_map=spectrum75, charge=float(f["charge"].sum()),
              spectrum=spectrum.tolist(), bin_MeV=0.25, fast={k: [float(f"{x:.4g}") for x in v] for k, v in f.items()})
json.dump(result, open(os.path.join(out, "result.json.tmp"), "w"))
os.replace(os.path.join(out, "result.json.tmp"), os.path.join(out, "result.json"))
