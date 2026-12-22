"""Sweep: nutrient supply x food web x landscape connectivity x random start. Writes one .npz per run to data/runs/."""
import sys, pathlib, itertools, time
import numpy as np
from multiprocessing import Pool
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import atn_model as am

S_LEVELS = 10.0 ** np.array([-0.8, 0.0, 0.8, 1.4, 2.0])   # within the paper's range 10^-0.8 .. 10^2
WEB_SEEDS = [1, 2]
LANDSCAPES = {"sparse": 1.0, "dense": 0.4}                # side of the square holding the patches
N_PATCH, LAND_SEED = 5, 3
START_SEEDS = [11, 12, 13, 14]
OUT = ROOT / "data" / "runs"


def features(web, rec):
    """Summaries used to define islands: which species persist where, oscillation, synchrony."""
    alive = rec[:, :, -50:].mean(2) > 1e-6                         # (S, P) over the last ~1,700 h
    animal = rec[~web["plant"]].sum(0)                              # total animal biomass per patch (P, t)
    cv = animal.std(1) / np.maximum(animal.mean(1), 1e-30)
    osc = cv > 0.01
    if osc.sum() >= 2:
        c = np.corrcoef(animal[osc])
        sync = float(c[np.triu_indices_from(c, 1)].mean())
    else:
        sync = np.nan
    return alive, animal, cv, sync


def run_one(job):
    S_sup, wseed, lname, sseed = job
    tag = f"S{S_sup:.3g}_web{wseed}_{lname}_start{sseed}"
    f = OUT / f"{tag}.npz"
    if f.exists():
        return tag, "cached"
    web = am.make_web(wseed)
    _, d = am.make_landscape(LAND_SEED, N_PATCH, LANDSCAPES[lname])
    t0 = time.time()
    y, rec = am.simulate(web, d, S_sup, am.random_y0(web, N_PATCH, S_sup, sseed))
    alive, animal, cv, sync = features(web, rec)
    np.savez_compressed(f, S=S_sup, web=wseed, landscape=lname, start=sseed, y_final=y,
                        alive=alive, animal_biomass=animal.astype(np.float32), cv=cv, sync=sync)
    return tag, f"{time.time() - t0:.0f} s"


if __name__ == "__main__":
    jobs = list(itertools.product(S_LEVELS, WEB_SEEDS, LANDSCAPES, START_SEEDS))
    with Pool(2) as pool:
        for tag, msg in pool.imap_unordered(run_one, jobs):
            print(tag, msg, flush=True)
