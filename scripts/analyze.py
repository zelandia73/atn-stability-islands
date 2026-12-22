"""Classify every finished run into an 'island' and draw the island figure.

Island = regional set of persisting species + whether biomass oscillates + whether patches move together.
Reads data/runs/*.npz; writes results/atn_islands.csv and figures/fig1_atn_islands.png.
"""
import pathlib, glob
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
ROOT = pathlib.Path(__file__).resolve().parents[1]

rows = []
for f in sorted(glob.glob(str(ROOT / "data" / "runs" / "*.npz"))):
    z = np.load(f, allow_pickle=True)
    al = z["alive"]; reg = al.any(1)
    osc = bool((z["cv"] > 0.01).any())
    s = float(z["sync"])
    dyn = "steady" if not osc else ("in sync" if s > 0.5 else ("anti-phase" if s < -0.3 else "out of sync"))
    rows.append(dict(S=round(float(z["S"]), 3), web=int(z["web"]), landscape=str(z["landscape"]), start=int(z["start"]),
                     plants_regional=int(reg[:10].sum()), animals_regional=int(reg[10:].sum()),
                     species_per_patch=round(float(al.sum(0).mean()), 1), max_cv=round(float(z["cv"].max()), 3),
                     mean_patch_corr=round(s, 2) if np.isfinite(s) else np.nan, dynamics=dyn,
                     species_set="".join("1" if v else "0" for v in reg)))
df = pd.DataFrame(rows)
df["island"] = 0
for w, g in df.groupby("web"):
    df.loc[g.index, "island"] = pd.factorize(g["species_set"] + "|" + g["dynamics"])[0] + 1
df.to_csv(ROOT / "results" / "atn_islands.csv", index=False)

# Methods:
# 1. ATN meta-food-web (10 plants, 30 animals, 5 patches) after Ryser et al. 2021, integrated 30,000 h from random starts.
# 2. Runs finished: nutrient supply S = 0.16 and 1, two random food webs, sparse (1x1) and dense (0.4x0.4) landscapes, 4 starts each (32 runs).
# 3. A species counts as persisting where its mean biomass over the last ~1,700 h exceeds 1e-6.
# 4. Panel a: share of the 4 starts in which each species persists somewhere in the landscape (one row per setting).
# 5. Panel b: number of animal species persisting in the landscape, one dot per start; marker shape = dynamics class.
plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "legend.fontsize": 7, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 400,
                     "savefig.bbox": "tight", "axes.titlelocation": "left"})
fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.6), gridspec_kw=dict(width_ratios=[1.9, 1], wspace=0.45))
labels, mat = [], []
for (w, l, s), g in df.groupby(["web", "landscape", "S"]):
    mat.append(np.mean([[c == "1" for c in k] for k in g["species_set"]], axis=0))
    labels.append(f"web {w}, {l}, S = {s:g}")
a.imshow(np.array(mat), aspect="auto", cmap="Greens", vmin=0, vmax=1.3, interpolation="nearest")
a.axvline(9.5, color="0.3", lw=0.8)
for yy in np.arange(0.5, len(labels) - 1, 1):
    a.axhline(yy, color="white", lw=0.6)
a.set_yticks(range(len(labels))); a.set_yticklabels(labels)
a.set_xticks([4.5, 24.5]); a.set_xticklabels(["10 plants", "30 animals (small to large)"])
a.tick_params(axis="x", length=0)
a.set_title("Which species persist (green = share of 4 starts)")
a.text(-0.43, 1.04, "a", transform=a.transAxes, fontweight="bold", fontsize=10)
mk = {"steady": "o", "in sync": "s", "out of sync": "^", "anti-phase": "v"}
col = {"sparse": "#1f5fa8", "dense": "#b8650a"}
xs = {(1, 0.158): 0, (1, 1.0): 1, (2, 0.158): 2.6, (2, 1.0): 3.6}
for _, r in df.iterrows():
    x = xs[(r.web, r.S)] + (-0.17 if r.landscape == "sparse" else 0.17) + (r.start - 12.5) * 0.04
    b.scatter(x, r.animals_regional, marker=mk[r.dynamics], color=col[r.landscape], s=22, edgecolor="white", linewidth=0.4)
b.set_xticks(list(xs.values())); b.set_xticklabels(["S 0.16", "S 1", "S 0.16", "S 1"])
b.text(0.5, -0.17, "web 1", transform=b.get_xaxis_transform(), ha="center", fontsize=8)
b.text(3.1, -0.17, "web 2", transform=b.get_xaxis_transform(), ha="center", fontsize=8)
b.set_ylabel("Animal species persisting (of 30)"); b.set_ylim(0, 15); b.margins(x=0.08)
b.set_title("Connectivity shifts animal richness")
b.text(-0.32, 1.04, "b", transform=b.transAxes, fontweight="bold", fontsize=10)
h = [Line2D([], [], marker="o", ls="", color=col[k], label=k) for k in col] + \
    [Line2D([], [], marker=mk[k], ls="", color="0.4", label=k) for k in mk if k in set(df.dynamics)]
b.legend(handles=h, loc="upper center", bbox_to_anchor=(0.45, -0.25), frameon=False, ncol=3, handletextpad=0.2, columnspacing=0.6)
fig.savefig(ROOT / "figures" / "fig1_atn_islands.png")
plt.close(fig)
print(df.groupby(["web", "landscape", "S"]).agg(animals=("animals_regional", "mean"), islands=("island", "nunique"),
                                                 dynamics=("dynamics", lambda s: "/".join(sorted(set(s))))).to_string())
