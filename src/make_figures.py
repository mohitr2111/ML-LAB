"""Step 4 - figures for the report (reads models/metrics.json)."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
BLUE, GRAY, TEXT, MUTED = "#257de0", "#b4b4b4", "#1f1f1f", "#6b6b6b"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                     "axes.edgecolor": "#d0d0d0", "axes.labelcolor": TEXT,
                     "xtick.color": MUTED, "ytick.color": TEXT})

m = json.loads((ROOT / "models/metrics.json").read_text())
(ROOT / "figures").mkdir(exist_ok=True)

# Fig 1: treatment success by species
df = pd.DataFrame(m["treatment_choice"]["by_species"]).T
df["gain"] = df.model_ok - df.antibiogram_ok
df = df.sort_values("gain")
fig, ax = plt.subplots(figsize=(8, 6.2))
y = range(len(df)); h = 0.38
ax.barh([i + h / 2 for i in y], df.antibiogram_ok * 100, h - 0.04, color=GRAY,
        label="Species antibiogram (empiric baseline)")
ax.barh([i - h / 2 for i in y], df.model_ok * 100, h - 0.04, color=BLUE,
        label="ML forecast from partial resistance pattern")
ax.set_yticks(list(y))
ax.set_yticklabels([f"{s}  (n={int(n)})" for s, n in zip(df.index, df.isolates)])
for i, (mo, g) in enumerate(zip(df.model_ok, df.gain)):
    if abs(g) >= 0.02:
        ax.text(mo * 100 + 0.8, i - h / 2, f"{g*100:+.0f} pts", va="center",
                fontsize=8.5, color=TEXT)
ax.set_xlim(40, 105); ax.set_xlabel("Top-ranked drug was truly susceptible (%)")
ax.grid(axis="x", color="#ececec"); ax.set_axisbelow(True)
for s in ("top", "right"): ax.spines[s].set_visible(False)
ax.set_title("Top-ranked drug: ML forecast vs empiric antibiogram\n(held-out isolates, 70% of AST panel hidden)",
             loc="left", color=TEXT, fontsize=11, pad=34)
ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=1, frameon=False, fontsize=8.5)
fig.tight_layout(); fig.savefig(ROOT / "figures/treatment_success_by_species.png", dpi=160)

# Fig 2: forecast AUROC by panel completeness
sc = ["species_only", "partial_panel_30pct", "full_panel"]
lab = ["Species only", "30% of panel known", "All other results known"]
vals = [m[s]["pooled"]["auroc"] for s in sc]
fig, ax = plt.subplots(figsize=(6.4, 3.2))
ax.barh(lab, vals, color=BLUE, height=0.55)
ax.axvline(m["full_panel"]["pooled"]["auroc_antibiogram"], color=MUTED, lw=1.2, ls="--")
ax.text(m["full_panel"]["pooled"]["auroc_antibiogram"] + 0.004, -0.48, "species antibiogram baseline",
        ha="left", fontsize=8.5, color=MUTED)
for i, v in enumerate(vals):
    ax.text(v - 0.006, i, f"{v:.3f}", va="center", ha="right", fontsize=9, color="white", weight="bold")
ax.set_xlim(0.7, 1.0); ax.set_ylim(-0.65, 2.45); ax.set_xlabel("Pooled AUROC, held-out isolates")
for s in ("top", "right"): ax.spines[s].set_visible(False)
ax.set_title("More known results → sharper resistance forecast", loc="left", fontsize=11)
fig.tight_layout(); fig.savefig(ROOT / "figures/auroc_by_panel.png", dpi=160)
print("figures written")
