"""Step 2 - train one gradient-boosted model per antibiotic that forecasts resistance
from the species + whatever other susceptibility results are known (missing = NaN),
then evaluate both the forecasts and the downstream treatment choice.

Masking augmentation: every training isolate is repeated with random subsets of its
panel hidden, so the model works with full panels, sparse panels, or species only.
"""
import argparse, json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, balanced_accuracy_score, brier_score_loss
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier
from advisor import TreatmentAdvisor, SAFE, recommendable
from drug_knowledge import TIER_RANK, tier

RNG = np.random.default_rng(42)


def mask_panel(panel: pd.DataFrame, keep_lo, keep_hi, rng) -> pd.DataFrame:
    keep = rng.uniform(keep_lo, keep_hi, size=(len(panel), 1))
    m = rng.random(panel.shape) < keep
    return panel.where(m)


def build_X(species, panel, species_list, drugs):
    X = pd.DataFrame(index=panel.index)
    for s in species_list:
        X[f"sp::{s}"] = (species.values == s).astype(np.float32)
    for d in drugs:
        X[d] = panel[d].astype(np.float32)
    return X


def metrics(y, p_r, prior_r):
    r = {"n": int(len(y)), "resistance_rate": round(float(y.mean()), 3)}
    both = y.nunique() == 2
    r["auroc"] = round(roc_auc_score(y, p_r), 4) if both else None
    r["auroc_antibiogram"] = round(roc_auc_score(y, prior_r), 4) if both else None
    r["balanced_acc"] = round(balanced_accuracy_score(y, p_r >= 0.5), 4) if both else None
    r["brier"] = round(brier_score_loss(y, p_r), 4)
    called_s = (1 - p_r) >= SAFE
    r["coverage_called_safe"] = round(float(called_s.mean()), 4)
    r["precision_called_safe"] = (round(float((y[called_s] == 0).mean()), 4)
                                  if called_s.any() else None)
    # very major error: truly resistant isolate called "safe to use"
    r["very_major_error_rate"] = (round(float(called_s[y == 1].mean()), 4)
                                  if (y == 1).any() else None)
    return r


def main(matrix_path, out_dir, n_aug, min_pair):
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    M = pd.read_csv(matrix_path, index_col="genome_id", dtype={"genome_id": str})
    species = M.pop("species")
    drugs = list(M.columns)
    species_list = sorted(species.unique())

    tr_idx, te_idx = train_test_split(M.index, test_size=0.2, random_state=42,
                                      stratify=species)
    Mtr, Mte, Str, Ste = M.loc[tr_idx], M.loc[te_idx], species[tr_idx], species[te_idx]

    # antibiogram baseline = species-level resistance prevalence in training data
    prior, candidates = {}, {}
    for s in species_list:
        sub = Mtr[Str == s]
        cnt, rate = sub.notna().sum(), sub.mean()
        candidates[s] = [d for d in drugs if cnt[d] >= min_pair and recommendable(d, s)]
        for d in drugs:
            prior[(s, d)] = float(rate[d]) if cnt[d] >= 5 else float(Mtr[d].mean())

    # augmented training panel
    aug_panels = [Mtr] + [mask_panel(Mtr, 0.1, 0.9, RNG) for _ in range(n_aug)]
    aug_species = pd.concat([Str] * (n_aug + 1))
    P_aug = pd.concat(aug_panels)
    X_aug = build_X(aug_species, P_aug, species_list, drugs)
    Y_aug = pd.concat([Mtr] * (n_aug + 1))  # labels never masked

    models = {}
    for i, d in enumerate(drugs):
        rows = Y_aug[d].notna().values
        y = Y_aug[d].values[rows].astype(int)
        if len(np.unique(y)) < 2:
            continue
        m = XGBClassifier(n_estimators=300, max_depth=5, learning_rate=0.05,
                          subsample=0.8, colsample_bytree=0.8, min_child_weight=2,
                          tree_method="hist", eval_metric="logloss", n_jobs=-1,
                          random_state=42)
        m.fit(X_aug.loc[rows, :].drop(columns=[d]), y)
        models[d] = m
        print(f"[{i+1}/{len(drugs)}] {d}: trained on {rows.sum()} rows")

    bundle = dict(models=models, drugs=drugs, species=species_list,
                  candidates=candidates, prior=prior,
                  meta=dict(train_genomes=len(tr_idx), test_genomes=len(te_idx),
                            n_aug=n_aug, safe_threshold=SAFE))
    adv = TreatmentAdvisor(bundle)

    # ---------------- evaluation ----------------
    scenarios = {
        "full_panel": Mte,                                      # all other results known
        "partial_panel_30pct": mask_panel(Mte, 0.3, 0.3, np.random.default_rng(7)),
        "species_only": Mte.where(pd.DataFrame(False, index=Mte.index, columns=drugs)),
    }
    report, per_pair_rows = {}, []
    for name, panel in scenarios.items():
        P = adv.predict_resistance(Ste, panel)
        ys, ps, pr, per_drug = [], [], [], {}
        for d in P.columns:
            known = Mte[d].notna()
            if known.sum() < 20:
                continue
            y = Mte.loc[known, d].astype(int)
            p = P.loc[known, d]
            prior_r = np.array([prior[(s, d)] for s in Ste[known]])
            per_drug[d] = metrics(y, p.values, prior_r)
            ys.append(y.values); ps.append(p.values); pr.append(prior_r)
            if name == "partial_panel_30pct":
                for s in Ste[known].unique():
                    k = (Ste[known] == s).values
                    if k.sum() >= 30 and y[k].nunique() == 2:
                        per_pair_rows.append(dict(species=s, antibiotic=d, n=int(k.sum()),
                            resistance_rate=round(float(y[k].mean()), 3),
                            auroc_model=round(roc_auc_score(y[k], p[k]), 4),
                            auroc_antibiogram=round(roc_auc_score(y[k], prior_r[k]), 4)
                            if len(np.unique(prior_r[k])) > 1 else 0.5))
        Y, PP, PR = map(np.concatenate, (ys, ps, pr))
        report[name] = {"pooled": metrics(pd.Series(Y), PP, PR), "per_drug": per_drug}
        print(name, report[name]["pooled"])

    # ---- treatment-level evaluation: does the top-ranked drug actually work? ----
    report["treatment_choice"] = evaluate_treatment(adv, Mte, Ste, prior, candidates)
    print(report["treatment_choice"]["overall"])

    joblib.dump(bundle, out / "amr_treatment_model.joblib", compress=3)
    (out / "metrics.json").write_text(json.dumps(report, indent=2))
    pd.DataFrame(per_pair_rows).sort_values(["species", "antibiotic"]).to_csv(
        out / "per_species_drug_auroc.csv", index=False)


def evaluate_treatment(adv, Mte, Ste, prior, candidates, keep=0.3):
    """Hide 70% of each test isolate's panel. Among the hidden drugs that are candidate
    therapies for that species, pick one with (a) the model and (b) the species
    antibiogram, using the same stewardship rule, and check the true lab result."""
    rng = np.random.default_rng(11)
    panel = mask_panel(Mte, keep, keep, rng)
    P = adv.predict_resistance(Ste, panel)
    res = []
    for g in Mte.index:
        s = Ste[g]
        hidden = [d for d in candidates[s]
                  if pd.notna(Mte.at[g, d]) and pd.isna(panel.at[g, d])]
        if len(hidden) < 3:
            continue
        truth = Mte.loc[g, hidden]
        if truth.min() == 1:  # pan-resistant among hidden: no correct answer exists
            continue

        def pick(score_s):
            df = pd.DataFrame({"d": hidden, "ps": score_s,
                               "t": [TIER_RANK[tier(d, s)] for d in hidden]})
            df["g"] = (df.ps < SAFE).astype(int)
            return df.sort_values(["g", "t", "ps"], ascending=[True, True, False]).d.iloc[0]

        m_pick = pick([1 - P.at[g, d] for d in hidden])
        b_pick = pick([1 - prior[(s, d)] for d in hidden])
        res.append(dict(species=s, n_hidden=len(hidden), panel_known=int(panel.loc[g].notna().sum()),
                        model_ok=int(truth[m_pick] == 0), antibiogram_ok=int(truth[b_pick] == 0),
                        random_ok=float((truth == 0).mean()),
                        model_tier=tier(m_pick, s), antibiogram_tier=tier(b_pick, s)))
    r = pd.DataFrame(res)
    overall = {"isolates": len(r),
               "model_top_choice_susceptible": round(r.model_ok.mean(), 4),
               "antibiogram_top_choice_susceptible": round(r.antibiogram_ok.mean(), 4),
               "random_choice_susceptible": round(r.random_ok.mean(), 4),
               "model_access_or_first_line_share": round(
                   r.model_tier.isin(["Access", "TB first-line"]).mean(), 4)}
    by_sp = (r.groupby("species")[["model_ok", "antibiogram_ok", "random_ok"]].mean()
              .round(4).assign(isolates=r.groupby("species").size()))
    # only isolates where the antibiogram's pick FAILED: how often does the model rescue it?
    hard = r[r.antibiogram_ok == 0]
    overall["model_success_where_antibiogram_failed"] = round(hard.model_ok.mean(), 4)
    overall["isolates_where_antibiogram_failed"] = len(hard)
    return {"overall": overall, "by_species": by_sp.to_dict(orient="index")}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--matrix", default="data/processed/resistance_matrix.csv")
    p.add_argument("--out", default="models")
    p.add_argument("--n-aug", type=int, default=2)
    p.add_argument("--min-pair", type=int, default=40,
                   help="min training isolates for a species-drug pair to be a candidate therapy")
    a = p.parse_args()
    main(a.matrix, a.out, a.n_aug, a.min_pair)
