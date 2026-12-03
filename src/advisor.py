"""Treatment advisor: resistance forecast -> ranked treatment options.

Ranking policy (stewardship-aware):
  1. Drugs measured Susceptible in the lab come first (ground truth beats prediction).
  2. Predicted drugs are grouped by confidence:
        P(S) >= SAFE      -> "recommended"
        CONFIRM <= P(S) < SAFE -> "possible - confirm with AST"
        P(S) < CONFIRM    -> "avoid"
  3. Within a group: narrower-stewardship tier first (Access < Watch < Reserve),
     then higher P(susceptible).
"""
from __future__ import annotations
import joblib
import numpy as np
import pandas as pd
from drug_knowledge import NOT_RECOMMENDABLE, TIER_RANK, normalise, tier

SAFE, CONFIRM = 0.90, 0.70


class TreatmentAdvisor:
    def __init__(self, bundle: dict):
        self.b = bundle
        self.models = bundle["models"]
        self.drugs = bundle["drugs"]
        self.species_list = bundle["species"]
        self.candidates = bundle["candidates"]  # species -> [drug]
        self.prior = bundle["prior"]            # (species, drug) -> P(R) antibiogram

    @classmethod
    def load(cls, path):
        return cls(joblib.load(path))

    # ---------- features ----------
    def feature_frame(self, species: pd.Series, panel: pd.DataFrame) -> pd.DataFrame:
        X = pd.DataFrame(index=panel.index)
        for s in self.species_list:
            X[f"sp::{s}"] = (species.values == s).astype(np.float32)
        for d in self.drugs:
            X[d] = panel[d].astype(np.float32) if d in panel else np.nan
        return X

    def predict_resistance(self, species: pd.Series, panel: pd.DataFrame,
                           drugs: list[str] | None = None) -> pd.DataFrame:
        """P(non-susceptible) for each genome x drug, from the *other* known results."""
        X = self.feature_frame(species, panel)
        out = {}
        for d in drugs or self.drugs:
            m = self.models.get(d)
            if m is None:
                continue
            out[d] = m.predict_proba(X.drop(columns=[d]))[:, 1]
        return pd.DataFrame(out, index=panel.index)

    # ---------- single-isolate API ----------
    def recommend(self, species: str, known: dict[str, str | int]) -> pd.DataFrame:
        if species not in self.species_list:
            raise ValueError(f"Unsupported species '{species}'. Options: {self.species_list}")
        panel = {}
        for k, v in known.items():
            d = normalise(k)
            v = str(v).strip().upper()[:1]
            panel[d] = 1 if v in ("R", "I", "1", "N") else 0
        unknown_drugs = [d for d in panel if d not in self.drugs]
        df = pd.DataFrame([panel]).reindex(columns=self.drugs)
        p_r = self.predict_resistance(pd.Series([species]), df).iloc[0]

        rows = []
        for d in self.candidates[species]:
            t = tier(d, species)
            if d in panel:
                ps, src = 1.0 - panel[d], "lab result"
            else:
                ps, src = 1.0 - float(p_r[d]), "predicted"
            prior_s = 1.0 - self.prior[(species, d)]
            if src == "lab result":
                rec = "recommended (tested S)" if ps == 1 else "avoid (tested R/I)"
            elif ps >= SAFE:
                rec = "recommended"
            elif ps >= CONFIRM:
                rec = "possible - confirm with AST"
            else:
                rec = "avoid"
            rows.append(dict(antibiotic=d, p_susceptible=round(ps, 3), source=src,
                             species_baseline_p_s=round(prior_s, 3), tier=t,
                             recommendation=rec))
        out = pd.DataFrame(rows)
        grp = out.recommendation.map(lambda r: 0 if r.startswith("recommended") else
                                     1 if r.startswith("possible") else 2)
        out = (out.assign(_g=grp, _t=out.tier.map(TIER_RANK), _lab=(out.source != "lab result"))
                  .sort_values(["_g", "_lab", "_t", "p_susceptible"],
                               ascending=[True, True, True, False])
                  .drop(columns=["_g", "_t", "_lab"]).reset_index(drop=True))
        out.index += 1
        if unknown_drugs:
            out.attrs["ignored_inputs"] = unknown_drugs
        return out

    def resistance_profile(self, species: str, known: dict) -> dict:
        """MDR call (Magiorakos 2012-style, simplified): non-susceptible to >=3 classes."""
        rec = self.recommend(species, known)
        non_s = set(rec[rec.p_susceptible < 0.5].antibiotic)
        classes = {DRUG_CLASS.get(d, d) for d in non_s}
        if species == "Mycobacterium tuberculosis":  # WHO: MDR-TB = INH + RIF resistant
            mdr = {"isoniazid", "rifampicin"} <= non_s
        else:
            mdr = len(classes) >= 3
        return {"non_susceptible_predicted_or_tested": sorted(non_s),
                "n_classes_non_susceptible": len(classes),
                "likely_MDR": mdr}


DRUG_CLASS = {
    **dict.fromkeys(["amikacin", "gentamicin", "tobramycin", "kanamycin", "streptomycin",
                     "netilmicin", "spectinomycin"], "aminoglycoside"),
    **dict.fromkeys(["ciprofloxacin", "levofloxacin", "moxifloxacin", "ofloxacin",
                     "norfloxacin", "nalidixic acid"], "quinolone"),
    **dict.fromkeys(["meropenem", "imipenem", "ertapenem", "doripenem"], "carbapenem"),
    **dict.fromkeys(["ceftriaxone", "cefotaxime", "ceftazidime", "cefepime", "cefixime",
                     "cefpirome", "ceftiofur"], "3rd/4th-gen cephalosporin"),
    **dict.fromkeys(["cefazolin", "cephalothin", "cefuroxime", "cefoxitin", "cefotetan"],
                    "1st/2nd-gen cephalosporin"),
    **dict.fromkeys(["ampicillin", "amoxicillin", "penicillin", "piperacillin"], "penicillin"),
    **dict.fromkeys(["amoxicillin/clavulanic acid", "ampicillin/sulbactam",
                     "piperacillin/tazobactam", "ticarcillin/clavulanic acid"],
                    "penicillin + BL inhibitor"),
    **dict.fromkeys(["tetracycline", "doxycycline", "minocycline"], "tetracycline"),
    **dict.fromkeys(["azithromycin", "erythromycin", "clarithromycin"], "macrolide"),
    **dict.fromkeys(["trimethoprim", "trimethoprim/sulfamethoxazole", "sulfonamides"],
                    "folate pathway inhibitor"),
    **dict.fromkeys(["colistin", "polymyxin b"], "polymyxin"),
    **dict.fromkeys(["chloramphenicol", "florfenicol"], "phenicol"),
    **dict.fromkeys(["vancomycin", "teicoplanin"], "glycopeptide"),
}


def recommendable(drug: str, species: str) -> bool:
    if drug in NOT_RECOMMENDABLE:
        return False
    # TB: only drugs that belong to TB regimens (amoxicillin/ciprofloxacin etc. are
    # tested in some PATRIC studies but are not TB therapy)
    if species == "Mycobacterium tuberculosis" and tier(drug, species) == "Unclassified":
        return False
    return True
