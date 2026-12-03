"""Step 3 - get treatment options for an isolate from its (partial) resistance pattern.

Examples
  python recommend.py --species "Klebsiella pneumoniae" \
      --known "ceftriaxone=R,ciprofloxacin=R,gentamicin=S"
  python recommend.py --json isolate.json      # {"species": ..., "known": {drug: "R"/"S"/"I"}}
"""
import argparse, json
from pathlib import Path
import pandas as pd
from advisor import TreatmentAdvisor

DEFAULT_MODEL = Path(__file__).resolve().parent.parent / "models" / "amr_treatment_model.joblib"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=str(DEFAULT_MODEL))
    p.add_argument("--species")
    p.add_argument("--known", default="", help='comma list like "ampicillin=R,gentamicin=S"')
    p.add_argument("--json", help="JSON file with species + known")
    p.add_argument("--top", type=int, default=15)
    a = p.parse_args()

    if a.json:
        spec = json.loads(Path(a.json).read_text())
        species, known = spec["species"], spec.get("known", {})
    else:
        species = a.species
        known = dict(kv.split("=") for kv in a.known.split(",") if "=" in kv)

    adv = TreatmentAdvisor.load(a.model)
    rec = adv.recommend(species, known)
    prof = adv.resistance_profile(species, known)
    pd.set_option("display.width", 160)
    print(f"\nIsolate: {species}   known results: {known or 'none'}")
    print(f"Resistant classes (tested or predicted): {prof['n_classes_non_susceptible']}"
          f"  -> likely MDR: {prof['likely_MDR']}")
    if rec.attrs.get("ignored_inputs"):
        print("Ignored (not in model):", rec.attrs["ignored_inputs"])
    print(rec.head(a.top).to_string())
    print("\nDecision support only - confirm with phenotypic AST and local guidelines.")


if __name__ == "__main__":
    main()
