"""Step 1 - turn the raw PATRIC AMR table into a genome x antibiotic resistance matrix.

Label policy (treatment-oriented, conservative):
  Susceptible / S / Susceptible-dose dependent             -> 0 (S)
  Resistant / r / Non-susceptible / Intermediate / IS       -> 1 (non-susceptible)
Intermediate is folded into "non-susceptible" because an I result is not a safe
first-choice drug. Conflicting repeat tests: majority vote, ties -> resistant.
"""
import argparse, json
from pathlib import Path
import pandas as pd
from drug_knowledge import normalise

LABELS = {
    "susceptible": 0, "s": 0, "susceptible-dose dependent": 0,
    "resistant": 1, "r": 1, "non-susceptible": 1, "nonsusceptible": 1,
    "intermediate": 1, "is": 1,
}


def main(raw, out_dir, min_species_genomes, min_drug_genomes):
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    d = pd.read_csv(raw, sep="\t", dtype=str)
    n_raw = len(d)
    d["y"] = d.resistant_phenotype.str.strip().str.lower().map(LABELS)
    d = d.dropna(subset=["y"])
    d["antibiotic"] = d.antibiotic.map(normalise)
    d = d.dropna(subset=["antibiotic"])
    d["species"] = d.genome_name.str.split().str[:2].str.join(" ")
    d.loc[d.species == "Peptoclostridium difficile", "species"] = "Clostridioides difficile"

    # majority vote per genome/drug, ties -> resistant
    agg = d.groupby(["genome_id", "antibiotic"]).y.mean()
    agg = (agg >= 0.5).astype(int)
    species = d.groupby("genome_id").species.first()

    keep_sp = species.value_counts()
    keep_sp = keep_sp[keep_sp >= min_species_genomes].index
    mat = agg.unstack()
    mat = mat[mat.index.map(species).isin(keep_sp)]
    drug_counts = mat.notna().sum()
    mat = mat.loc[:, drug_counts[drug_counts >= min_drug_genomes].index]
    mat = mat[mat.notna().sum(axis=1) >= 2]  # need >=2 results to learn co-resistance
    mat.insert(0, "species", mat.index.map(species))
    mat.index.name = "genome_id"
    mat.to_csv(out / "resistance_matrix.csv")

    summary = {
        "raw_records": n_raw,
        "labelled_records": int(len(d)),
        "genomes": int(len(mat)),
        "species": mat.species.value_counts().to_dict(),
        "antibiotics": {c: int(mat[c].notna().sum()) for c in mat.columns[1:]},
        "resistance_rate": {c: round(float(mat[c].mean()), 3) for c in mat.columns[1:]},
        "matrix_fill": round(float(mat.iloc[:, 1:].notna().mean().mean()), 3),
    }
    (out / "data_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"{summary['genomes']} genomes x {mat.shape[1]-1} antibiotics, "
          f"{len(summary['species'])} species, fill={summary['matrix_fill']}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--raw", default="data/PATRIC_genomes_AMR.txt")
    p.add_argument("--out", default="data/processed")
    p.add_argument("--min-species-genomes", type=int, default=250)
    p.add_argument("--min-drug-genomes", type=int, default=300)
    a = p.parse_args()
    main(a.raw, a.out, a.min_species_genomes, a.min_drug_genomes)
