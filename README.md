# Forecasting antibiotic resistance to guide treatment: a PATRIC / BV-BRC ML pipeline

**Goal:** predict which antibiotics a bacterial isolate is likely resistant to from the
*partial* susceptibility pattern already known (plus species). Then turn that forecast into a
ranked, stewardship-aware list of treatment options.

> ⚠️ **Research and decision support only.** These are not clinical treatment
> recommendations. Always confirm with phenotypic AST, local antibiograms, infection site,
> patient factors, and current guidelines.

## The data

**Source:** the PATRIC `PATRIC_genomes_AMR.txt` laboratory AST table, now hosted by BV-BRC. We
used the December 2020 snapshot mirrored by
[hzi-bifo/AMR_benchmarking](https://github.com/hzi-bifo/AMR_benchmarking). The live
file is at `ftp://ftp.bvbrc.org/RELEASE_NOTES/PATRIC_genomes_AMR.txt`, and the pipeline
runs unchanged on the latest release.

| | |
|---|---|
| Raw AST records | 551,062 |
| Records with a usable S/I/R phenotype | ~357,000 |
| Genomes after filtering | **42,970** |
| Species (≥250 genomes) | 14 |
| Antibiotics (≥300 genomes) | 72 |
| Matrix fill | 10.3% (most isolates are tested against only a few drugs, which is why forecasting helps) |

Cleaning rules (`src/prepare_data.py`):
- Synonyms are merged (rifampin→rifampicin, cotrimoxazole→TMP/SMX, …) and drug-class labels are dropped.
- **Intermediate is counted as non-susceptible**, which is the conservative choice for treatment.
- Repeat tests are resolved by majority vote, and ties count as resistant.

## The model (`src/train.py`)

- **One XGBoost classifier per antibiotic** (72 in total). Each predicts P(non-susceptible) for
  its drug.
- **Inputs:** a one-hot encoding of species, plus the R/S result for every *other* antibiotic.
  Untested drugs are left missing (NaN), and XGBoost handles them natively.
- **Masking augmentation:** each training isolate is repeated twice with 10–90% of its panel
  randomly hidden. This lets the model work with full panels, sparse panels, or species alone.
- **Evaluation design:** an 80/20 split of genomes, stratified by species. The baseline is the
  **species antibiogram** (the resistance prevalence per species and drug in the training
  data), which is how empiric therapy is normally chosen.

## Treatment layer (`src/advisor.py`)

For each candidate drug for the species:
- **Lab-tested results override predictions.**
- **Predicted drugs are grouped by P(susceptible):**
  - **recommended** if P(S) ≥ 0.90
  - **possible, confirm with AST** if P(S) is 0.70–0.90
  - **avoid** if P(S) < 0.70
- **Within each group, drugs are ranked by stewardship tier** (WHO AWaRe: Access, then Watch,
  then Reserve), then by P(S). *M. tuberculosis* uses the TB first-line and second-line tiers.
- **Excluded from recommendations:** lab surrogates (e.g. methicillin, nalidixic acid) and
  veterinary-only drugs. These are still used as model inputs.
- **An MDR flag is computed:** non-susceptibility to ≥3 drug classes. For TB, MDR means
  resistance to both isoniazid and rifampicin.

## Results (held-out test isolates)

**Resistance forecast**, pooled over 64,150 isolate–drug pairs:

| Known panel | AUROC | Precision when called "safe" (P(S) ≥ 0.9) | Very-major-error rate* |
|---|---|---|---|
| All other results known | **0.973** | 98.0% | 2.5% |
| 30% of panel known | **0.920** | 97.3% | 2.1% |
| Species only | 0.810 | 96.6% | 0.8% |
| *Species antibiogram baseline* | *0.820* | | |

\*Very-major error rate: the share of truly resistant isolates that the model called safe. This
is the clinically dangerous error.

The pooled AUROC partly reflects differences between drugs. The fairer test is **within each
species–drug pair**: across 211 pairs with 30% of the panel known, the median AUROC is
**0.86** (63% of pairs score above 0.8). The antibiogram scores 0.5 here by definition, since it
gives every isolate of a species the same prediction.

![](figures/auroc_by_panel.png)

**Treatment choice.** For each test isolate, 70% of the panel was hidden, then a drug was
picked from the hidden candidates using the same rule. Across 5,801 isolates, the percentage of
picks that were truly susceptible was:
- **ML forecast: 90.8%**
- Species antibiogram: 87.4%
- Random choice: 72.5%

**80%** of the model's top picks were Access or TB first-line drugs. In the 728 isolates where the
antibiogram's pick was wrong, the model found a working drug **37%** of the time. The gains are
largest in the hard multidrug-resistant species: *Acinetobacter* +11 points, *Klebsiella* +8.

![](figures/treatment_success_by_species.png)

Per-drug and per-species metrics are in `models/metrics.json` and
`models/per_species_drug_auroc.csv`.

## Usage

```bash
pip install -r requirements.txt
bash run_all.sh                       # download → prepare → train → figures (~1 min to train)

cd src
python recommend.py --species "Klebsiella pneumoniae" \
    --known "ceftriaxone=R,ciprofloxacin=R,gentamicin=S"
python recommend.py --json ../examples/mdr_tb.json
```

The same thing in Python:

```python
from advisor import TreatmentAdvisor
adv = TreatmentAdvisor.load("models/amr_treatment_model.joblib")
adv.recommend("Escherichia coli", {"ampicillin": "R", "ceftriaxone": "R"})
adv.resistance_profile("Escherichia coli", {"ampicillin": "R", "ceftriaxone": "R"})
```

## Limitations / next steps

- **Possible optimism from clonal isolates:** PATRIC contains outbreak and study collections of
  near-identical isolates, and the random split can put clonal relatives on both sides.
  - **Next step:** a split grouped by study, BioProject or MLST type.
- **Weak spots:** some species–drug pairs are weak or rarely resistant, for example
  *P. aeruginosa* + colistin, *S. pneumoniae* + ciprofloxacin, *S. aureus* + penicillin. See the
  per-pair CSV and treat these predictions with caution.
- **Data skew:** the data reflects what PATRIC collected, which is heavy on *M. tuberculosis*
  and research collections, not your hospital's epidemiology.
  - **Next step:** recalibrate on local data.
- **Missing newer drugs:** for MDR-TB, regimen drugs such as bedaquiline and pretomanid are not
  in this snapshot.
- **Genomic features:** adding AMR genes from BV-BRC specialty genes or AMRFinder (e.g. *bla*KPC,
  *mecA*, *rpoB* mutations) as features would allow prediction straight from a genome
  sequence, before any AST result exists.
- **AWaRe tiers:** these were assigned from the WHO list by hand. Verify them against the
  current WHO list and your local formulary.
