#!/usr/bin/env bash
# End-to-end pipeline: download PATRIC AMR table -> clean -> train/evaluate -> figures
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p data
if [ ! -f data/PATRIC_genomes_AMR.txt ]; then
  # Latest release: ftp://ftp.bvbrc.org/RELEASE_NOTES/PATRIC_genomes_AMR.txt
  curl -L -o data/PATRIC_genomes_AMR.txt \
    https://raw.githubusercontent.com/hzi-bifo/AMR_benchmarking/main/data/PATRIC/PATRIC_genomes_AMR.txt
fi
cd src
python prepare_data.py --raw ../data/PATRIC_genomes_AMR.txt --out ../data/processed
python train.py --matrix ../data/processed/resistance_matrix.csv --out ../models
python make_figures.py
python recommend.py --json ../examples/esbl_ecoli.json
