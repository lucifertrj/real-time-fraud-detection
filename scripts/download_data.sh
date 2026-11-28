#!/usr/bin/env bash
set -euo pipefail

mkdir -p data
URL="https://huggingface.co/datasets/David-Egea/Creditcard-fraud-detection/resolve/main/creditcard.csv"

if [ -f data/creditcard.csv ]; then
  echo "data/creditcard.csv already present"
  exit 0
fi

echo "downloading creditcard.csv (~150 MB) ..."
curl -L -o data/creditcard.csv "$URL"
echo "rows: $(wc -l < data/creditcard.csv)"
