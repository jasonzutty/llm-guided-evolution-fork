#!/bin/bash
set -eu
cd "$(dirname "$0")"
mkdir -p data
kaggle competitions download -c titanic -p data -f train.csv
