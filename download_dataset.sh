#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "$0")"
dataset=thisisn0mad/avito-nlp-bert
output=kaggle-simulation/kaggle/input/datasets/$dataset

staging=$(mktemp -d)
trap 'rm -rf -- "$staging"' EXIT

# shortcut: Kaggle CLI 2.2.5 omits six; drop --with six when its package declares it.
uvx --with six kaggle@2.2.5 datasets download "$dataset" --path "$staging" --unzip
mkdir -p -- "$output"
cp -a --remove-destination -- "$staging/." "$output/"
printf 'Downloaded dataset to %s/%s\n' "$PWD" "$output"
