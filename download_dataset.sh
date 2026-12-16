#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "$0")"
dataset=thisisn0mad/avito-nlp-bert
output=dataset

staging=$(mktemp -d)
trap 'rm -rf -- "$staging"' EXIT

# shortcut: Kaggle CLI 2.2.5 omits six; drop --with six when its package declares it.
uvx --with six kaggle@2.2.5 datasets download "$dataset" --path "$staging" --unzip
files=("$staging"/{train,val,test}.csv)
for file in "${files[@]}"; do
    if [[ ! -f "$file" ]]; then
        printf 'Dataset is missing %s\n' "${file##*/}" >&2
        exit 1
    fi
done
mkdir -p -- "$output"
cp --remove-destination -- "${files[@]}" "$output/"
printf 'Downloaded dataset to %s/%s\n' "$PWD" "$output"
