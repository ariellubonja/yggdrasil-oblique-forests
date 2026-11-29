#!/usr/bin/env bash
# Download the wide-and-tall dataset candidates (F >= 100, rows >= 100k) for a metadata check.
# Usage: download_wide_tall_candidates.sh <raw_root> <name>...   (no names = all). Idempotent via .done markers.
set -uo pipefail
ROOT=${1:?raw_root}; shift
KAGGLE=${KAGGLE:-kaggle}
FTP=ftp://largescale.ml.tu-berlin.de/largescale
UCI=https://archive.ics.uci.edu/static/public

ALL=(maps_routing delivery_eta cooking_time tabred_weather amex bosch springleaf lending_club mslr30k istella
     top_tagging kitsune nbaiot crop_mapping pascal_fd pascal_ocr pascal_alpha pascal_beta pascal_gamma
     pascal_delta pascal_zeta pascal_dna mnist8m
     openml_46858 openml_40517 openml_42705 openml_43121 openml_41991 openml_45916 openml_23513
     openml_42571 openml_46805 openml_46856 openml_6331 openml_41039 openml_45672 openml_45668)

get() { curl -fsSL --retry 5 --retry-delay 30 -C - -o "$2" "$1"; }
kds() { $KAGGLE datasets download "$1" -p . --unzip "${@:2}"; }
kcomp() { $KAGGLE competitions download "$1" -p . "${@:2}"; }
pascal() { for f in train.dat train.lab; do get "$FTP/$1/$1_$f.bz2" "$1_$f.bz2" || return 1; done; }

fetch() {
  case "$1" in
    maps_routing)   kds pcovkrd84mejm/maps-routing ;;
    delivery_eta)   kds pcovkrd84mejm/delivery-eta ;;
    cooking_time)   kds pcovkrd84mejm/cooking-time ;;
    tabred_weather) kds pcovkrd84mejm/tabred-weather ;;
    amex)           kcomp amex-default-prediction -f train_data.csv && kcomp amex-default-prediction -f train_labels.csv \
                      && unzip -q -o train_data.csv.zip && rm train_data.csv.zip ;;
    bosch)          for f in train_numeric train_categorical train_date; do kcomp bosch-production-line-performance -f $f.csv.zip || return 1; done ;;
    springleaf)     kcomp springleaf-marketing-response -f train.csv.zip ;;
    lending_club)   kds wordsforthewise/lending-club -f accepted_2007_to_2018Q4.csv.gz ;;
    mslr30k)        for f in train vali test; do kds engkhaledmo/mslr-30k -f Fold1/$f.txt || return 1; done ;;
    istella)        get http://library.istella.it/dataset/istella-letor.tar.gz istella-letor.tar.gz && tar xzf istella-letor.tar.gz ;;
    top_tagging)    for f in train val test; do get "https://zenodo.org/records/2603256/files/$f.h5?download=1" $f.h5 || return 1; done ;;
    kitsune)        kds ymirsky/network-attack-dataset-kitsune ;;  # author's mirror; UCI is ~250 kB/s, no resume
    nbaiot)         get "$UCI/442/detection+of+iot+botnet+attacks+n+baiot.zip" nbaiot.zip && unzip -q -o nbaiot.zip \
                      && for r in */*_attacks.rar; do unar -q -f -D -o "${r%.rar}" "$r" || return 1; done ;;
    crop_mapping)   get "$UCI/525/crop+mapping+using+fused+optical+radar+data+set.zip" crop.zip && unzip -q -o crop.zip ;;
    pascal_*)       pascal "${1#pascal_}" ;;
    mnist8m)        get https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/multiclass/mnist8m.bz2 mnist8m.bz2 ;;
    openml_*)       id=${1#openml_}; get "https://data.openml.org/datasets/$(printf %04d $((id/10000)))/$id/dataset_$id.pq" dataset_$id.pq ;;
    *) echo "unknown dataset $1"; return 2 ;;
  esac
}

[ $# -eq 0 ] && set -- "${ALL[@]}"
for n in "$@"; do
  d="$ROOT/$n"; mkdir -p "$d"
  [ -f "$d/.done" ] && { echo "SKIP $n (done)"; continue; }
  printf "\n"; echo "START $n $(date -u +%FT%TZ)"
  if (cd "$d" && fetch "$n"); then touch "$d/.done"; printf "\nOK %s %s %s\n" "$n" "$(date -u +%FT%TZ)" "$(du -sh "$d" | cut -f1)"
  else printf "\nFAIL %s %s\n" "$n" "$(date -u +%FT%TZ)"; fi
done
