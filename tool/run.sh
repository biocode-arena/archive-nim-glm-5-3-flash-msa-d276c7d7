#!/bin/sh
# Cairn aligner entry point: run.sh <in.fasta> <out.afa> <threads>
set -e
DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
THREADS="${3:-1}"
OMP_NUM_THREADS="$THREADS"
OPENBLAS_NUM_THREADS="$THREADS"
MKL_NUM_THREADS="$THREADS"
NUMEXPR_NUM_THREADS="$THREADS"
export OMP_NUM_THREADS OPENBLAS_NUM_THREADS MKL_NUM_THREADS NUMEXPR_NUM_THREADS
exec python3 "$DIR/cairn.py" "$1" "$2" "$THREADS"
