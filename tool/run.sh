#!/usr/bin/env bash
# usage: run.sh <msa.fasta> <out.nwk> <threads>
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ ! -x "$here/bin/phylo" ]; then bash "$here/build.sh" >&2; fi
exec "$here/bin/phylo" "$1" "$2" "${3:-1}"
