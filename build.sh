#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
git submodule update --init --recursive
"${HUGO:-hugo}" --source blog --destination "$(pwd)" --minify
touch .nojekyll
