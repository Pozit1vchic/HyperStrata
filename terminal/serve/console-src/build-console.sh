#!/bin/sh
# Explicit developer rebuild. No Node or registry access at runtime.
set -eu
cd "$(dirname "$0")"
npm ci --no-audit --no-fund
npm run check
npm run build
