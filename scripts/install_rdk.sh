#!/usr/bin/env bash
# Offline install of the ddc runtime on an RDK S100P or X5 (Ubuntu 22.04, Python 3.10, aarch64).
#   bash scripts/install_rdk.sh        # after copying the repo including vendor/ to the board
#
# Needs only python3.10: pip runs from the vendored wheel and packages go into .rdk-site/ with
# --target, so neither python3-venv, system pip nor setuptools are required (none of them are on a
# stock jammy image). Writes scripts/env.sh. Verified on an arm64 Ubuntu 22.04 VM with no network.
set -euo pipefail
cd "$(dirname "$0")/.."
REPO=$PWD
SITE=$REPO/.rdk-site
W=$REPO/vendor/wheels-aarch64-cp310

python3 -c 'import sys; assert sys.version_info[:2] == (3, 10), sys.version' \
  || { echo "need python3.10 (wheels are cp310)"; exit 1; }
[ "$(uname -m)" = aarch64 ] || { echo "wheels are aarch64; this is $(uname -m)"; exit 1; }

pip_() { python3 "$(ls "$W"/pip-*.whl)/pip" "$@"; }  # a pip wheel runs as a zipapp
pip_ install --no-index --find-links "$W" --target "$SITE" --upgrade \
  numpy scipy opencv-python-headless python-can typing_extensions pyagxarm websockets
# pyorbbecsdk2 metadata pulls open3d/dash/pygame that the SDK does not need: install without deps.
pip_ install --no-index --no-deps --target "$SITE" --upgrade "$W"/pyorbbecsdk2-*.whl

cat > scripts/env.sh <<ENV
# source scripts/env.sh  — puts the ddc runtime on PYTHONPATH (no venv). DDC_* overrides go below.
export PYTHONPATH="$REPO/src:$SITE\${PYTHONPATH:+:\$PYTHONPATH}"
ENV

if [ "$(id -u)" = 0 ] || sudo -n true 2>/dev/null; then
  sudo sh vendor/pyorbbecsdk/scripts/env_setup/install_udev_rules.sh || echo "WARN: udev rules not installed"
else
  echo "NOTE: once, for camera access: sudo sh vendor/pyorbbecsdk/scripts/env_setup/install_udev_rules.sh"
fi
for pkg in ethtool can-utils; do
  dpkg -s "$pkg" >/dev/null 2>&1 || echo "NOTE: can_activate.sh needs '$pkg' (sudo apt install $pkg)"
done

. scripts/env.sh
python3 -m ddc.selfcheck --only imports
echo "done. next: source scripts/env.sh && python3 -m ddc.selfcheck"
