#!/usr/bin/env bash
# Recreate the minimal legacy (MMCV) environment used to dump parity fixtures.
#
# The environment lives in .venv-legacy/ (git-ignored) and is never used by eosgg itself.
# It pins the versions of the upstream toolkit: mmcv-full 1.6.0 on torch 1.12, CPU only
# (MMCV's rotated ops have CPU kernels, so no old CUDA toolkit is needed).
#
# Two binary workarounds are applied for modern Linux systems:
#   1. torch 1.12 marks libtorch_cpu.so as needing an executable stack, which recent glibc
#      refuses to load; the flag is cleared with patchelf.
#   2. The mmcv-full 1.6.0 CPU wheel declares libssl.so.1.1 / libcrypto.so.1.1 as
#      dependencies without using a single OpenSSL symbol; the spurious entries are removed.
#
# Usage: bash scripts/legacy/setup_env.sh
set -euo pipefail

cd "$(dirname "$0")/../.."
VENV=.venv-legacy

uv venv --python 3.10 "$VENV"
uv pip install --python "$VENV" "torch==1.12.1" "torchvision==0.13.1" \
    --index-url https://download.pytorch.org/whl/cpu
uv pip install --python "$VENV" "numpy<2" "setuptools<70" opencv-python-headless typer patchelf
uv pip install --python "$VENV" "mmcv-full==1.6.0" \
    -f https://download.openmmlab.com/mmcv/dist/cpu/torch1.12/index.html
# Imported by the vendored mmdet / mmrotate packages (legacy/mmdetection_RS, legacy/mmrote_RS),
# which dump_detector_fixtures.py puts on PYTHONPATH to build the reference detector parts.
uv pip install --python "$VENV" "scipy==1.15.3" "terminaltables==3.1.10" "six==1.17.0" \
    "pycocotools==2.0.11" "matplotlib==3.10.9" "e2cnn==0.2.3"
# Imported by the legacy relation head (yacs config, k-means in RPCM, shapely in PPG), which
# dump_relation_fixtures.py runs to build the reference scene graph outputs.
uv pip install --python "$VENV" "yacs==0.1.8" "scikit-learn==1.5.2" "shapely==2.0.6" \
    "tqdm==4.67.1" "h5py==3.12.1"

SITE="$VENV/lib/python3.10/site-packages"
PATCHELF="$VENV/bin/patchelf"

# Workaround 1: clear executable-stack flags.
find "$SITE" -name "*.so*" -print0 | while IFS= read -r -d '' lib; do
    if readelf -lW "$lib" 2>/dev/null | grep -q "GNU_STACK.*RWE"; then
        "$PATCHELF" --clear-execstack "$lib"
        echo "cleared exec stack: ${lib#"$SITE"/}"
    fi
done

# Workaround 2: drop the unused OpenSSL 1.1 dependencies of the MMCV extension.
EXT=$(ls "$SITE"/mmcv/_ext*.so)
if nm -D --undefined-only "$EXT" | grep -qiE " (SSL_|EVP_|CRYPTO_|ERR_|OPENSSL_|BIO_|RAND_|X509)"; then
    echo "mmcv extension uses OpenSSL symbols; refusing to remove the dependency" >&2
    exit 1
fi
"$PATCHELF" --remove-needed libssl.so.1.1 --remove-needed libcrypto.so.1.1 "$EXT"

"$VENV/bin/python" -c "import mmcv, torch; from mmcv.ops import box_iou_rotated; \
print('legacy env ready: torch', torch.__version__, 'mmcv', mmcv.__version__)"
