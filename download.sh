#!/usr/bin/env bash
set -euo pipefail

usage() {
    cat <<'HELP'
用法：bash download.sh [imagenet100|imagenet-c|all]

  imagenet100  下载 ImageNet-100，并生成固定训练/开发/测试划分（默认）
  imagenet-c   下载 ImageNet-C，提取实验需要的 100 类、5 种 corruption
  all         依次准备上述两个数据集，也可写 --all

数据保存在项目的 data/ 下。下载中断后，重新执行同一命令继续。
ImageNet-100 使用短边已缩放到 160 的公开镜像；ImageNet-C 需下载数十 GB 档案。
可用 LOOP_PYTHON=/path/to/python 指定 Python。下载不需要 GPU，不启动训练。
HELP
}

if [[ $# -gt 1 ]]; then
    usage >&2
    exit 2
fi
download_target="${1:-imagenet100}"
case "$download_target" in
    -h|--help) usage; exit 0 ;;
    --all) download_target=all ;;
    imagenet100|imagenet-c|all) ;;
    *) usage >&2; exit 2 ;;
esac

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
if [[ -z "${LOOP_PYTHON:-}" ]]; then
    if [[ -x /home/fuyanlin/miniconda3/envs/neurobench/bin/python ]]; then
        LOOP_PYTHON=/home/fuyanlin/miniconda3/envs/neurobench/bin/python
    else
        LOOP_PYTHON=python3
    fi
fi
if ! command -v "$LOOP_PYTHON" >/dev/null 2>&1; then
    printf '找不到 Python：%s；请通过 LOOP_PYTHON 指定解释器。\n' "$LOOP_PYTHON" >&2
    exit 1
fi
export HF_HOME="${HF_HOME:-$PWD/.cache/huggingface}"
export PYTHONUNBUFFERED=1
printf 'Python：%s\n数据目录：%s/data\n' "$LOOP_PYTHON" "$PWD"

if [[ "$download_target" != imagenet-c ]]; then
    "$LOOP_PYTHON" - <<'PY'
import importlib.util
import shlex
import sys

packages = {"huggingface_hub": "huggingface_hub", "pyarrow": "pyarrow",
            "torch": "torch", "torchvision": "torchvision", "PIL": "Pillow", "numpy": "numpy"}
missing = [package for module, package in packages.items() if importlib.util.find_spec(module) is None]
if missing:
    print("缺少依赖，请先运行：", file=sys.stderr)
    print(shlex.join([sys.executable, "-m", "pip", "install", *missing]), file=sys.stderr)
    sys.exit(1)
PY
    "$LOOP_PYTHON" scripts/download_data.py imagenet100
    if [[ ! -f data/imagenet100/manifest.json ]]; then
        "$LOOP_PYTHON" -m loop_transformer prepare
    else
        printf '沿用已有数据划分：data/imagenet100/manifest.json\n'
    fi
    printf 'ImageNet-100 已准备好。\n'
fi

if [[ "$download_target" != imagenet100 ]]; then
    "$LOOP_PYTHON" scripts/download_data.py imagenet-c
    printf 'ImageNet-C 已准备好。\n'
fi
