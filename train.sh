#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

arguments=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --with-imagenet-c|--dry-run|--benchmark-only) arguments+=("$1"); shift ;;
        --config|--gpus)
            if [[ $# -lt 2 ]]; then
                printf '%s 缺少参数。\n' "$1" >&2
                exit 2
            fi
            arguments+=("$1" "$2"); shift 2 ;;
        -h|--help)
            cat <<'HELP'
用法：bash train.sh [--gpus 0,1,2,3] [--config FILE] [--with-imagenet-c]
                   [--dry-run] [--benchmark-only]

默认使用 configs/pilot_bs512.json：所有模型 batch=512，四张 GPU 各跑独立实验。
空出的 GPU 自动领取下一个任务，总计 18 个实验；每个实验只使用一张 GPU。
启动时每卡先比较 batch=128/512 的短程吞吐量，并验证 K=12 评估显存。
--gpus             指定 GPU 编号；默认 CUDA_VISIBLE_DEVICES 或 0,1,2,3
--config           指定统一实验配置，修改 batch 时应同时修改输出目录
--with-imagenet-c  同时评估已下载的 ImageNet-C
--dry-run          只打印任务清单，不需要 GPU
--benchmark-only   只运行各卡测速和显存检查，不启动正式训练

同配置可从完整 epoch 续训；全部任务结束后自动汇总。
默认结果：runs/pilot_bs512/；单任务日志：runs/pilot_bs512/logs/。
调度日志：reports/pilot_parallel.log。LOOP_PYTHON 可指定 Python。
Ctrl+C 会停止本次队列及其子进程；重新运行同一命令可续训。
HELP
            exit 0 ;;
        *) printf '未知参数：%s；使用 --help 查看用法。\n' "$1" >&2; exit 2 ;;
    esac
done

if [[ -z "${LOOP_PYTHON:-}" ]]; then
    if [[ -x /home/fuyanlin/miniconda3/envs/neurobench/bin/python ]]; then
        LOOP_PYTHON=/home/fuyanlin/miniconda3/envs/neurobench/bin/python
    else
        LOOP_PYTHON=python3
    fi
fi
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONUNBUFFERED=1

mkdir -p reports
exec > >(tee -a reports/pilot_parallel.log) 2>&1
printf '\n启动时间：%s\nPython：%s\n' "$(date -Is)" "$LOOP_PYTHON"
exec "$LOOP_PYTHON" -m loop_transformer.parallel "${arguments[@]}"
