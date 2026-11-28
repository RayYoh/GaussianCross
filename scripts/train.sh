#!/bin/sh
set -eu

cd "$(dirname "$0")/.."

PYTHON=python
DATASET=scannet
CONFIG=
EXP_NAME=debug
WEIGHT=
RESUME=false
GPU=

while getopts "p:d:c:n:w:g:r:" opt; do
    case "$opt" in
        p) PYTHON=$OPTARG ;;
        d) DATASET=$OPTARG ;;
        c) CONFIG=$OPTARG ;;
        n) EXP_NAME=$OPTARG ;;
        w) WEIGHT=$OPTARG ;;
        g) GPU=$OPTARG ;;
        r) RESUME=$OPTARG ;;
        *) exit 2 ;;
    esac
done

EXP_DIR=exp/${DATASET}/${EXP_NAME}
MODEL_DIR=${EXP_DIR}/model
CODE_DIR=${EXP_DIR}/code

case "$RESUME" in
    true)
        CONFIG_FILE=${EXP_DIR}/config.py
        WEIGHT=${MODEL_DIR}/model_last.pth
        if [ ! -f "$WEIGHT" ] || [ ! -f "$CODE_DIR/tools/train.py" ]; then
            echo "Cannot resume without a saved checkpoint and code in $EXP_DIR" >&2
            exit 2
        fi
        ;;
    false)
        if [ -z "$CONFIG" ]; then
            echo "Specify the configuration with -c." >&2
            exit 2
        fi
        CONFIG_FILE=configs/${DATASET}/${CONFIG}.py
        ;;
    *)
        echo "Use -r true or -r false." >&2
        exit 2
        ;;
esac

if [ ! -f "$CONFIG_FILE" ]; then
    echo "Configuration not found in the repository: $CONFIG_FILE" >&2
    exit 2
fi
if [ "$RESUME" = false ]; then
    mkdir -p "$MODEL_DIR" "$CODE_DIR"
    cp -R scripts tools pointcept "$CODE_DIR"
fi
if [ -z "$GPU" ]; then
    GPU=$("$PYTHON" -c 'import torch; print(torch.cuda.device_count())')
fi

export PYTHONPATH="./$CODE_DIR"
set -- "$CODE_DIR/tools/train.py" --config-file "$CONFIG_FILE" --num-gpus "$GPU" \
    --options "save_path=$EXP_DIR" "resume=$RESUME"
if [ -n "$WEIGHT" ]; then
    set -- "$@" "weight=$WEIGHT"
fi
exec "$PYTHON" "$@"
