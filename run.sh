#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

VENV_DIR=".venv-realesrgan"
PYTHON_BIN=""

if command -v python3 >/dev/null 2>&1; then
  PYTHON_BIN="python3"
elif command -v python >/dev/null 2>&1; then
  PYTHON_BIN="python"
else
  echo "エラー: Pythonが見つかりません。Python 3.10以上をインストールしてください。" >&2
  exit 1
fi

if [ ! -f "main.py" ]; then
  echo "エラー: main.py が見つかりません。このshを main.py と同じフォルダに置いてください。" >&2
  exit 1
fi

if [ $# -lt 1 ]; then
  echo "使い方: ./run.sh 画像ファイル [model] [outscale]"
  echo "例: ./run.sh image.png"
  echo "例: ./run.sh image.png anime_x4 4"
  echo "例: ./run.sh image.png general_x4 4"
  echo "例: ./run.sh image.png general_x2 2"
  exit 1
fi

INPUT_PATH="$1"
MODEL="${2:-anime_x4}"
OUTSCALE="${3:-4}"

if [ ! -e "$INPUT_PATH" ]; then
  echo "エラー: 入力ファイルが見つかりません: $INPUT_PATH" >&2
  exit 1
fi

if ! command -v git >/dev/null 2>&1; then
  echo "エラー: git が見つかりません。gitをインストールしてください。" >&2
  exit 1
fi

if [ ! -d "$VENV_DIR" ]; then
  echo "仮想環境を作成中..."
  "$PYTHON_BIN" -m venv "$VENV_DIR"
fi

source "$VENV_DIR/bin/activate"

if [ ! -f "$VENV_DIR/.installed" ]; then
  echo "初回セットアップ中..."
  python -m pip install --upgrade pip setuptools wheel
  python -m pip install torch torchvision torchaudio
  python -m pip install opencv-python numpy pillow certifi
  python -m pip install git+https://github.com/XPixelGroup/BasicSR.git
  python -m pip install git+https://github.com/xinntao/Real-ESRGAN.git
  python -m pip install facexlib gfpgan
  touch "$VENV_DIR/.installed"
else
  echo "インストール済み環境を使用します。"
fi

echo "実行開始"
echo "入力: $INPUT_PATH"
echo "モデル: $MODEL"
echo "倍率: $OUTSCALE"

python main.py "$INPUT_PATH" -m "$MODEL" --outscale "$OUTSCALE" --debug
