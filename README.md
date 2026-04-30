# Real-ESRGAN 画像高解像度化ツール

このツールは、画像をReal-ESRGANで高解像度化するためのPythonプログラムです。

`main.py`を直接実行する方法と、環境構築まで自動で行う`run.sh`を使う方法があります。

## できること

画像を2倍または4倍に拡大できます。

イラスト・アニメ画像向けのモデルと、写真向けのモデルを選べます。

PNG、JPG、JPEG、WEBPなどの画像に対応しています。

## ファイル構成

```text
project/
├── main.py
├── run.sh
├── image-9.png
├── weights/
└── output_images/
```

`main.py`は画像を高解像度化する本体です。

`run.sh`は仮想環境の作成、ライブラリのインストール、`main.py`の実行までをまとめて行うスクリプトです。

`weights/`にはAIモデルが自動で保存されます。

`output_images/`にはフォルダ処理時の出力画像が保存されます。

## 必要なもの

Python 3.10以上を推奨します。

Macの場合は、事前にPythonとgitが入っている必要があります。

確認コマンドは次の通りです。

```bash
python3 --version
git --version
```

Pythonまたはgitが見つからない場合は、先にインストールしてください。

## 一番簡単な使い方

`main.py`と`run.sh`を同じフォルダに置きます。

次に、`run.sh`に実行権限を付けます。

```bash
chmod +x run.sh
```

画像を指定して実行します。

```bash
./run.sh image-9.png
```

初回実行時は、Pythonの仮想環境作成とライブラリのインストールが行われるため、時間がかかります。

2回目以降は、すでに作成された環境を使うため早くなります。

## モデルを指定して実行する

イラスト・アニメ画像向けの4倍拡大は次のコマンドです。

```bash
./run.sh image-9.png anime_x4 4
```

写真向けの4倍拡大は次のコマンドです。

```bash
./run.sh image-9.png general_x4 4
```

写真向けの2倍拡大は次のコマンドです。

```bash
./run.sh image-9.png general_x2 2
```

## モデルの選び方

`anime_x4`は、イラスト、アニメ画像、漫画風の画像に向いています。

`general_x4`は、写真や一般的な画像を4倍に拡大したいときに使います。

`general_x2`は、写真や一般的な画像を2倍に拡大したいときに使います。

迷った場合、イラストなら`anime_x4`、写真なら`general_x4`を使ってください。

## 出力ファイル

出力画像は、元画像と同じフォルダ、または`output_images/`に保存されます。

例として、`image-9.png`を4倍にした場合、次のような名前で保存されます。

```text
image-9_realesrgan_x4.png
```

## `main.py`を直接使う場合

仮想環境やライブラリを自分で用意している場合は、`main.py`を直接実行できます。

```bash
python3 main.py image-9.png -m anime_x4 --outscale 4 --debug
```

写真向け4倍拡大は次の通りです。

```bash
python3 main.py image-9.png -m general_x4 --outscale 4 --debug
```

写真向け2倍拡大は次の通りです。

```bash
python3 main.py image-9.png -m general_x2 --outscale 2 --debug
```

## 重くて止まって見える場合

Real-ESRGANは処理が重いため、画像サイズが大きいと時間がかかります。

MacBook Airなどで重い場合は、タイルサイズを小さくしてください。

```bash
python3 main.py image-9.png -m anime_x4 --outscale 4 --tile 128 --debug
```

さらに重い場合は、`--tile 64`にしてください。

```bash
python3 main.py image-9.png -m anime_x4 --outscale 4 --tile 64 --debug
```

タイルサイズを小さくするとメモリ使用量は減りますが、処理時間は長くなることがあります。

## よくあるエラー

### Pythonが見つからない

次のようなエラーが出る場合があります。

```text
エラー: Pythonが見つかりません。
```

この場合はPython 3をインストールしてください。

### gitが見つからない

次のようなエラーが出る場合があります。

```text
エラー: git が見つかりません。
```

この場合はgitをインストールしてください。

### Real-ESRGAN関連ライブラリの読み込みに失敗する

ライブラリのインストールに失敗している可能性があります。

まず、`--debug`付きで実行して詳細を確認してください。

```bash
python3 main.py image-9.png -m anime_x4 --debug
```

環境を作り直す場合は、仮想環境フォルダを削除してから再実行します。

```bash
rm -rf .venv-realesrgan
./run.sh image-9.png
```

### モデル読み込みエラーが出る

モデルとネットワーク構造が合っていない場合に発生します。

`anime_x4`では、`RealESRGAN_x4plus_anime_6B.pth`を使います。

このモデルは`RRDBNet`の6ブロック構成で読み込む必要があります。

## 注意点

初回実行時は、モデルファイルとライブラリをダウンロードするため、インターネット接続が必要です。

画像サイズが大きいほど、処理時間とメモリ使用量が増えます。

4倍拡大では、縦横がそれぞれ4倍になります。つまり、全体の画素数は16倍になります。

例として、`1672x941`の画像を4倍にすると、`6688x3764`になります。

## コマンドまとめ

初回準備です。

```bash
chmod +x run.sh
```

通常実行です。

```bash
./run.sh image-9.png
```

イラスト向け4倍です。

```bash
./run.sh image-9.png anime_x4 4
```

写真向け4倍です。

```bash
./run.sh image-9.png general_x4 4
```

写真向け2倍です。

```bash
./run.sh image-9.png general_x2 2
```

環境を作り直す場合です。

```bash
rm -rf .venv-realesrgan
./run.sh image-9.png
```
