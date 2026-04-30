import argparse
import importlib.util
import ssl
import sys
import traceback
import urllib.request
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

try:
    import certifi
except ImportError:
    certifi = None


WEIGHTS = {
    "anime_x4": {
        "file": "RealESRGAN_x4plus_anime_6B.pth",
        "url": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.2.4/RealESRGAN_x4plus_anime_6B.pth",
        "scale": 4,
        "arch": "rrdb",
        "num_block": 6,
    },
    "general_x4": {
        "file": "RealESRGAN_x4plus.pth",
        "url": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth",
        "scale": 4,
        "arch": "rrdb",
        "num_block": 23,
    },
    "general_x2": {
        "file": "RealESRGAN_x2plus.pth",
        "url": "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth",
        "scale": 2,
        "arch": "rrdb",
        "num_block": 23,
    },
}

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}


def patch_basicsr_functional_tensor() -> bool:
    spec = importlib.util.find_spec("basicsr")
    if spec is None or spec.origin is None:
        return False

    path = Path(spec.origin).parent / "data" / "degradations.py"
    if not path.exists():
        return False

    text = path.read_text(encoding="utf-8")
    old = "from torchvision.transforms.functional_tensor import rgb_to_grayscale"
    new = "from torchvision.transforms.functional import rgb_to_grayscale"

    if old not in text:
        return False

    path.write_text(text.replace(old, new), encoding="utf-8")
    return True


def import_realesrgan(auto_patch: bool):
    try:
        import torch
        from basicsr.archs.rrdbnet_arch import RRDBNet
        from realesrgan.archs.srvgg_arch import SRVGGNetCompact
        from realesrgan import RealESRGANer
        return torch, RRDBNet, SRVGGNetCompact, RealESRGANer
    except ModuleNotFoundError as error:
        if "torchvision.transforms.functional_tensor" in str(error) and auto_patch:
            if patch_basicsr_functional_tensor():
                import torch
                from basicsr.archs.rrdbnet_arch import RRDBNet
                from realesrgan.archs.srvgg_arch import SRVGGNetCompact
                from realesrgan import RealESRGANer
                return torch, RRDBNet, SRVGGNetCompact, RealESRGANer
        raise


def create_ssl_context() -> ssl.SSLContext:
    if certifi is not None:
        return ssl.create_default_context(cafile=certifi.where())
    return ssl.create_default_context()


def download_with_progress(url: str, output_path: Path) -> None:
    tmp_path = output_path.with_suffix(output_path.suffix + ".tmp")

    try:
        with urllib.request.urlopen(url, context=create_ssl_context()) as response:
            total = int(response.headers.get("Content-Length", 0))
            downloaded = 0
            chunk_size = 1024 * 1024

            with tmp_path.open("wb") as file:
                while True:
                    chunk = response.read(chunk_size)
                    if not chunk:
                        break

                    file.write(chunk)
                    downloaded += len(chunk)

                    if total > 0:
                        percent = downloaded / total * 100
                        print(f"\rモデルダウンロード中: {percent:6.2f}%", end="", flush=True)
                    else:
                        mb = downloaded / 1024 / 1024
                        print(f"\rモデルダウンロード中: {mb:.1f} MB", end="", flush=True)

        print()
        tmp_path.replace(output_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise


def get_weight_path(model_name: str, weights_dir: Path) -> Path:
    info = WEIGHTS[model_name]
    weights_dir.mkdir(parents=True, exist_ok=True)
    path = weights_dir / info["file"]

    if path.exists() and path.stat().st_size > 0:
        print(f"モデル使用: {path}")
        return path

    if path.exists():
        path.unlink()

    print(f"モデルをダウンロードします: {info['file']}")
    download_with_progress(info["url"], path)
    return path


def choose_device(torch, name: str):
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")

    return torch.device(name)


def read_image(path: Path) -> np.ndarray:
    data = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)

    if image is None:
        raise RuntimeError(f"画像を読み込めませんでした: {path}")

    return image


def write_image(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(path.suffix.lower(), image)

    if not ok:
        raise RuntimeError(f"画像を保存できませんでした: {path}")

    encoded.tofile(str(path))


def collect_inputs(path: Path) -> list[Path]:
    if path.is_file():
        return [path]

    if path.is_dir():
        return sorted(p for p in path.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)

    raise FileNotFoundError(f"入力が見つかりません: {path}")


def make_output_path(input_path: Path, output_path: Optional[Path], output_dir: Optional[Path], outscale: float) -> Path:
    if output_path is not None:
        return output_path

    parent = output_dir if output_dir is not None else input_path.parent
    scale_text = str(outscale).replace(".", "_")
    return parent / f"{input_path.stem}_realesrgan_x{scale_text}{input_path.suffix}"


def create_model(model_name: str, RRDBNet, SRVGGNetCompact):
    info = WEIGHTS[model_name]

    if info["arch"] == "srvgg":
        return SRVGGNetCompact(
            num_in_ch=3,
            num_out_ch=3,
            num_feat=64,
            num_conv=16,
            upscale=4,
            act_type="prelu",
        )

    return RRDBNet(
        num_in_ch=3,
        num_out_ch=3,
        num_feat=64,
        num_block=info["num_block"],
        num_grow_ch=32,
        scale=info["scale"],
    )


def create_upscaler(model_name: str, weight_path: Path, tile: int, tile_pad: int, pre_pad: int, device_name: str, auto_patch: bool):
    torch, RRDBNet, SRVGGNetCompact, RealESRGANer = import_realesrgan(auto_patch)
    info = WEIGHTS[model_name]
    device = choose_device(torch, device_name)
    half = device.type == "cuda"
    model = create_model(model_name, RRDBNet, SRVGGNetCompact)

    upscaler = RealESRGANer(
        scale=info["scale"],
        model_path=str(weight_path),
        dni_weight=None,
        model=model,
        tile=tile,
        tile_pad=tile_pad,
        pre_pad=pre_pad,
        half=half,
        device=device,
    )

    print(f"使用デバイス: {device}")
    return upscaler


def upscale_one(upscaler, input_path: Path, output_path: Path, outscale: float) -> None:
    image = read_image(input_path)
    height, width = image.shape[:2]

    print(f"入力: {input_path}")
    print(f"入力サイズ: {width}x{height}")
    print("高解像度化中...")

    output, _ = upscaler.enhance(image, outscale=outscale)
    out_height, out_width = output.shape[:2]

    write_image(output_path, output)
    print(f"出力サイズ: {out_width}x{out_height}")
    print(f"保存しました: {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("input", help="入力画像、または入力画像フォルダ")
    parser.add_argument("-o", "--output", default=None, help="出力画像。入力がフォルダの場合は使わない")
    parser.add_argument("--output-dir", default="output_images", help="フォルダ処理時の保存先")
    parser.add_argument("-m", "--model", choices=WEIGHTS.keys(), default="anime_x4", help="使用モデル")
    parser.add_argument("--outscale", type=float, default=4.0, help="最終的な拡大倍率")
    parser.add_argument("--weights-dir", default="weights", help="モデル保存フォルダ")
    parser.add_argument("--tile", type=int, default=256, help="タイルサイズ。小さいほどメモリ節約、0で無効")
    parser.add_argument("--tile-pad", type=int, default=10, help="タイル境界の余白")
    parser.add_argument("--pre-pad", type=int, default=0, help="推論前の余白")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto", help="使用デバイス")
    parser.add_argument("--no-auto-patch", action="store_true", help="BasicSRのfunctional_tensor問題を自動修正しない")
    parser.add_argument("--debug", action="store_true", help="詳細なエラーを表示する")
    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output) if args.output else None
    output_dir = Path(args.output_dir) if args.output_dir else None
    inputs = collect_inputs(input_path)

    if not inputs:
        raise RuntimeError("処理できる画像が見つかりませんでした。")

    if input_path.is_dir() and output_path is not None:
        raise RuntimeError("入力がフォルダの場合は -o ではなく --output-dir を使ってください。")

    weight_path = get_weight_path(args.model, Path(args.weights_dir))
    upscaler = create_upscaler(
        args.model,
        weight_path,
        args.tile,
        args.tile_pad,
        args.pre_pad,
        args.device,
        not args.no_auto_patch,
    )

    for index, image_path in enumerate(inputs, start=1):
        print(f"\n[{index}/{len(inputs)}]")
        save_path = make_output_path(image_path, output_path, output_dir, args.outscale)
        upscale_one(upscaler, image_path, save_path, args.outscale)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"エラー: {error}", file=sys.stderr)
        if "--debug" not in sys.argv:
            print("詳細を見るには --debug を付けて実行してください。", file=sys.stderr)
        else:
            traceback.print_exc()
        sys.exit(1)
