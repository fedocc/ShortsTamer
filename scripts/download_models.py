"""Download data files only, pin exact revisions, verify SHA-256 before use."""
import argparse
import os
from pathlib import Path
import shutil
from tempfile import NamedTemporaryFile
from urllib.request import urlopen, Request
from urllib.error import URLError
import time

from .corpus_release import file_digest

ENC = "https://huggingface.co/Xenova/paraphrase-multilingual-MiniLM-L12-v2/resolve/2c4055b12046f11709e9df2c122e59ffbdc2f900/"
RER = "https://huggingface.co/cross-encoder/mmarco-mMiniLMv2-L12-H384-v1/resolve/1427fd652930e4ba29e8149678df786c240d8825/"
TOKENIZER = "b60b6b43406a48bf3638526314f3d232d97058bc93472ff2de930d43686fa441"
CLIP = "https://huggingface.co/Xenova/clip-vit-base-patch32/resolve/6b7c523703ae26e39be4b03774966f8571c7f523/"
TITLE_MODELS = (
    ("title.onnx", CLIP+"onnx/text_model_quantized.onnx",
     "73baab855d406190da9faa498cfedf65f15cf309f4cc7385b7b032e6d08e5c3a"),
    ("title_tokenizer.json", CLIP+"tokenizer.json",
     "f7f3b7af117d467b58374797691a6438d3e6b9e9cef800dfd5dced7f697a90cd"),
)
SCENE_BASE = "https://huggingface.co/Xenova/clip-vit-large-patch14/resolve/c307790166907339eed5a9a53a249af534102536/"
SCENE_VISION = (
    ("vision.onnx", SCENE_BASE+"onnx/vision_model_quantized.onnx",
     "9a658de8944a2001719beabf6c5030cfe7b3dc80e85983f69fc648d6b4d7ec0f"),
    ("preprocess.json", SCENE_BASE+"preprocessor_config.json",
     "6f638fb9401a6d6296feff533ee7efe657b787c49f954f82f5906b36ef2a1b1f"),
)
SCENE_TEXT = (
    ("title.onnx", SCENE_BASE+"onnx/text_model_quantized.onnx",
     "6d31c7a212681c3918d78193b6b4f98c70fe540577f9a0a57fe7ba8c7439244c"),
    ("title_tokenizer.json", SCENE_BASE+"tokenizer.json",
     "72ed5c96db5729294468543e4bc75fce14ca63f58e37300290189ba1c1e52b85"),
)
MODELS = [
    ("encoder/tokenizer.json", ENC+"tokenizer.json", TOKENIZER),
    ("encoder/model.onnx", ENC+"onnx/model_quantized.onnx", "66fc00f5f29afcaff34092e1bdd20008ca3918265a82fb9695a551e510cc4ebc"),
    ("reranker/tokenizer.json", RER+"tokenizer.json", "62c24cdc13d4c9952d63718d6c9fa4c287974249e16b7ade6d5a85e7bbb75626"),
    ("reranker/model.onnx", RER+"onnx/model_qint8_arm64.onnx", "1825907d6c1a9001ff78124780bbde20a614a8c3df3b63409cf3c72c6fe5c8b4"),
    ("encoder-fp32/tokenizer.json", ENC+"tokenizer.json", TOKENIZER),
    ("encoder-fp32/model.onnx", ENC+"onnx/model.onnx", "185ae63f47e17a7e8d30d0e6a3cde6a6e4b79bc5b81666ecffc279a6856ca113"),
]


def obtain(path, url, checksum):
    path = Path(path)
    if path.exists():
        if file_digest(path) == checksum:
            return path
        raise ValueError(f"Existing file differs from the pinned checksum: {path}. Move it aside first.")
    path.parent.mkdir(parents=True, exist_ok=True)
    print("Downloading", path, flush=True)
    for attempt in range(3):
        try:
            with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
                tmp = Path(stream.name)
                with urlopen(Request(url, headers={"User-Agent": "ShortsTamer/1.0"}), timeout=90) as remote:
                    shutil.copyfileobj(remote, stream)
            if file_digest(tmp) != checksum:
                raise ValueError(f"Unexpected checksum for {path}")
            os.replace(tmp, path)
            return path
        except (URLError, TimeoutError, ValueError):
            if attempt == 2:
                raise
            time.sleep(3 * (attempt+1))
        finally:
            if "tmp" in locals():
                tmp.unlink(missing_ok=True)


def download(fp32=False):
    for name, url, checksum in MODELS:
        if fp32 or not name.startswith("encoder-fp32/"):
            obtain(Path("models") / name, url, checksum)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--fp32", action="store_true", help="Also download the reference FP32 encoder")
    options.add_argument("--clip-titles", action="store_true", help="Only fetch the optional CLIP title encoder")
    options.add_argument("--scene-encoder", action="store_true", help="Only fetch CLIP ViT-L/14 for scene search")
    args = parser.parse_args()
    if args.scene_encoder:
        for name, url, checksum in SCENE_VISION + SCENE_TEXT:
            obtain(Path("models/clip-large") / name, url, checksum)
    elif args.clip_titles:
        for name, url, checksum in TITLE_MODELS:
            obtain(Path("models/clip") / name, url, checksum)
    else:
        download(args.fp32)
