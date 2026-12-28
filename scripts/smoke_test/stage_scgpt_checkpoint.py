"""Download and verify an official scGPT checkpoint for zero-shot embedding."""

import argparse
from hashlib import sha256
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlencode
from urllib.request import Request, urlopen


# Official scGPT_CP release:
# https://drive.google.com/drive/folders/1_GROJTzXiAV8HB4imruOTk6PEGuNOcgB
# Each entry pins the Drive file ID, byte count, and published SHA-256.
# The files contain the model settings, the gene vocabulary, and the pretrained weights.
FILES = {
    "args.json": (
        "15TEZmd2cZCrHwgfE424fgQkGUZCXiYrR",
        1_503,
        "77fec83c32306225f37cc023321b716a49ce9e778039f2c1c4b80e1e4e7008bd",
    ),
    "vocab.json": (
        "1jfT_T5n8WNbO9QZcLWObLdRG8lYFKH-Q",
        1_317_639,
        "ee2b2c90158eedb97c2318e49abaaed0a02c6fdf7e3f7ca6a821906413c4d2a4",
    ),
    "best_model.pt": (
        "1x1SfmFdI-zcocmqWAd7ZTC9CTEAVfKZq",
        207_861_754,
        "ad0252a1971e0cd619b7116dbab3177432236c4537225d54280a2aa7e5fe402a",
    ),
}
# Official whole-human release.
# https://drive.google.com/drive/folders/1oWh_-ZRdhtoGQ2Fw24HP41FgLoomVo-y
WHOLE_HUMAN_FILES = {
    "args.json": (
        "1hh2zGKyWAx3DyovD30GStZ3QlzmSqdk1",
        1_300,
        "c18e075e018140cb8b2d9029387b9de26607a5ce6a8ccabd6ead70cd76b95d60",
    ),
    "vocab.json": (
        "1H3E_MJ-Dl36AQV6jLbna2EdvgPaqvqcC",
        1_317_639,
        "acca93d114ca62c3f0f50debbd23e8c87f0714f4737764454f6b2b13f2e8580f",
    ),
    "best_model.pt": (
        "14AebJfGOUF047Eg40hk57HCtrb0fyDTm",
        205_385_258,
        "6cb5d451ab5c4b33eb673adbe4fddc61d2389df1b89b7651a9fe2e557572b922",
    ),
}
CHECKPOINTS = {
    "cp": (Path("models/scGPT_CP"), FILES),
    "whole-human": (Path("models/scGPT_whole_human"), WHOLE_HUMAN_FILES),
}
CHUNK_SIZE = 1_048_576


def verify_file(path: Path, size: int, checksum: str) -> None:
    # The size catches incomplete downloads. The checksum verifies the exact release bytes.
    if not path.is_file() or path.stat().st_size != size:
        raise ValueError(f"{path} does not match the official file size of {size:,} bytes.")

    # Read in chunks to avoid holding the whole weight file in memory.
    digest = sha256()
    with path.open("rb") as stream:
        while block := stream.read(CHUNK_SIZE):
            digest.update(block)
    if digest.hexdigest() != checksum:
        raise ValueError(f"{path} does not match the official SHA-256 checksum.")


def download_file(path: Path, file_id: str, size: int, checksum: str) -> None:
    # Construct the public Drive download URL from the pinned file ID.
    query = urlencode({"id": file_id, "export": "download", "confirm": "t"})
    request = Request(
        f"https://drive.usercontent.google.com/download?{query}",
        headers={"User-Agent": "Mozilla/5.0"},
    )

    # Stage on the same filesystem so the verified file can be published atomically.
    with TemporaryDirectory(dir=path.parent, prefix=".scgpt-download-") as directory:
        staged = Path(directory) / path.name
        with urlopen(request, timeout=30) as response, staged.open("xb") as stream:
            while block := response.read(CHUNK_SIZE):
                if stream.tell() + len(block) > size:
                    raise ValueError(f"Download of {path.name} exceeds its official file size.")
                stream.write(block)
        # Link the verified file into place. A link fails if the destination already exists.
        verify_file(staged, size, checksum)
        try:
            os.link(staged, path)
        except FileExistsError:
            # Another run may have published the same file during the download.
            verify_file(path, size, checksum)


def main() -> None:
    # Use the same folder that the embedding script expects by default.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", choices=CHECKPOINTS, default="cp")
    parser.add_argument("--model-dir", type=Path)
    args = parser.parse_args()
    default_dir, files = CHECKPOINTS[args.checkpoint]
    model_dir = args.model_dir or default_dir

    # Check existing files and fetch the missing ones, so this step can be rerun.
    model_dir.mkdir(parents=True, exist_ok=True)
    for name, (file_id, size, checksum) in files.items():
        path = model_dir / name
        if path.exists() or path.is_symlink():
            verify_file(path, size, checksum)
            print(f"Verified existing {path}")
        else:
            download_file(path, file_id, size, checksum)
            print(f"Staged and verified {path}")


if __name__ == "__main__":
    main()
