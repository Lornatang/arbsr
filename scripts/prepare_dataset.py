# Copyright 2022 Dakewe Biotech Corporation. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 (the "License");
#   you may not use this file except in compliance with the License.
#   You may obtain a copy of the License at
#
#       http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2


def prepare(images_dir: Path, output_dir: Path, image_size: int, step: int, num_workers: int) -> int:
    """Publish a complete patch directory only after all workers succeed."""
    if output_dir.exists():
        raise FileExistsError(f"Choose a new output directory: {output_dir}")
    if min(image_size, step, num_workers) < 1:
        raise ValueError("image_size, step and num_workers must be positive")
    inputs = sorted(
        path for path in images_dir.iterdir() if path.is_file() and path.suffix.lower() in {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}
    )
    if not inputs:
        raise ValueError(f"No images in {images_dir}")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_dir.parent) as temp:
        patches = Path(temp) / "patches"
        patches.mkdir()

        def split(path: Path) -> int:
            """Write numbered full-size patches for one source image."""
            image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
            if image is None:
                raise ValueError(f"Cannot read {path}")
            count = 0
            for y in range(0, image.shape[0] - image_size + 1, step):
                for x in range(0, image.shape[1] - image_size + 1, step):
                    count += 1
                    destination = patches / f"{path.stem}_{count:04d}{path.suffix}"
                    if not cv2.imwrite(str(destination), image[y : y + image_size, x : x + image_size]):
                        raise OSError(f"Cannot write {destination}")
            return count

        with ThreadPoolExecutor(max_workers=num_workers) as pool:
            count = sum(pool.map(split, inputs))
        if not count:
            raise ValueError("All images are smaller than the patch size")
        patches.rename(output_dir)
    return count


def main(args: argparse.Namespace) -> None:
    """Report the number of successfully generated patches."""
    print(prepare(Path(args.images_dir), Path(args.output_dir), args.image_size, args.step, args.num_workers))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract non-padded image patches into a new directory.")
    parser.add_argument("--images_dir", required=True, type=Path)
    parser.add_argument("--output_dir", required=True, type=Path)
    parser.add_argument("--image_size", required=True, type=int)
    parser.add_argument("--step", required=True, type=int)
    parser.add_argument("--num_workers", type=int, default=4)
    main(parser.parse_args())
