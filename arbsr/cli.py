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
import json
from pathlib import Path

from .utils.files import WEIGHTS, download_weights


def main(argv: list[str] | None = None) -> None:
    """Parse commands without importing PyTorch or TensorBoard for help."""
    parser = argparse.ArgumentParser(prog="arbsr", description="Scale-arbitrary image super-resolution in PyTorch")
    commands = parser.add_subparsers(dest="task", required=True)
    download = commands.add_parser("download", help="Download and verify pretrained models")
    download.add_argument("model", choices=[WEIGHTS.stem], help="Pretrained model name")
    prepare = commands.add_parser("prepare", help="Extract training patches from high-resolution images")
    prepare.add_argument("--input", type=Path, default=Path("datasets/DIV2K/original/DIV2K_train_HR"))
    prepare.add_argument("--output", type=Path, default=Path("datasets/DIV2K/ArbSR/train"))
    prepare.add_argument("--size", type=int, default=544)
    prepare.add_argument("--step", type=int, default=272)
    prepare.add_argument("--workers", type=int, default=4)
    training = commands.add_parser("train", help="Train or resume a model")
    evaluation = commands.add_parser("evaluate", help="Score paired LR and GT images")
    prediction = commands.add_parser("predict", help="Upscale a file or image directory")
    for command in (training, evaluation, prediction):
        command.add_argument("--device", default="auto", help="auto, cpu or a CUDA device such as cuda:0")
    for command in (training, evaluation):
        command.add_argument("--config", type=Path, default=Path("arbrcan"), help="Built-in recipe name or YAML path")
    start = training.add_mutually_exclusive_group()
    start.add_argument("--resume", type=Path, help="Continue a run from last.pt")
    start.add_argument("--initial-weights", type=Path, help="Start a new run from pretrained weights")
    for command in (evaluation, prediction):
        command.add_argument("--weights", type=Path, default=WEIGHTS, help="Model weights (default: arbrcan.pt)")
    evaluation.add_argument("--output", type=Path, help="Save the predictions used for evaluation")
    prediction.add_argument("--input", type=Path, required=True, help="Source file or directory")
    prediction.add_argument("--output", type=Path, required=True, help="Destination file or directory")
    prediction.add_argument("--width", type=float, default=4, help="Horizontal scale factor (default: 4)")
    prediction.add_argument("--height", type=float, help="Vertical scale factor (defaults to the horizontal factor)")
    args = parser.parse_args(argv)
    if args.task == "download":
        print(download_weights(args.model))
    elif args.task == "prepare":
        from .data.prepare import prepare as extract_patches

        print(extract_patches(args.input, args.output, args.size, args.step, args.workers))
    elif args.task == "train":
        from .engine.trainer import train

        print(train(args.config, device=args.device, resume=args.resume, initial_weights=args.initial_weights))
    elif args.task == "evaluate":
        from .engine.evaluator import evaluate

        scores = evaluate(args.config, weights=args.weights, device=args.device, output=args.output)
        print(json.dumps(scores._asdict(), indent=2))
    else:
        from .engine.predictor import Predictor

        predictor = Predictor(args.weights, args.device, width=args.width, height=args.height)
        predictor.predict(args.input, args.output)
        print(args.output)
