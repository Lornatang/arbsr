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
from dataclasses import replace
from pathlib import Path
from typing import Sequence

from .config import WEIGHTS, load_config


def main(argv: Sequence[str] | None = None) -> None:
    """Parse commands without importing PyTorch or TensorBoard for help."""
    parser = argparse.ArgumentParser(prog="arbsr", description="Scale-arbitrary super-resolution with ArbSR RCAN.")
    commands = parser.add_subparsers(dest="command", required=True)
    conversion = commands.add_parser("convert-official", help="Convert the original SYSU-SAIL epoch-150 archive.")
    conversion.add_argument("source", type=Path)
    conversion.add_argument("--output", type=Path, default=WEIGHTS.with_name("ArbRCAN-official-150.pth.tar"))
    training = commands.add_parser("train", help="Train or resume an experiment.")
    evaluation = commands.add_parser("evaluate", help="Score paired LR/GT images.")
    prediction = commands.add_parser("predict", help="Reconstruct a single image.")
    for command in (training, evaluation):
        command.add_argument("--config", type=Path, help="YAML overrides for the built-in recipe.")
        command.add_argument("--device", default="auto", help="auto, cpu, cuda or cuda:N")
        command.add_argument("--output", type=Path, help="Training run directory or optional prediction directory.")
    training.add_argument("--epochs", type=int, help="Total target epochs, including completed ones.")
    start = training.add_mutually_exclusive_group()
    start.add_argument("--initial-weights", type=Path, help="Load model weights and start a new optimizer.")
    start.add_argument("--resume", type=Path, help="Restore a full training checkpoint.")
    for command in (evaluation, prediction):
        command.add_argument("--weights", "--model_weights_path", type=Path, default=WEIGHTS)
    prediction.add_argument("--device", "--device_type", default="cpu")
    prediction.add_argument("--model_arch_name", choices=["arbsr_rcan"], default="arbsr_rcan", help=argparse.SUPPRESS)
    prediction.add_argument("--input", "--inputs_path", type=Path, default=Path("figure/119082_lr.png"))
    prediction.add_argument("--output", "--output_path", type=Path, default=Path("results/119082_sr.png"))
    prediction.add_argument("--width", "--width_upscale_factor", type=float, default=4.0)
    prediction.add_argument("--height", "--height_upscale_factor", type=float, default=4.0)
    args = parser.parse_args(argv)
    if args.command == "convert-official":
        from .official import convert_official

        print(convert_official(args.source, args.output))
        return
    if args.command == "predict":
        from .evaluation import predict

        print(predict(args.weights, args.input, args.output, args.width, args.height, device=args.device))
        return

    config = load_config(args.config)
    if args.command == "evaluate":
        from .evaluation import evaluate

        scores = evaluate(config, args.weights, device=args.device, output=args.output)
        print(f"PSNR {scores.psnr:.4f} dB\nSSIM {scores.ssim:.6f}")
    else:
        from .trainer import train

        if args.epochs is not None:
            config = replace(config, training=replace(config.training, epochs=args.epochs))
        if args.output:
            config = replace(config, output=str(args.output))
        print(train(config, device=args.device, initial_weights=args.initial_weights, resume=args.resume))
