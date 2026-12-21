"""Train OTMP or evaluate a trained encoder on the official splits."""
import argparse
import os
import random
from pathlib import Path

import numpy as np
import torch

from otmp.data import Benchmark
from otmp.evaluation import evaluate
from otmp.model import AGW, load_encoder, read_weights
from otmp.training import train_phase


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=["dn348", "dnwild", "regdb"])
    parser.add_argument("--root", required=True, type=Path, help="Dataset directory")
    parser.add_argument("--output", default=Path("runs"), type=Path)
    parser.add_argument("--trial", type=int, choices=range(1, 11), default=1)
    start = parser.add_mutually_exclusive_group()
    start.add_argument("--evaluate", type=Path, metavar="WEIGHTS", help="Evaluate only")
    start.add_argument("--in-domain", type=Path, metavar="WEIGHTS", help="Start joint learning")
    start.add_argument("--imagenet", type=Path, help="Local ResNet-50 ImageNet state dict")
    parser.add_argument("--local-epochs", type=int, default=50)
    parser.add_argument("--joint-epochs", type=int, help="Vehicles: 50, RegDB: 70")
    parser.add_argument("--iters", type=int, help="Override iterations per epoch")
    parser.add_argument("--temperature", type=float, default=0.05)
    parser.add_argument("--epsilon", type=float, default=0.03, help="Entropic regularization")
    parser.add_argument("--rho", type=float, help="Fraction of OTGA links retained")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    if args.dataset != "regdb" and args.trial != 1:
        parser.error("--trial applies only to RegDB")
    if args.joint_epochs is None:
        args.joint_epochs = 70 if args.dataset == "regdb" else 50
    if min(args.local_epochs, args.joint_epochs, args.temperature, args.epsilon) <= 0:
        parser.error("epochs, temperature and epsilon must be positive")
    if args.workers < 0 or (args.iters is not None and args.iters < 1):
        parser.error("workers must be nonnegative and iters must be positive")
    if args.rho is not None and not 0 < args.rho <= 1:
        parser.error("rho must be in (0, 1]")
    return args


def main():
    args = arguments()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = Benchmark(args.dataset, args.root.expanduser(), args.trial)
    if args.rho is not None:
        data.rho = args.rho

    checkpoint = args.evaluate or args.in_domain
    if checkpoint:
        model = AGW()
        load_encoder(model, checkpoint)
    else:
        if args.imagenet:
            weights = read_weights(args.imagenet)
        else:
            weights = torch.hub.load_state_dict_from_url(
                "https://download.pytorch.org/models/resnet50-19c8e357.pth",
                check_hash=True, map_location="cpu")
        model = AGW(weights)
        del weights
    model.to(device)
    if not args.evaluate:
        output = args.output / data.name
        if data.person:
            output = output / f"trial_{args.trial}"
        output.mkdir(parents=True, exist_ok=True)
        if not args.in_domain:
            train_phase(model, data, args, output, joint=False)
        train_phase(model, data, args, output, joint=True)
    evaluate(model, data, args.workers)


if __name__ == "__main__":
    main()
