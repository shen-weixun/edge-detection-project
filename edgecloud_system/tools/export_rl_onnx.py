"""Export the frozen 65->128->128->3 policy used by Android."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from edgecloud.rl import DQNAgent


def export(checkpoint: str | Path, output: str | Path) -> Path:
    agent = DQNAgent.load(checkpoint, device="cpu")
    agent.online.eval()
    destination = Path(output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    sample = torch.from_numpy(np.zeros((1, agent.observation_dim), dtype=np.float32))
    torch.onnx.export(
        agent.online,
        sample,
        destination,
        input_names=["observation"],
        output_names=["q_values"],
        dynamic_axes={"observation": {0: "batch"}, "q_values": {0: "batch"}},
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
    return destination


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--algorithm", choices=("dqn", "ddqn"), required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    path = export(args.checkpoint, args.output)
    print(path)


if __name__ == "__main__":
    main()
