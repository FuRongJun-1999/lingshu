import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from tools.world_video.training.train_hex import Observer


class Template(nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder

    def forward(self, first):
        return (
            F.normalize(
                F.avg_pool2d(self.encoder(first)[:, :, 2:14, 2:14], 3), dim=1, eps=1e-5
            )
            .flatten(2)
            .transpose(1, 2)
        )


class Search(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.encoder = model.encoder
        self.head = model.head

    def forward(self, image, keys):
        pixels = self.encoder(image)
        agreement = torch.bmm(keys, pixels.flatten(2)).reshape(1, 16, 32, 32)
        return self.head(torch.cat((pixels, agreement), 1))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("dest", type=Path)
    p.add_argument("--weights", type=Path, required=True)
    args = p.parse_args()
    torch.manual_seed(913)
    torch.set_num_threads(1)
    net = Observer().eval()
    net.load_state_dict(torch.load(args.weights, map_location="cpu", weights_only=True))
    first = torch.randn(1, 3, 64, 64)
    search = torch.randn(1, 3, 128, 128)
    with torch.no_grad():
        expected = net(first, search).numpy()
        first_net = Template(net.encoder).eval()
        search_net = Search(net).eval()
        keys = first_net(first)
        torch.onnx.export(
            first_net,
            first,
            str(args.dest.with_name(args.dest.stem + "-template.onnx")),
            input_names=["template"],
            output_names=["keys"],
            opset_version=17,
            dynamo=False,
        )
        torch.onnx.export(
            search_net,
            (search, keys),
            str(args.dest.with_name(args.dest.stem + "-search.onnx")),
            input_names=["search", "keys"],
            output_names=["response"],
            opset_version=17,
            dynamo=False,
        )
        np.testing.assert_allclose(
            search_net(search, keys).numpy(), expected, atol=1e-6
        )
    np.savez(
        args.dest.with_suffix(".npz"),
        first=first.numpy(),
        search=search.numpy(),
        keys=keys.numpy(),
        expected=expected,
    )


if __name__ == "__main__":
    main()
