"""Compile and execute a tiny real PyPTO kernel before loading model weights."""
import argparse
import torch
from pypto import language as pl
from pypto.runtime import ChipWorker, RunConfig


@pl.jit
def add(a: pl.Tensor, b: pl.Tensor, out: pl.Out[pl.Tensor]):
    with pl.at(level=pl.Level.CORE_GROUP):
        tile_a = pl.load(a, [0, 0], [32, 128])
        tile_b = pl.load(b, [0, 0], [32, 128])
        pl.store(pl.add(tile_a, tile_b), [0, 0], out)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("devices", type=int, nargs="+", default=[0, 1])
    for index in parser.parse_args().devices:
        config = RunConfig(platform="a2a3", device_id=index)
        a = torch.full((32, 128), 2.0)
        b = torch.full_like(a, 3.0)
        out = torch.zeros_like(a)
        program = add.compile(a, b, out, config=config)
        worker = ChipWorker(config=config)
        try:
            worker.register(program)(a, b, out)
        finally:
            worker.close()
        if not torch.equal(out, a + b):
            raise AssertionError(f"Wrong NPU probe output on logical device {index}")
        print(f"Device {index}: PyPTO AICore vector add passed", flush=True)


if __name__ == "__main__":
    main()
