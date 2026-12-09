"""Fit an Orthrus bigram selector to restricted target distributions."""

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F

VOCAB = 248320
HIDDEN = 5120
DEPTH = 15


class BigramSelector(torch.nn.Module):
    def __init__(self, rank):
        super().__init__()
        self.left = torch.nn.Embedding(VOCAB, rank, sparse=True)
        self.right = torch.nn.Embedding(VOCAB, rank, sparse=True)
        self.hidden = torch.nn.Linear(HIDDEN, rank, bias=False)
        self.log_unigram_scale = torch.nn.Parameter(torch.zeros(DEPTH))
        self.log_bigram_scale = torch.nn.Parameter(torch.zeros(DEPTH))
        torch.nn.init.normal_(self.left.weight, std=0.25)
        torch.nn.init.normal_(self.right.weight, std=0.25)

    def edges(self, features, predecessors, candidates, depth):
        query = self.hidden(features).unsqueeze(-2) * self.left(predecessors)
        return query @ self.right(candidates).transpose(-1, -2) * self.log_bigram_scale[depth].exp()[:, None, None]

    def forward(self, features, anchor, candidates, logits):
        depth = torch.arange(len(candidates), device=candidates.device)
        root = candidates.new_full((1, candidates.shape[-1]), anchor)
        predecessors = torch.cat((root, candidates[:-1]))
        edges = self.edges(features, predecessors, candidates, depth)
        # The search adds the original unigram logits to the returned edges.
        return edges + (self.log_unigram_scale[depth].exp() - 1)[:, None, None] * logits[:, None, :].float()

    def loss(self, rows, temperature):
        depth = rows["depth"]
        scores = (self.edges(rows["hidden"].float(), rows["predecessor"][:, None], rows["ids"], depth)[:, 0, :]
                  + self.log_unigram_scale[depth].exp()[:, None] * rows["draft_logits"].float())
        teacher = (rows["teacher_logits"].float() / temperature).softmax(dim=-1)
        return F.kl_div(scores.log_softmax(dim=-1), teacher, reduction="batchmean")


def load_selector(path, expected_hashes):
    weights = torch.load(path, map_location="cpu", weights_only=True)
    if weights["head_hashes"] != expected_hashes:
        raise ValueError("The selector was trained for a different converted Orthrus head")
    model = BigramSelector(weights["rank"])
    model.load_state_dict(weights["state"])
    return model.eval()


def train(args):
    packet = torch.load(args.trace, map_location="cpu", weights_only=True)
    rows = packet["rows"]
    count = rows["depth"].numel()
    if count == 0 or args.temperature <= 0 or args.epochs < 1:
        raise ValueError("Training requires a nonempty trace, positive temperature and at least one epoch")
    torch.manual_seed(args.seed)
    training = torch.arange(count)
    held_out = training[:0]
    if "trajectory" in rows:
        trajectories = rows["trajectory"].unique()
        if len(trajectories) >= 5:
            sampled = trajectories[torch.randperm(len(trajectories))[:max(1, len(trajectories) // 5)]]
            holdout_mask = torch.isin(rows["trajectory"], sampled)
            training, held_out = training[~holdout_mask], training[holdout_mask]
    model = BigramSelector(args.rank)
    sparse = torch.optim.SparseAdam([model.left.weight, model.right.weight], lr=args.lr)
    dense = torch.optim.Adam([*model.hidden.parameters(),
                              model.log_unigram_scale, model.log_bigram_scale], lr=args.lr)
    validation = {key: value[held_out] for key, value in rows.items()}
    if len(held_out):
        teacher = (validation["teacher_logits"].float() / args.temperature).softmax(dim=-1)
        baseline = float(F.kl_div(validation["draft_logits"].float().log_softmax(dim=-1), teacher, reduction="batchmean"))
        print(json.dumps(dict(held_out_rows=len(held_out), unigram_held_out_kl=baseline)), flush=True)
    best = float("inf")
    for epoch in range(args.epochs):
        losses = []
        for indices in training[torch.randperm(len(training))].split(args.batch_size):
            sparse.zero_grad()
            dense.zero_grad()
            loss = model.loss({key: value[indices] for key, value in rows.items()}, args.temperature)
            loss.backward()
            sparse.step()
            dense.step()
            losses.append((float(loss.detach()), len(indices)))
        metrics = dict(epoch=epoch + 1, rows=len(training), kl=sum(value * n for value, n in losses) / len(training))
        if len(held_out):
            with torch.no_grad():
                metrics["held_out_kl"] = float(model.loss(validation, args.temperature))
        quality = metrics.get("held_out_kl", metrics["kl"])
        if quality < best:
            best = quality
            temporary = args.output.with_suffix(".tmp")
            torch.save(dict(rank=args.rank, head_hashes=packet["head_hashes"], state=model.state_dict()), temporary)
            temporary.replace(args.output)
        print(json.dumps(metrics), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=20261209)
    train(parser.parse_args())
