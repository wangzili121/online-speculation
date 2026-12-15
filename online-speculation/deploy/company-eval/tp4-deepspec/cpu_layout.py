"""Partition the effective host affinity without splitting SMT siblings."""
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path


def parse(value):
    result = set()
    for part in value.split(","):
        first, _, last = part.partition("-")
        result.update(range(int(first), int(last or first) + 1))
    return result


def split(nodes, siblings, overrides):
    available = set.union(*nodes)
    if any(overrides):
        groups = list(map(parse, overrides))
    elif len(nodes) % 2 == 0:
        half = len(nodes) // 2
        groups = [set.union(*nodes[:half]), set.union(*nodes[half:])]
    else:
        groups = [set(), set()]
        for node in nodes:
            for i, core in enumerate(sorted({tuple(sorted(siblings[c])) for c in node})):
                groups[i % 2].update(core)
    a, b = groups
    if not a or not b or not (a | b) <= available or any(siblings[c] & b for c in a):
        raise ValueError("Set both TP4_CPUSET_0123 and TP4_CPUSET_4567 to disjoint available physical cores")
    return groups


def order_nodes(nodes, snapshot, pci, distances=None):
    """Order by proximity to NPU groups, including machines with reverse PCI numbering."""
    devices = re.findall(r"^\|\s*(\d+)\s+910[^|]*\|[^\n]*\n\|\s*\d+\s*\|\s*([0-9a-f:.]+)",
                         snapshot, re.I | re.M)
    if {int(n) for n, _ in devices} != set(range(8)) or len(devices) != 8:
        raise ValueError("Cannot map eight NPU PCI addresses. Set both TP4_CPUSET overrides")
    local = [set(), set()]
    for card, address in devices:
        node = int((pci / address.lower() / "numa_node").read_text())
        if node >= 0:
            local[int(card) // 4].add(node)
    if not all(local) or local[0] & local[1]:
        return sorted(nodes)

    def proximity(node):
        def distance(n):
            if distances and n in nodes:
                return distances[node][nodes.index(n)]
            return abs(node - n)
        return min(map(distance, local[0])) - min(map(distance, local[1]))

    return sorted(nodes, key=lambda n: (proximity(n), n))


def main():
    root = Path("/sys/devices/system")
    allowed = os.sched_getaffinity(0)
    overrides = [os.getenv("TP4_CPUSET_" + g, "") for g in ("0123", "4567")]
    by_id = {int(p.parent.name[4:]): parse(p.read_text().strip()) & allowed
             for p in (root / "node").glob("node[0-9]*/cpulist")}
    ids = sorted(n for n in by_id if by_id[n])
    if ids and len(ids) % 2 == 0 and not any(overrides):
        smi = shutil.which("npu-smi") or "/usr/local/sbin/npu-smi"
        snapshot = subprocess.check_output([smi, "info"], text=True, timeout=15)
        distances = {}
        if len(by_id) == len(ids):
            for n in ids:
                path = root / f"node/node{n}/distance"
                if path.is_file():
                    distances[n] = list(map(int, path.read_text().split()))
        if len(distances) != len(ids) or any(len(d) != len(ids) for d in distances.values()):
            distances = {}
        ids = order_nodes(ids, snapshot, Path("/sys/bus/pci/devices"), distances)
    nodes = [by_id[n] for n in ids] or [allowed]
    siblings = {c: parse((root / f"cpu/cpu{c}/topology/thread_siblings_list").read_text().strip()) & allowed
                for c in allowed}
    groups = split(nodes, siblings, overrides)
    for name, cpus in zip(("0123", "4567"), groups):
        if sys.argv[1] == name:
            print(",".join(map(str, sorted(cpus))))
            return
    raise ValueError("Expected group 0123 or 4567")


if __name__ == "__main__":
    main()
