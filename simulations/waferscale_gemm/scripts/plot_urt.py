#!/usr/bin/env python3
"""Plot average directed-link utilization from a waferscale URT run."""

import argparse
import math
import re
from collections import Counter
from pathlib import Path
from statistics import mean


SIM_OUTPUT = Path(__file__).resolve().parents[1] / 'runs'
BIN_WIDTH = 2.5


def read_rows(path):
    """Yield integer fields from each line of a PopNet trace."""
    with path.open() as trace:
        for line in trace:
            if line.strip():
                yield tuple(map(int, line.split()))


def link_utilization(run):
    """Return one utilization percentage per directed link in a saved mesh run."""
    topology = (run / 'cfg' / 'topology.gv').read_text()
    edges = [(int(src), int(dst)) for src, dst in re.findall(r'(\d+)\s*--\s*(\d+)', topology)]
    if not edges or re.search(r'\bweight\s*=', topology):
        raise ValueError('expected a mesh with uniform link weights')
    nodes = sorted({node for edge in edges for node in edge})
    distance = {(src, dst): 0 if src == dst else math.inf for src in nodes for dst in nodes}
    next_hop = {}
    flit_count = Counter()
    for src, dst in edges:
        distance[src, dst] = distance[dst, src] = 1
        next_hop[src, dst], next_hop[dst, src] = dst, src
        flit_count[src, dst] = flit_count[dst, src] = 0

    # Match the strict Floyd–Warshall tie-break in PopNet's graph routing.
    for via in nodes:
        for src in nodes:
            for dst in nodes:
                cost = distance[src, via] + distance[via, dst]
                if cost < distance[src, dst]:
                    distance[src, dst] = distance[dst, src] = cost
                    next_hop[src, dst], next_hop[dst, src] = next_hop[src, via], next_hop[dst, via]

    packets = Counter()
    first, last = math.inf, -math.inf
    for cycle, src, dst, _, _, _, delay in read_rows(run / 'delayInfo.txt'):
        packets[cycle, src, dst] += 1
        first = min(first, cycle)
        last = max(last, cycle + delay)
    sizes = set()
    bench_packets = Counter()
    for _, _, src, dst, size, _ in read_rows(run / 'bench.txt'):
        sizes.add(size)
        bench_packets[src, dst] += 1
    completed = Counter()
    for (_, src, dst), count in packets.items():
        completed[src, dst] += count
    if not packets or completed != bench_packets or len(sizes) != 1:
        raise ValueError('expected a complete URT replay with a fixed packet size')
    size = sizes.pop()

    observed = Counter()
    for cycle, _, src, dst, count, _ in read_rows(run / 'pacCountInfo.txt'):
        observed[cycle, src, dst] += count
    expected = {}
    for (cycle, src, dst), count in packets.items():
        if src == dst or not math.isfinite(distance[src, dst]):
            raise ValueError(f'invalid route {src} -> {dst}')
        expected[cycle, src, dst] = count * size * distance[src, dst]
        while src != dst:
            hop = next_hop[src, dst]
            flit_count[src, hop] += count * size
            src = hop
    if observed != expected:
        raise ValueError('flit-hop counts do not match the packet trace')
    cycles = last - first + 1
    return [100 * count / cycles for count in flit_count.values()]


def plot_utilization(rates, output):
    """Save a histogram of utilization percentages with the mean marked."""
    from PIL import Image, ImageDraw, ImageFont

    bins = Counter(int(rate / BIN_WIDTH) for rate in rates)
    x_max = max(30, (max(bins) // 2 + 1) * 5)
    y_max = max(bins.values())
    image = Image.new('RGB', (940, 535), '#f8fafc')
    draw = ImageDraw.Draw(image)
    ink, muted, accent = '#142538', '#465b6c', '#a33821'

    def label(x, y, value, size=19, color=ink, bold=False, anchor='lt'):
        face = 'DejaVuSans-Bold.ttf' if bold else 'DejaVuSans.ttf'
        font = ImageFont.truetype(face, size)
        draw.text((x, y), value, font=font, fill=color, anchor=anchor)

    def x(rate):
        return 78 + 810 * rate / x_max

    def y(count):
        return 434 - 264 * count / y_max

    label(34, 29, 'Directed-link utilization', 33, bold=True)
    label(34, 76, f'Waferscale URT  •  {len(rates)} directed links  •  {BIN_WIDTH:g} percentage-point bins', color=muted)
    label(78, 125, 'Directed links')
    y_step = math.ceil(y_max / 6)
    for tick in range(0, y_max + 1, y_step):
        draw.line((x(0), y(tick), x(x_max), y(tick)), fill='#d5dee7', width=2)
        label(63, y(tick), str(tick), 17, muted, anchor='rm')
    for index, count in bins.items():
        draw.rectangle((x(index * BIN_WIDTH) + 2, y(count),
                        x((index + 1) * BIN_WIDTH) - 2, y(0) - 1), fill='#277a9e')
    for tick in range(0, x_max + 1, 5 if x_max <= 50 else 10):
        label(x(tick), 455, str(tick), 17, muted, anchor='mt')
    label(483, 492, 'Average link utilization (%)', 20, anchor='mt')

    average = mean(rates)
    marker = x(average)
    for top in range(151, 434, 15):
        draw.line((marker, top, marker, min(top + 8, 434)), fill=accent, width=4)
    label(min(marker + 11, 744), 129, f'Mean {average:.2f}%', 20, accent, bold=True)
    image.save(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path, nargs='?', help='run directory (default: newest timestamped run)')
    parser.add_argument('-o', '--output', type=Path, help='PNG path (default: utilization.png in the run directory)')
    args = parser.parse_args()
    run = args.run
    try:
        run = run or max(
            (path for path in SIM_OUTPUT.iterdir()
             if path.is_dir() and re.fullmatch(r'\d{2}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}\..+', path.name)),
            key=lambda path: (path.name.split('.')[0], path.stat().st_mtime_ns, path.name),
            default=None,
        )
        if run is None:
            parser.error(f'no timestamped run directories in {SIM_OUTPUT}')
        output = args.output or run / 'utilization.png'
        plot_utilization(link_utilization(run), output)
    except (ImportError, OSError, ValueError) as exc:
        parser.error(f'{run}: {exc}' if run is not None else str(exc))
    print(output)


if __name__ == '__main__':
    main()
