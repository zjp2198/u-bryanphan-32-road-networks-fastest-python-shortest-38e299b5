"""Shortest paths from dispatch hubs across up to 32 road networks.

Ranking is CPU time among entries passing every hidden test, so the
work is arranged to spend it where it counts:

* the whole input is split once and converted with a lazy ``map``,
  consumed map by map, so no list of every integer is ever built;
* roads are packed into single integers, ``(v << 20) | w`` (a road's
  length is at most 10^6 < 2^20), in per-node adjacency lists;
  self-loops are dropped, since a road from a node to itself can
  never shorten that node's distance;
* on a dense map (more roads than node pairs) parallel roads are
  first reduced to the shortest of each pair with a dict per node,
  so the search relaxes each pair once instead of every parallel
  road;
* the search is one multi-source Dijkstra from all hubs at once.
  When the longest road is short (at most 1024, and at most 256
  unless the map is at least twice as many roads as nodes), tentative
  distances repeat a lot, so nodes are grouped in buckets keyed by
  distance and the heap holds each distinct distance once; a
  zero-length road simply recreates the current distance's bucket.
  Otherwise heap entries are packed integers, ``(distance << 13) |
  node`` (nodes number below 8192). Either way an outdated entry is
  recognised because its distance no longer matches the node's best,
  reachable nodes and their distance sum are accumulated as nodes
  settle, and the search stops as soon as every node has settled.

Reads /input/<id>.in and writes /output/<id>.out in the grader
(MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR when set), stdin/stdout
locally. Standard library only, deterministic.
"""

from _heapq import heapify, heappop, heappush
from itertools import islice
from os import environ, listdir, makedirs
from sys import stdin, stdout

INF = 1 << 62


def solve(data):
    it = map(int, data.split())
    out = []
    push = heappush
    pop = heappop
    for _ in range(next(it)):
        n = next(it)
        m = next(it)
        s = next(it)
        hubs = list(islice(it, s))
        adj = [[] for _ in range(n)]
        wmax = 0
        if m:
            edges = islice(it, 3 * m)
            if m > n * n:
                # Dense: keep only the shortest road of each pair.
                best = [{} for _ in range(n)]
                for u, v, w in zip(edges, edges, edges):
                    if u != v:
                        row = best[u]
                        old = row.get(v)
                        if old is None or w < old:
                            row[v] = w
                        if w > wmax:
                            wmax = w
                for u in range(n):
                    adj[u] = [(v << 20) | w for v, w in best[u].items()]
            else:
                for u, v, w in zip(edges, edges, edges):
                    if u != v:
                        adj[u].append((v << 20) | w)
                    if w > wmax:
                        wmax = w
        dist = [INF] * n
        count = 0
        total = 0
        if wmax <= 256 or (wmax <= 1024 and m >= 2 * n):
            # Bucket queue: the heap holds distinct distances, each
            # bucket the nodes tentatively at that distance.
            buckets = {0: list(hubs)}
            for h in hubs:
                dist[h] = 0
            heap = [0]
            get_bucket = buckets.get
            pop_bucket = buckets.pop
            while heap:
                d = pop(heap)
                bucket = pop_bucket(d, None)
                if bucket is None:
                    continue
                for u in bucket:
                    if dist[u] != d:
                        continue
                    count += 1
                    total += d
                    for p in adj[u]:
                        v = p >> 20
                        nd = d + (p & 1048575)
                        if nd < dist[v]:
                            dist[v] = nd
                            lst = get_bucket(nd)
                            if lst is None:
                                buckets[nd] = [v]
                                push(heap, nd)
                            else:
                                lst.append(v)
                if count == n:
                    break
        else:
            heap = []
            for h in hubs:
                dist[h] = 0
                heap.append(h)
            heapify(heap)
            while heap:
                e = pop(heap)
                d = e >> 13
                u = e & 8191
                if d != dist[u]:
                    continue
                count += 1
                total += d
                if count == n:
                    break
                for p in adj[u]:
                    v = p >> 20
                    nd = d + (p & 1048575)
                    if nd < dist[v]:
                        dist[v] = nd
                        push(heap, (nd << 13) | v)
        out.append(f"{count} {total}")
    return "\n".join(out) + "\n"


def main():
    in_dir = environ.get("MAKEFUN_INPUT_DIR") or "/input"
    out_dir = environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    try:
        names = listdir(in_dir)
    except OSError:
        names = []
    if names:
        name = names[0]
        with open(in_dir + "/" + name, "rb") as fh:
            data = fh.read()
        makedirs(out_dir, exist_ok=True)
        out = name[:-3] + ".out" if name.endswith(".in") else name + ".out"
        with open(out_dir + "/" + out, "w") as fh:
            fh.write(solve(data))
    else:
        stdout.write(solve(stdin.buffer.read()))


if __name__ == "__main__":
    main()
