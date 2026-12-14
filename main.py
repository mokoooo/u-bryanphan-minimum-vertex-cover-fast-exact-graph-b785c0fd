"""Exact minimum vertex cover for batches of small graphs (N <= 40).

Minimum vertex cover = N - (maximum independent set size), and a maximum
independent set of G is a maximum clique of the complement graph.  Each graph
is reduced (isolated / leaf vertices), split into connected components, and
each remaining component is solved either by Koenig's theorem (bipartite
components, via Hopcroft-Karp maximum matching) or with a Tomita-style MCQ
branch-and-bound on the complement graph: greedy colouring of the candidate
set gives the
upper bound, vertices are branched on in reverse colour order.  Sparse and
medium components are first relabelled so labels increase with degree,
which makes the colouring start from high-complement-degree vertices and
shrinks the search tree severalfold.  All sets are Python-int bitmasks, so
the inner loops are mostly bigint ANDs.

Reads the single .in file in the input directory (MAKEFUN_INPUT_DIR, else
/input) and writes <id>.out into the output directory (MAKEFUN_OUTPUT_DIR,
else /output).  With no .in file but MAKEFUN_OUTPUT_DIR set (preflight
sandbox), stdin is solved into output.out there; otherwise (local use) it
falls back to stdin -> stdout.
"""

import os
import sys


def max_clique_complement(adj_c, cand, best):
    """Size of a maximum clique in the complement graph, restricted to the
    candidate mask `cand`.  adj_c[v] is v's neighbourhood in the complement.
    `best` is a lower bound (size of a clique already known)."""
    # Expand is recursive; keep everything in locals for speed.
    def expand(size, p, adj_c=adj_c):
        nonlocal best
        # Greedy colouring of p: colour classes are independent sets in the
        # complement (cliques in the original graph), so the colour number
        # of a vertex bounds how much the clique can still grow through it.
        order = []
        colours = []
        order_append = order.append
        colours_append = colours.append
        colour = 0
        uncoloured = p
        while uncoloured:
            colour += 1
            avail = uncoloured
            while avail:
                lsb = avail & -avail
                v = lsb.bit_length() - 1
                order_append(v)
                colours_append(colour)
                uncoloured ^= lsb
                avail &= ~(lsb | adj_c[v])
        # Branch on vertices in reverse colour order.
        for i in range(len(order) - 1, -1, -1):
            if size + colours[i] <= best:
                return
            v = order[i]
            new_p = p & adj_c[v]
            if new_p:
                expand(size + 1, new_p)
            elif size + 1 > best:
                best = size + 1
            p ^= 1 << v

    expand(0, cand)
    return best


def bipartite_alpha(adj, mask):
    """Maximum independent set size if the (connected) subgraph induced by
    `mask` is bipartite, else None.  By Koenig's theorem the minimum vertex
    cover of a bipartite graph equals its maximum matching size, found here
    with Hopcroft-Karp.  Non-bipartite graphs are usually rejected within
    the first two BFS layers, so checking every component is cheap."""
    # Bitset BFS 2-colouring.
    start = mask & -mask
    left, right = start, 0
    frontier, in_left = start, True
    while frontier:
        nbrs = 0
        f = frontier
        while f:
            lsb = f & -f
            nbrs |= adj[lsb.bit_length() - 1]
            f ^= lsb
        nbrs &= mask
        if in_left:
            if nbrs & left:
                return None
            new = nbrs & ~right
            right |= new
        else:
            if nbrs & right:
                return None
            new = nbrs & ~left
            left |= new
        frontier, in_left = new, not in_left
    # Maximum matching, augmenting from the smaller side.
    if left.bit_count() > right.bit_count():
        left, right = right, left
    left_verts = []
    m = left
    while m:
        lsb = m & -m
        left_verts.append(lsb.bit_length() - 1)
        m ^= lsb
    nbrs = {}
    for u in left_verts:
        lst = []
        mm = adj[u] & right
        while mm:
            lsb = mm & -mm
            lst.append(lsb.bit_length() - 1)
            mm ^= lsb
        nbrs[u] = lst
    left_verts.sort(key=lambda u: len(nbrs[u]))
    n = len(adj)
    pair_u = [-1] * n
    pair_v = [-1] * n
    dist = [0] * n
    matching = 0
    while True:
        queue = []
        for u in left_verts:
            if pair_u[u] == -1:
                dist[u] = 0
                queue.append(u)
            else:
                dist[u] = -1
        found = False
        head = 0
        while head < len(queue):
            u = queue[head]
            head += 1
            for w in nbrs[u]:
                pu = pair_v[w]
                if pu == -1:
                    found = True
                elif dist[pu] == -1:
                    dist[pu] = dist[u] + 1
                    queue.append(pu)
        if not found:
            return mask.bit_count() - matching

        def dfs(u):
            for w in nbrs[u]:
                pu = pair_v[w]
                if pu == -1 or (dist[pu] == dist[u] + 1 and dfs(pu)):
                    pair_u[u] = w
                    pair_v[w] = u
                    return True
            dist[u] = -1
            return False

        for u in left_verts:
            if pair_u[u] == -1 and dfs(u):
                matching += 1


def greedy_independent(adj, mask, order):
    """Size of a greedy independent set taking vertices in `order`."""
    taken = 0
    blocked = 0
    for v in order:
        bit = 1 << v
        if mask & bit and not blocked & bit:
            taken += 1
            blocked |= bit | adj[v]
    return taken


def alpha(adj, mask, adj_c_cache=None):
    """Maximum independent set size of the subgraph induced by `mask`.

    `adj_c_cache` is a one-element list holding the complement adjacency,
    built lazily on first use by the MCQ path (and shared across recursive
    component calls) so bipartite / reduction-solved graphs never pay for
    complement construction."""
    if adj_c_cache is None:
        adj_c_cache = [None]
    total = 0
    while mask:
        # --- reductions: isolated vertices and leaves -------------------
        # An isolated vertex is always in some maximum independent set.
        # A leaf is too (swap its neighbour for the leaf), so take the leaf
        # and delete leaf + neighbour.
        reduced = True
        while reduced and mask:
            reduced = False
            m = mask
            while m:
                lsb = m & -m
                m ^= lsb
                if not mask & lsb:
                    continue  # already deleted by an earlier reduction
                v = lsb.bit_length() - 1
                nbrs = adj[v] & mask
                if not nbrs:
                    total += 1
                    mask ^= lsb
                    reduced = True
                elif nbrs & (nbrs - 1) == 0:  # exactly one neighbour
                    total += 1
                    mask &= ~(lsb | nbrs)
                    reduced = True
        if not mask:
            break
        # --- split into connected components ----------------------------
        lsb = mask & -mask
        comp = lsb
        frontier = lsb
        while frontier:
            nxt = 0
            f = frontier
            while f:
                b = f & -f
                nxt |= adj[b.bit_length() - 1]
                f ^= b
            frontier = nxt & mask & ~comp
            comp |= frontier
        if comp != mask:
            return (total + alpha(adj, comp, adj_c_cache)
                    + alpha(adj, mask ^ comp, adj_c_cache))
        # --- one component left -----------------------------------------
        bip = bipartite_alpha(adj, mask)
        if bip is not None:
            total += bip
            break
        verts = []
        m = mask
        while m:
            lsb = m & -m
            verts.append(lsb.bit_length() - 1)
            m ^= lsb
        degrees = [(adj[v] & mask).bit_count() for v in verts]
        # Order by degree; ties are broken by a fixed pseudo-random hash of
        # the label.  For regular graphs (circulant and other symmetric
        # instances) this breaks the label symmetry that otherwise makes
        # the colouring bound very weak.
        by_degree = [v for _, _, v in sorted(
            (d, (v * 2654435761) & 0xFFFFFFFF, v)
            for d, v in zip(degrees, verts))]
        # Lower bound: greedy independent set, low degree first (packs in
        # more vertices).
        best = greedy_independent(adj, mask, by_degree)
        # Relabelling the component so labels increase with degree makes
        # the colouring (which picks the lowest set bit first) start from
        # high-complement-degree vertices; measured to cut the search tree
        # roughly threefold on sparse/medium graphs.  It costs one pass
        # over the component's edges, so dense components (average degree
        # over 13, or over 16 for regular ones) keep the global labels, as
        # do small regular components and components whose labels already
        # increase with degree.
        k = len(verts)
        regular = min(degrees) == max(degrees)
        if sum(degrees) <= (16 if regular else 13) * k and (
                k >= 28 if regular else degrees != sorted(degrees)):
            pos = [0] * len(adj)
            for new, old in enumerate(by_degree):
                pos[old] = new
            local_adj = [0] * k
            for old in verts:
                nbrs = adj[old] & mask & ~((1 << (old + 1)) - 1)
                po = pos[old]
                bit_po = 1 << po
                acc = local_adj[po]
                while nbrs:
                    lsb = nbrs & -nbrs
                    pv = pos[lsb.bit_length() - 1]
                    acc |= 1 << pv
                    local_adj[pv] |= bit_po
                    nbrs ^= lsb
                local_adj[po] = acc
            full_local = (1 << k) - 1
            local_adj_c = [full_local ^ (1 << v) ^ local_adj[v]
                           for v in range(k)]
            total += max_clique_complement(local_adj_c, full_local, best)
        else:
            if adj_c_cache[0] is None:
                full = (1 << len(adj)) - 1
                adj_c_cache[0] = [full ^ (1 << v) ^ adj[v]
                                  for v in range(len(adj))]
            total += max_clique_complement(adj_c_cache[0], mask, best)
        mask = 0
    return total


BITS = [1 << i for i in range(40)]


def solve(data):
    nums = list(map(int, data.split()))
    if not nums:
        return ""
    pos = 1
    out = []
    bits = BITS
    for _ in range(nums[0]):
        n = nums[pos]
        m = nums[pos + 1]
        pos += 2
        adj = [0] * n
        # Duplicate edges are harmless: setting a bit twice is a no-op.
        it = iter(nums[pos:pos + 2 * m])
        for u, v in zip(it, it):
            adj[u] |= bits[v]
            adj[v] |= bits[u]
        pos += 2 * m
        full = (1 << n) - 1
        out.append(str(n - alpha(adj, full)))
    return "\n".join(out) + "\n"


def main():
    input_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    output_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    try:
        names = os.listdir(input_dir)
    except OSError:
        names = []
    infile = None
    for name in sorted(names):
        if name.endswith(".in"):
            infile = name
            break
    if infile is not None:
        with open(os.path.join(input_dir, infile), "rb") as fh:
            result = solve(fh.read())
        out_name = infile[:-3] + ".out"
    elif os.environ.get("MAKEFUN_OUTPUT_DIR"):
        # Grading-like sandbox (kit preflight) with an empty input dir:
        # solve whatever stdin carries into a fixed-name output file so the
        # run still leaves a deterministic artifact in the output dir.
        result = solve(sys.stdin.buffer.read())
        out_name = "output.out"
    else:
        sys.stdout.write(solve(sys.stdin.buffer.read()))
        return
    try:
        os.makedirs(output_dir, exist_ok=True)
    except OSError:
        pass
    out_path = os.path.join(output_dir, out_name)
    with open(out_path, "w") as fh:
        fh.write(result)
    # The grader may read outputs as a different user than this process;
    # ensure world-readable regardless of umask (e.g. 0o007 -> 0o660).
    try:
        os.chmod(out_path, 0o644)
    except OSError:
        pass


if __name__ == "__main__":
    main()
