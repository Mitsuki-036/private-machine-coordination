"""Reported three-lane network experiments. All event times are seconds."""

from dataclasses import dataclass, replace
from functools import lru_cache
from heapq import heappop, heappush
from typing import NamedTuple
import numpy as np
from numba import njit
from behavior import profiles

SHORT, LONG, T, H = 2.7, 7.8, 3.6, 1.2
POLICIES = {"F": 0, "A": 1, "B": 2, "C": 3}
TOL, INF = 1e-9, np.inf


@dataclass(frozen=True)
class Network:
    W: int
    horizon: float
    role: np.ndarray
    route: np.ndarray
    source: np.ndarray
    short: np.ndarray
    uniforms: np.ndarray
    donor: np.ndarray
    link: np.ndarray


def generate_network(
    seed, L=4, W=16, load=0.6, machine_share=2 / 3, mix=0.5, batches=12, source_jitter=0.0
):
    """Each entry lane receives a fixed number of independent three-job pulses
    at uniform random times, the conditional distribution of Poisson epochs.
    The reference capacity is serial work at one node (seconds of occupancy).
    Transition graphs have a straight edge and two alternative neighbors.
    """
    if (
        min(L, W, batches) < 1
        or load <= 0
        or source_jitter < 0
        or not 0 <= mix <= 1
        or not 0 <= machine_share <= 1
    ):
        raise ValueError("invalid network dimensions, load, mix or machine share")
    topo, demand, service, identity, action, types, jitter = [
        np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(7)
    ]
    n = 3 * W * batches
    ref = machine_share * ((0.25 * SHORT + 0.75 * LONG + T) / 2) + (1 - machine_share) * H
    horizon = 3 * batches * ref / load
    source = np.repeat(demand.uniform(0, horizon, size=n // 3), 3)
    if source_jitter:
        source += jitter.uniform(0, source_jitter, n)
    role_u = identity.random(n)
    role = np.where(role_u >= machine_share, 2, role_u >= machine_share / 2).astype(np.int8)
    route = np.empty((L, n), dtype=np.int32)
    route[0] = np.repeat(np.arange(W, dtype=np.int32), 3 * batches)
    link = np.empty((L - 1, W, 3), np.int32)
    lanes = np.arange(W)
    for d in range(1, L):
        labels = lanes
        offsets = (1, -1)
        link[d - 1, :, 0] = lanes
        for k, shift in enumerate(offsets, 1):
            link[d - 1, labels, k] = np.roll(labels, shift)
        rand = demand.random(n)
        edge = (rand < mix).astype(np.int8) + (rand < mix / 2)
        route[d] = link[d - 1, route[d - 1], edge]
    short = service.random((L, n)) < 0.25
    uniforms = action.random((L, n, 4))
    donor = types.random((n, 3))
    return Network(W, horizon, role, route, source, short, uniforms, donor, link)


def reference_work(share):
    return share * (0.25 * SHORT + 0.75 * LONG + T) / 2 + (1 - share) * H


@njit
def compatible(a, b):
    return (a == 0 and b == 2) or (a == 2 and b == 0)


@njit
def preferred(short, forecast, expect, alpha):
    if alpha <= 0:
        return int(short)
    obj = np.zeros(2)
    for plan in (0, 1):
        pg = forecast[1 - plan]
        for go in (0, 1):
            m, h = expect[int(short), plan, go]
            obj[plan] += (pg if go else 1 - pg) * (m + alpha * h)
    if abs(obj[0] - obj[1]) < TOL:
        return int(short)
    return int(obj[1] < obj[0])


@njit
def human_request(x, short, go, lag, eta):
    if go:
        return 0.0 if x else 6.0 + eta * lag
    if eta == 1.0:
        return 3.0 + lag
    if eta == 0.0:
        return 3.0
    # Scale excess *entry delay* over the earliest physically legal entry, including
    # the part of a restart that is hidden by an AV's ongoing crossing.
    floor = SHORT + T if x and short else (3.0 if x else T)
    if 3.0 + lag > floor:
        return floor + eta * (3.0 + lag - floor)
    return 3.0 + eta * lag


@dataclass
class Trace:
    arrivals: np.ndarray
    entries: np.ndarray
    ends: np.ndarray
    decisions: np.ndarray
    plans: np.ndarray
    choices: np.ndarray
    horizon: float

    def delay(self):
        return (self.entries - self.arrivals).sum(0)


class Inputs(NamedTuple):
    pol: int
    bank: np.ndarray
    donor: np.ndarray
    expect: np.ndarray
    forecast: np.ndarray
    alpha: float
    eta: float


def expected_starts(bank, eta=1.0, *, human_service=H, long_service=LONG):
    """Expected machine and human waits for both orders under pooled execution times."""
    wait_x, wait_y, restart = [6 * bank[:, i : i + 64].ravel() for i in (2, 66, 130)]
    out = np.zeros((2, 2, 2, 2))
    for short, service in enumerate((long_service, SHORT)):
        floor = SHORT + T if short else 3.0
        rx = np.where(3 + wait_x > floor, floor + eta * (3 + wait_x - floor), 3 + eta * wait_x)
        before = rx < service - TOL
        out[short, 0, 0] = T, (T + eta * (np.maximum(T, 3 + wait_y) - T)).mean()
        out[short, 0, 1] = T, (6 + eta * restart).mean()
        out[short, 1, 0] = (
            np.where(before, np.maximum(service, rx + human_service), service).mean(),
            np.where(before, rx, np.maximum(rx, service + T)).mean(),
        )
        out[short, 1, 1] = max(service, human_service), 0.0
    return out


@lru_cache(None)
def bank_for(arm, model):
    if model == "M2" and arm != "F":
        return np.ascontiguousarray(profiles(arm), dtype=float)
    bank = np.zeros((1, 194))
    bank[0, :2] = [1, 0] if arm == "C" else [int(arm == "A")] * 2
    return bank


def inputs(w, case, model="M2", human_service=H, long_service=LONG, *, bank=None):
    repair = case.startswith("R")
    arm = "B" if repair or case == "FyB" else case[0]
    pol = POLICIES[arm]
    if bank is None:
        bank = bank_for(arm, model)
    donor = (w.donor[:, max(0, pol - 1)] * len(bank)).astype(np.int32)
    alpha = float(case in ("B1", "C1"))
    eta = 1.0
    forecast = np.zeros((len(donor), 2))
    expect = np.zeros((2, 2, 2, 2))
    if alpha:
        rng = np.random.default_rng(int(w.uniforms[0, 0, 3] * 2**52))
        history = rng.random((len(donor), 2, 8))
        forecast = ((history < bank[donor, :2, None]).sum(2) + 4 * bank[:, :2].mean(0)) / 12
        if arm != "C":
            forecast[:, 1] = forecast[:, 0]
        expect = expected_starts(bank, human_service=human_service, long_service=long_service)
    if repair:
        mask = int(case[1:])
        pol = 3
        bank = bank.copy()
        if mask & 1:
            bank[:, 0] = 1.0
        if mask & 2:
            bank[:, 1] = 0.0
        eta = float(not (mask & 4))
    return Inputs(0 if case == "FyB" else pol, bank, donor, expect, forecast, alpha, eta)


@njit
def decide(pol, short, h, donors, u, bank, expect, forecast, alpha, eta):
    slot = donors[h]
    x = preferred(short, forecast[h], expect, alpha) if pol >= 2 else 0
    p = bank[slot, 1 - int(x) if pol == 3 else 0]
    go = u[h, 0] < p
    if pol == 1:
        x = int(go)
    cat = 0 if x else (2 if go else 1)
    lag = 6 * bank[slot, 2 + 64 * cat + int(u[h, 1] * 64)]
    return x, go, human_request(x, short, go, lag, eta)


@njit
def serve(
    nnodes,
    ids,
    ptr,
    supply,
    feedptr,
    arr,
    role,
    service,
    short,
    donor,
    u,
    bank,
    pol,
    expect,
    forecast,
    alpha,
    eta,
    reverse,
    reservoir,
    enter,
    end,
    decision,
    plan,
    choice,
):
    """Physical lane occupancy, joint order and currently ready heads are the only locks.
    Ready heads reserve the next compatible clearance by age. Both east lanes may
    fill a gap if their occupation ends by that clearance. Unobserved human restart
    times never reserve the road in advance. Only a committed machine order does.
    """
    for node in range(nnodes):
        cur = ptr[3 * node : 3 * node + 3].copy()
        stop = ptr[3 * node + 1 : 3 * node + 4]
        total = stop[2] - cur[0]
        if total == 0:
            continue
        feed = feedptr[node]
        if reservoir:
            top = feedptr[node + 1]
            for i in range(feed, min(feed + reservoir, top)):
                arr[supply[i]] = 0.0
            feed = min(feed + reservoir, top)
        active = np.full(3, -1, np.int64)
        until = np.zeros(3)
        committed = np.full(3, -1, np.int64)
        release = np.zeros(3)
        head = np.empty(3, np.int64)
        ready = np.empty(3)
        clear = np.empty(3)
        rank = np.empty(3, np.int64)
        now = 0.0
        admitted = 0
        while admitted < total:
            for r in range(3):
                if active[r] >= 0 and until[r] <= now + TOL:
                    active[r] = -1
                    if reservoir and feed < feedptr[node + 1]:
                        arr[supply[feed]] = now
                        feed += 1
            triple = True
            for r in range(3):
                h = ids[cur[r]] if cur[r] < stop[r] else -1
                head[r] = h
                ready[r] = max(arr[h], release[r] if committed[r] >= 0 else 0.0) if h >= 0 else INF
                if h < 0 or ready[r] > now + TOL or active[r] >= 0 or committed[r] >= 0:
                    triple = False
            if triple:
                m, h = head[0], head[2]
                x, g, request = decide(pol, short[m], h, donor, u, bank, expect, forecast, alpha, eta)
                for r in range(3):
                    committed[r] = head[r]
                    decision[head[r]] = now
                release[0] = now + (0.0 if x else T)
                release[1] = now + (service[m] if x else 0.0)
                release[2] = now + request
                plan[h] = x + 2 * int(short[m])
                choice[h] = int(g)
                for r in range(3):
                    ready[r] = release[r]
            # Ready promised heads precede ordinary heads. Original same-time priority
            # AV2, AV1, H applies within a trio under both ordinary tie conventions.
            for r in range(3):
                rank[r] = 0
                for q in range(3):
                    if q == r:
                        continue
                    due_q = ready[q] <= now + TOL
                    due_r = ready[r] <= now + TOL
                    pq = committed[q] >= 0
                    pr = committed[r] >= 0
                    tie_q = (0 if q == 1 else (1 if q == 0 else 2)) if pq or not reverse else q
                    tie_r = (0 if r == 1 else (1 if r == 0 else 2)) if pr or not reverse else r
                    if due_q != due_r:
                        first = due_q
                    elif pq != pr:
                        first = pq
                    elif abs(ready[q] - ready[r]) > TOL:
                        first = ready[q] < ready[r]
                    else:
                        first = tie_q < tie_r
                    if first:
                        rank[r] += 1
            started = False
            for order in range(3):
                r = 0 if rank[0] == order else (1 if rank[1] == order else 2)
                j = head[r]
                if j < 0 or ready[r] > now + TOL:
                    continue
                for q in range(3):
                    clear[q] = now
                    for k in range(3):
                        if not compatible(q, k):
                            clear[q] = max(clear[q], until[k])
                if clear[r] > now + TOL:
                    continue
                exit_at = now + service[j]
                blocked = False
                for q in range(3):
                    if q == r or head[q] < 0 or compatible(r, q):
                        continue
                    # A still pending participant can intentionally use its own X window.
                    # Other arrivals may fill either side of the machine reservation.
                    machine_promise = q != 2 and committed[q] >= 0 and committed[r] < 0
                    older_ready = rank[q] < order and ready[q] <= now + TOL and active[q] < 0
                    if (machine_promise or older_ready) and exit_at > max(clear[q], ready[q]) + TOL:
                        blocked = True
                        break
                if blocked:
                    continue
                enter[j] = now
                end[j] = exit_at
                active[r] = j
                until[r] = exit_at
                committed[r] = -1
                cur[r] += 1
                admitted += 1
                started = True
                # Reassess all ranks and locks after each physical admission.
                break
            if started:
                continue
            nxt = INF
            for r in range(3):
                if active[r] >= 0 and until[r] > now + TOL:
                    nxt = min(nxt, until[r])
                if ready[r] > now + TOL:
                    nxt = min(nxt, ready[r])
            if not np.isfinite(nxt):
                raise RuntimeError("no physical event can release the pending heads")
            now = nxt


def crossed(w, x, reservoir=0, reverse=False, *, human_service=H, long_service=LONG):
    """Staged V2 replay. A welfare planner needs costs for the supplied service durations."""
    expect = x.expect
    L, n = w.route.shape
    arr, start, end, decision = [np.empty((L, n)) for _ in range(4)]
    decision.fill(np.nan)
    plan, go = [np.full((L, n), -1, np.int8) for _ in range(2)]
    jobs = np.arange(n)
    source, horizon = w.source, w.horizon
    for d, lane in enumerate(w.route):
        sat = reservoir if d == 0 else 0
        arr[d] = INF if sat else source
        svc = np.where(
            w.role == 2,
            human_service,
            np.where(w.role == 1, T, np.where(w.short[d], SHORT, long_service)),
        )
        key = 3 * lane + w.role
        order = np.lexsort((jobs, arr[d], key))
        ptr = np.r_[0, np.bincount(key, minlength=3 * w.W).cumsum()].astype(np.int64)
        supply = np.argsort(lane, kind="stable") if sat else jobs
        feed = ptr[::3].copy()
        serve(
            w.W,
            order,
            ptr,
            supply,
            feed,
            arr[d],
            w.role,
            svc,
            w.short[d],
            x.donor,
            w.uniforms[d],
            x.bank,
            x.pol,
            expect,
            x.forecast,
            x.alpha,
            x.eta,
            reverse,
            sat,
            start[d],
            end[d],
            decision[d],
            plan[d],
            go[d],
        )
        if sat:
            horizon = min(arr[d, supply[feed[k + 1] - 1]] for k in range(w.W))
        source = end[d]
    return Trace(arr, start, end, decision, plan, go, horizon)


@njit
def append_job(first, last, link, lane, j):
    if first[lane] < 0:
        first[lane] = j
    else:
        link[last[lane]] = j
    last[lane] = j
    link[j] = -1


@njit
def take_job(first, last, link, lane):
    j = first[lane]
    first[lane] = link[j]
    if first[lane] < 0:
        last[lane] = -1
    link[j] = -1
    return j


@njit
def pick_ready(head, ready, committed, active, until, d, service, now, reverse):
    """V2 priorities, allowing both compatible lanes to fill a promised clearance."""
    rank = np.zeros(3, np.int64)
    clear = np.full(3, now)
    for r in range(3):
        for q in range(3):
            if not compatible(r, q):
                clear[r] = max(clear[r], until[q])
            if q == r:
                continue
            due_q, due_r = ready[q] <= now + TOL, ready[r] <= now + TOL
            pq, pr = committed[q] >= 0, committed[r] >= 0
            if due_q != due_r:
                first = due_q
            elif pq != pr:
                first = pq
            elif abs(ready[q] - ready[r]) > TOL:
                first = ready[q] < ready[r]
            else:
                tq = (0 if q == 1 else (1 if q == 0 else 2)) if pq or not reverse else q
                tr = (0 if r == 1 else (1 if r == 0 else 2)) if pr or not reverse else r
                first = tq < tr
            if first:
                rank[r] += 1
    for order in range(3):
        r = 0 if rank[0] == order else (1 if rank[1] == order else 2)
        if head[r] < 0 or ready[r] > now + TOL or clear[r] > now + TOL:
            continue
        if any_active_conflict(r, active):
            continue
        exit_at = now + service[d, head[r]]
        blocked = False
        for q in range(3):
            if q == r or head[q] < 0 or compatible(r, q):
                continue
            promise = q != 2 and committed[q] >= 0 and committed[r] < 0
            older = rank[q] < order and ready[q] <= now + TOL and active[q] < 0
            if (promise or older) and exit_at > max(clear[q], ready[q]) + TOL:
                blocked = True
        if not blocked:
            return r
    return -1


@njit
def any_active_conflict(r, active):
    for lane in range(3):
        if active[lane] >= 0 and not compatible(r, lane):
            return True
    return False


@njit
def event_network(
    W, routes, role, source, external_order, short, uniforms, service, policies, mask, K, reverse
):
    """Blocking after service. A held vehicle physically occupies its crossing
    until a waiting place opens in the destination role lane. All completions
    at a tick offer before starts; downstream clearances settle upstream first.
    """
    L, n = routes.shape
    nodes = L * W
    lanes = 3 * nodes
    arr, start, end, dec = [np.full((L, n), np.nan) for _ in range(4)]
    plan, go = [np.full((L, n), -1, np.int8) for _ in range(2)]
    qfirst, qlast, ofirst, olast = [np.full(lanes, -1, np.int64) for _ in range(4)]
    link = np.full(n, -1, np.int64)
    offered_at = np.zeros(n)
    qlen = np.zeros(lanes, np.int64)
    peak = np.zeros(lanes, np.int64)
    active = np.full((nodes, 3), -1, np.int64)
    until = np.zeros((nodes, 3))
    committed = np.full((nodes, 3), -1, np.int64)
    due = np.zeros((nodes, 3))
    dirty = np.zeros(nodes, np.bool_)
    node_tick = np.full(nodes, INF)
    # Ties between physical completions are ordered by the exogenous job id.
    heap = [(INF, -1, -1, -1)]
    ext = 0
    exited = 0
    head = np.empty(3, np.int64)
    ready = np.empty(3)
    while exited < n:
        now = min(source[external_order[ext]] if ext < n else INF, heap[0][0])
        if not np.isfinite(now):
            raise RuntimeError("finite lane network stalled before all jobs exited")
        # Anchor simultaneity to a fixed clock. A rolling [first event, first+tol]
        # would let events at an unrelated road change a local tie at long horizons.
        tick = np.rint(now / TOL)
        while ext < n and np.rint(source[external_order[ext]] / TOL) == tick:
            j = external_order[ext]
            node = routes[0, j]
            lane = 3 * node + role[j]
            offered_at[j] = source[j]
            if qfirst[lane] < 0 and ofirst[lane] < 0:
                node_tick[node] = min(node_tick[node], source[j])
            append_job(ofirst, olast, link, lane, j)
            dirty[node] = True
            ext += 1
        while np.rint(heap[0][0] / TOL) == tick:
            evt, kind, j, node = heappop(heap)
            if kind == 1:
                if committed[node, role[j]] == j:
                    dirty[node] = True
                    node_tick[node] = min(node_tick[node], evt)
                continue
            dirty[node] = True
            node_tick[node] = min(node_tick[node], evt)
            r = role[j]
            d = node // W
            if active[node, r] != j:
                raise RuntimeError("completion without physical occupant")
            if d == L - 1:
                active[node, r] = -1
                until[node, r] = 0.0
                end[d, j] = evt
                exited += 1
            else:
                dest = (d + 1) * W + routes[d + 1, j]
                lane = 3 * dest + r
                offered_at[j] = evt
                if qfirst[lane] < 0 and ofirst[lane] < 0:
                    node_tick[dest] = min(node_tick[dest], evt)
                append_job(ofirst, olast, link, lane, j)
                dirty[dest] = True
                until[node, r] = INF
        for node in range(nodes - 1, -1, -1):
            if not dirty[node]:
                continue
            dirty[node] = False
            at_node = node_tick[node]
            dispatch = np.isfinite(at_node)
            if not dispatch:
                at_node = now
            node_tick[node] = INF
            d = node // W
            while True:
                for r in range(3):
                    lane = 3 * node + r
                    while ofirst[lane] >= 0 and qlen[lane] < K:
                        j = take_job(ofirst, olast, link, lane)
                        append_job(qfirst, qlast, link, lane, j)
                        qlen[lane] += 1
                        peak[lane] = max(peak[lane], qlen[lane])
                        arrival = offered_at[j] if offered_at[j] >= at_node - TOL else at_node
                        arr[d, j] = arrival
                        if d:
                            previous = (d - 1) * W + routes[d - 1, j]
                            if active[previous, r] != j:
                                raise RuntimeError("transfer without origin occupant")
                            active[previous, r] = -1
                            until[previous, r] = 0.0
                            end[d - 1, j] = arrival
                            dirty[previous] = True
                            node_tick[previous] = min(node_tick[previous], arrival)
                    head[r] = qfirst[lane]
                    ready[r] = (
                        INF
                        if head[r] < 0
                        else max(arr[d, head[r]], due[node, r] if committed[node, r] >= 0 else 0.0)
                    )
                if not dispatch:
                    break
                if np.all(head >= 0) and np.all(active[node] < 0) and np.all(committed[node] < 0):
                    m, s, h = head
                    p = policies[mask[node]]
                    x, g, request = decide(
                        p.pol,
                        short[d, m],
                        h,
                        p.donor,
                        uniforms[d],
                        p.bank,
                        p.expect,
                        p.forecast,
                        p.alpha,
                        p.eta,
                    )
                    due[node, 0] = at_node + (0.0 if x else T)
                    due[node, 1] = at_node + (service[d, m] if x else 0.0)
                    due[node, 2] = at_node + request
                    for r in range(3):
                        committed[node, r] = head[r]
                        dec[d, head[r]] = at_node
                        ready[r] = due[node, r]
                        if ready[r] > at_node + TOL:
                            heappush(heap, (ready[r], 1, head[r], node))
                    plan[d, h] = x + 2 * int(short[d, m])
                    go[d, h] = g
                r = pick_ready(
                    head, ready, committed[node], active[node], until[node], d, service, at_node, reverse
                )
                if r < 0:
                    break
                lane = 3 * node + r
                j = take_job(qfirst, qlast, link, lane)
                qlen[lane] -= 1
                at = at_node + service[d, j]
                active[node, r] = j
                until[node, r] = at
                committed[node, r] = -1
                start[d, j] = at_node
                heappush(heap, (at, 0, j, node))
    return arr, start, end, dec, plan, go, peak


def finite(w, primary, K, focal=None, reverse=False):
    """For focal=(node, alternative), only that absolute node uses the alternative."""
    L, n = w.route.shape
    if K < 1:
        raise ValueError("K counts waiting places per lane and must be positive")
    mask = np.zeros(L * w.W, np.int64)
    alt = primary
    if focal is not None:
        node, alt = focal
        mask[node] = 1
    svc = np.where(w.role == 2, H, np.where(w.role == 1, T, np.where(w.short, SHORT, LONG)))
    order = np.lexsort((np.arange(n), w.source))
    *parts, peak = event_network(
        w.W, w.route, w.role, w.source, order, w.short, w.uniforms, svc, (primary, alt), mask, K, reverse
    )
    return Trace(*parts, w.horizon), peak


def capacity(z, w, reference):
    lower, upper = 0.5 * z.horizon, z.horizon
    exits = np.count_nonzero((z.ends[-1] > lower) & (z.ends[-1] <= upper))
    return exits * reference / ((upper - lower) * w.W)


@njit
def unoccupied(left, right, service_start, service_end, index):
    """Length of [left,right) outside the sorted, disjoint H and AV2 occupations."""
    while index < len(service_end) and service_end[index] <= left:
        index += 1
    i = index
    free = max(0.0, right - left)
    while i < len(service_start) and service_start[i] < right:
        free -= max(0.0, min(right, service_end[i]) - max(left, service_start[i]))
        i += 1
    return max(0.0, free), index


@njit
def idle_times(
    routes, roles, arr, entry, end, decision, plan, action, us, bank, donor, eta, stop, width
):
    lower = 0.5 * stop
    busy = np.zeros(3)
    free_queue = 0.0
    awaiting = np.zeros(3)  # X/Wait, Y/Go, correctly matched action
    L, n = routes.shape
    for d in range(L):
        for j in range(n):
            busy[roles[j]] += max(0.0, min(end[d, j], stop) - max(entry[d, j], lower))
        for node in range(width):
            at = routes[d] == node
            taken = np.where(at & (roles != 0) & (end[d] > lower) & (entry[d] < stop))[0]
            taken = taken[np.argsort(entry[d, taken])]
            s, e = entry[d, taken], end[d, taken]
            heads = np.where(at & (roles == 2) & (entry[d] > lower) & (arr[d] < stop))[0]
            heads = heads[np.argsort(entry[d, heads])]
            last = lower
            index = 0
            for j in heads:
                left = max(last, arr[d, j])
                right = min(stop, entry[d, j])
                last = max(last, right)
                if right <= left:
                    continue
                free, index = unoccupied(left, right, s, e, index)
                free_queue += free
                if free <= 0.0 or plan[d, j] < 0:
                    continue
                x, short, go = plan[d, j] % 2, plan[d, j] >= 2, action[d, j]
                cat = 0 if x else (2 if go else 1)
                lag = 6 * bank[donor[j], 2 + 64 * cat + int(64 * us[d, j, 1])]
                due = decision[d, j] + human_request(x, short, go, lag, eta)
                first, last_due = max(left, decision[d, j]), min(right, due)
                if last_due > first:
                    locked, _ = unoccupied(first, last_due, s, e, index)
                    category = 0 if x and not go else (1 if not x and go else 2)
                    awaiting[category] += locked
    scale = L * width * (stop - lower)
    return busy / scale, free_queue / scale, awaiting / scale


@lru_cache(1)
def edge_changes(seed, load):
    """Calculate all 72 directed-edge contrasts from one paired terminal run."""
    w = generate_network(seed, 4, 8, load, 0.3, batches=16384)
    service = np.where(w.role == 2, H, np.where(w.role == 1, T, np.where(w.short, SHORT, LONG)))
    effects = np.zeros((len(w.link), w.W, w.W))
    for sign, focal in [(-1, None), (1, (3 * w.W, inputs(w, "B")))]:
        trace, _ = finite(w, inputs(w, "A"), 20, focal)
        for stage in range(len(w.link)):
            held = np.maximum(
                0.0,
                np.minimum(trace.ends[stage], w.horizon)
                - np.maximum(trace.entries[stage] + service[stage], w.horizon / 2),
            )
            edge = w.route[stage] * w.W + w.route[stage + 1]
            effects[stage] += (
                sign
                * 100
                * np.bincount(edge, weights=held, minlength=w.W**2).reshape(w.W, w.W)
                / (3 * w.horizon / 2)
            )
    return effects


def regenerate(row):
    """Simulate one archived design row, returning only outcomes for that experiment."""
    study = row.experiment
    # Separate streams for the independent scans. Replicates share a stream across
    # policies, demand levels and workload settings inside each scan.
    seeds = dict(
        capacity=91362017,
        repairs=7310621,
        workload=7314621,
        demand=7305621,
        size=75242830,
        order=91382017,
        savings=75402830,
        terminal=91442017,
        backlog=91442017,
        edge=91442017,
    )
    batches = dict(
        capacity=6144,
        repairs=3072,
        workload=4096,
        demand=1536,
        size=24,
        order=1536,
        savings=1536,
        terminal=16384,
        backlog=16384,
        edge=16384,
    )
    seed = seeds[study] + int(row.rep)
    count = batches[study]
    if study == "demand" and row.block == "long_wave":
        seed += 1000
        count = 6144
    load = row.load if np.isfinite(row.load) else 1.0
    if study == "edge":
        effects = edge_changes(seed, load)
        return {"extra_pp": effects[int(row.stage) - 1, int(row.from_lane), int(row.to_lane)]}
    stages, width, share = 4, 8, 0.3
    if study == "capacity":
        share = row.share
    if study == "size":
        stages, width, share, load = int(row.L), int(row.W), 2 / 3, 1.1
    if study == "order":
        load = 1.3944
    w = generate_network(seed, stages, width, 1.0 if study == "demand" else load, share, batches=count)
    if study == "demand":
        w = replace(w, source=w.source / load, horizon=w.horizon / load)
    h, long, ref = H, LONG, reference_work(share)
    if study == "workload":
        h, long, r, p = row.h, row.long, row.r, row.share
        identity = np.random.default_rng(np.random.SeedSequence(seed).spawn(7)[3]).random(len(w.role))
        w = replace(w, role=np.where(identity >= p, 2, identity >= p * r).astype(np.int8))
        ref = p * r * (0.25 * SHORT + 0.75 * long) + p * (1 - r) * T + (1 - p) * h
    if study in ("backlog", "terminal"):
        service = np.where(w.role == 2, H, np.where(w.role == 1, T, np.where(w.short, SHORT, LONG)))
        limit = int(row.K) or len(w.role)
        if study == "backlog":
            z, _ = finite(w, inputs(w, row.case), limit)
            times = np.linspace(w.horizon / 2, w.horizon, 21)
            offered = np.searchsorted(np.sort(w.source), times, side="right")
            done = np.searchsorted(np.sort(z.ends[-1]), times, side="right")
            centered = times - times.mean()
            rate = (offered[-1] - offered[0]) / (times[-1] - times[0])
            return {"growth": centered @ (offered - done) / (centered @ centered) / rate}
        focal = (3 * width, inputs(w, "B")) if row.case == "terminal_B" else None
        z, _ = finite(w, inputs(w, "A"), limit, focal)
        delay = z.ends[-1] - w.source - service.sum(axis=0)
        away = w.route[-1] != 0
        return dict(
            nonvisitor=delay[away].mean(),
            human_away=delay[away & (w.role == 2)].mean(),
            machine_away=delay[away & (w.role != 2)].mean(),
        )
    model = row.model if study in ("capacity", "size") else "M2"
    policy = inputs(w, row.case, model, h, long)
    reservoir = {"capacity": 64, "repairs": 64, "workload": 128}.get(study, 0)
    z = crossed(w, policy, reservoir, human_service=h, long_service=long)
    if reservoir:
        result = dict(cap=capacity(z, w, ref))
        if study == "repairs":
            busy, queued, _ = idle_times(
                w.route,
                w.role,
                z.arrivals,
                z.entries,
                z.ends,
                z.decisions,
                z.plans,
                z.choices,
                w.uniforms,
                policy.bank,
                policy.donor,
                policy.eta,
                z.horizon,
                width,
            )
            result.update(idle=1 - busy[1] - busy[2], idle_q=queued)
        return result
    if study == "order":
        plans = z.plans[z.plans >= 0]
        return dict(long_xrate=(plans == 1).sum() / (plans < 2).sum())
    wait = z.delay()
    if study == "size":
        return dict(group=wait.mean())
    machine = w.role != 2
    result = dict(human=wait[~machine].mean(), machine=wait[machine].mean())
    if study == "savings":
        return dict(**result, group=wait.mean())
    local = np.where(np.isfinite(z.decisions), z.entries - z.decisions, 0.0).sum(0)
    result.update(m_local=local[machine].mean(), m_queue=(wait[machine] - local[machine]).mean())
    if row.block == "grid" and row.case in ("B0", "B1"):
        result.update(group=wait.mean(), h_local=local[~machine].mean())
    return result
