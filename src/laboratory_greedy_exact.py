#!/usr/bin/env python3
"""Exact finite-horizon comparison of optimal and greedy laboratory sampling.

Python 3.9+, standard library only.
Run: python laboratory_greedy_exact.py
Optional: python laboratory_greedy_exact.py --p 3/10 --max-n 13
State: (n_A, n_B, s_A, s_B); p_A=p_B=p, one initial draw per arm.
S=stop, A/B=sample arm. Ties in the forward pass use S, then A, then B.
The optimum over greedy policies allows either arm in a tie and arbitrary stopping.
"""
from argparse import ArgumentParser
from collections import defaultdict, deque
from fractions import Fraction as F
from functools import lru_cache

S, A, B = "S", "A", "B"
PRIORITY = (S, A, B)


def reward(z):
    n, m, s, t = z
    return min(F(s, n), F(t, m))


def swap(z):
    n, m, s, t = z
    return m, n, t, s


def children(z, a):
    """Success first, failure second."""
    n, m, s, t = z
    if a == A:
        return (n + 1, m, s + 1, t), (n + 1, m, s, t)
    if a == B:
        return (n, m + 1, s, t + 1), (n, m + 1, s, t)
    raise ValueError(a)


class Model:
    def __init__(self, N, p=F(1, 2)):
        if N < 2 or not (0 < p < 1):
            raise ValueError("Need N >= 2 and 0 < p < 1")
        self.N, self.p = N, F(p)
        self.states = tuple(
            (n, m, s, t)
            for n in range(1, N)
            for m in range(1, N - n + 1)
            for s in range(n + 1)
            for t in range(m + 1)
        )
        self.roots = {
            (1, 1, s, t): (self.p if s else 1 - self.p)
            * (self.p if t else 1 - self.p)
            for s in (0, 1) for t in (0, 1)
        }

    def legal(self, z, greedy=False):
        n, m, s, t = z
        if n + m == self.N:
            return (S,)
        if not greedy:
            return PRIORITY
        # Compare proportions by cross multiplication; preserve BOTH tie actions.
        return (S,) + ((A,) if s * m <= t * n else ()) + (
            (B,) if t * n <= s * m else ()
        )

    @lru_cache(None)
    def q(self, z, greedy=False):
        """Action values with V (unrestricted) or W (greedy) continuation."""
        out = {S: reward(z)}
        for a in self.legal(z, greedy):
            if a != S:
                zp, zm = children(z, a)
                out[a] = self.p * self.value(zp, greedy) + (
                    1 - self.p
                ) * self.value(zm, greedy)
        return out

    @lru_cache(None)
    def value(self, z, greedy=False):
        return max(self.q(z, greedy).values())

    def opt_actions(self, z, greedy=False):
        q = self.q(z, greedy)
        return tuple(a for a in PRIORITY if a in q and q[a] == self.value(z, greedy))

    def initial(self, greedy=False):
        return sum(pr * self.value(z, greedy) for z, pr in self.roots.items())

    def local(self):
        """All strict counterexamples, including laboratory-swapped states."""
        return {
            z for z in self.states
            if self.value(z) > max(self.q(z)[a] for a in self.legal(z, True))
        }

    def reachable(self, chooser):
        """Union of states reachable when any action from chooser may be taken."""
        seen = set(self.roots)
        queue = deque(self.roots)
        while queue:
            z = queue.popleft()
            for a in chooser(z):
                if a != S:
                    for c in children(z, a):
                        if c not in seen:
                            seen.add(c)
                            queue.append(c)
        return seen

    def forward(self, greedy=False):
        """Independent forward probability/terminal-payoff and regret checks.

        Every action realizes the corresponding DP optimum. At ties choose
        the first action in PRIORITY. Probability mass is exact.
        """
        mass = defaultdict(F, self.roots)
        payoff = F(0)
        stopped = F(0)
        losses = {}
        for total in range(2, self.N + 1):
            for z, pr in list(mass.items()):
                if sum(z[:2]) != total:
                    continue
                a = self.opt_actions(z, greedy)[0]
                loss = self.value(z) - self.q(z)[a]  # unrestricted Bellman residual
                assert loss >= 0
                if loss:
                    losses[z] = (a, pr, loss)
                if a == S:
                    payoff += pr * reward(z)
                    stopped += pr
                else:
                    zp, zm = children(z, a)
                    mass[zp] += pr * self.p
                    mass[zm] += pr * (1 - self.p)
        assert stopped == 1
        assert payoff == self.initial(greedy)
        assert self.initial() - payoff == sum(pr * loss for _, pr, loss in losses.values())
        return payoff, mass, losses

    def verify(self):
        all_states = set(self.states)
        assert len(all_states) == len(self.states)
        assert self.reachable(self.legal) == all_states  # completeness
        assert sum(self.roots.values()) == 1
        for z in self.states:
            n, m, s, t = z
            assert 1 <= n and 1 <= m and n + m <= self.N
            assert 0 <= s <= n and 0 <= t <= m
            v, w = self.value(z), self.value(z, True)
            assert reward(z) <= w <= v <= 1
            assert v == self.value(swap(z))
            assert w == self.value(swap(z), True)
            if n + m == self.N:
                assert self.legal(z) == (S,)
                assert v == w == reward(z)
            else:
                for a in (A, B):
                    assert all(c in all_states and sum(c[:2]) == n + m + 1
                               for c in children(z, a))
        self.forward()
        self.forward(True)


# Reference values previously derived for p=1/2.
EXPECTED = {
    9: (F(41193, 71680), F(41193, 71680)),
    10: (F(16741, 28672), F(16741, 28672)),
    11: (F(435931, 737280), F(435931, 737280)),
    12: (F(33926099, 56770560), F(33926099, 56770560)),
    13: (F(22820587, 37847040), F(3042709, 5046272)),
}


def report(N, p):
    model = Model(N, p)
    model.verify()
    V, W = model.initial(), model.initial(True)
    local = model.local()
    reach_g = model.reachable(lambda z: model.legal(z, True))
    reach_w = model.reachable(lambda z: model.opt_actions(z, True))
    reach_v = model.reachable(model.opt_actions)
    _, mass, losses = model.forward(True)

    print(f"N={N:2d}  states={len(model.states):4d}  V={V}  W={W}  gap={V-W}")
    if p == F(1, 2):
        if N in EXPECTED:
            assert (V, W) == EXPECTED[N]
        if N <= 9:
            assert not local and V == W
        elif N <= 12:
            assert local == {(2, 5, 1, 3), (5, 2, 3, 1)}
            assert V == W and not (local & reach_w) and local <= reach_g
        elif N == 13:
            reps = {(2, 5, 1, 3), (2, 7, 1, 4), (3, 8, 1, 3)}
            assert local == reps | {swap(z) for z in reps}
            assert local & reach_w == {(3, 8, 1, 3), (8, 3, 3, 1)}
            assert set(losses) == local & reach_w
            assert sum(mass[z] for z in losses) == F(7, 2048)
            assert V - W == F(7, 983040)

    if N >= 10:
        print("  reachability counts: legal-greedy / optimum-greedy / optimum-full",
              len(reach_g), len(reach_w), len(reach_v))
        print("  local counterexamples (one lab ordering):")
        for z in sorted(local):
            n, m, s, t = z
            if s * m < t * n:
                print("   ", z, "k=", N-n-m, "Q=", model.q(z),
                      "reachable(greedy, W-optimal, V-optimal)=",
                      (z in reach_g, z in reach_w, z in reach_v))
        for gate in ((2, 2, 1, 1), (2, 4, 1, 2), (2, 6, 1, 3)):
            if sum(gate[:2]) <= N:
                print("  gate", gate, "Q=", model.q(gate),
                      "optimal actions=", model.opt_actions(gate))
        for z, (a, pr, loss) in sorted(losses.items()):
            print("  regret", z, "action=", a, "probability=", pr,
                  "residual=", loss, "contribution=", pr*loss)
        print("  initial conditional values:",
              [(z, model.value(z), model.value(z, True)) for z in model.roots])

    # lru_cache on methods includes self; clear between budgets to bound memory.
    model.q.cache_clear()
    model.value.cache_clear()


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--p", type=F, default=F(1, 2))
    parser.add_argument("--max-n", type=int, default=13)
    args = parser.parse_args()
    if args.max_n < 2 or not (0 < args.p < 1):
        parser.error("Require max-n >= 2 and 0 < p < 1")
    for N in range(2, args.max_n + 1):
        report(N, args.p)


if __name__ == "__main__":
    main()
