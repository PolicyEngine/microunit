"""Compare claim settlement with literal enumeration of removals and filers."""

from itertools import combinations, permutations
from random import Random

from microunit.tax_unit_construction import _Claim, _resolve_claims


def _claim(source, target, priority=1):
    basis = ("under_15", "graph_qr", "graph_qc", "pointer_qc")[priority]
    return _Claim((target,), (source,), basis, priority)


def _enumerate(choices, blockers):
    # Number claims from weakest up. Enumerate removals *before* looking
    # for filers, with no partitioning, pruning or forced assignments.
    strength = {claim: i for i, claim in enumerate(reversed(choices))}
    for count in range(len(choices) + 1):
        for dropped in combinations(strength, count):
            remaining = [c for c in choices if c not in dropped]
            best = None
            for size in range(len(blockers) + 1):
                for subset in combinations(blockers, size):
                    filers = set(subset)
                    active = [
                        c
                        for c in remaining
                        if c.claimant in filers
                        and c.target != c.claimant
                        and not blockers[c.target] & filers
                    ]
                    children = {c.target for c in active if c.priority >= 2}
                    winners = {}
                    for c in active:
                        if c.priority >= 2 or c.target not in children:
                            winners.setdefault(c.target, c)
                    if winners.keys() != blockers.keys() - filers:
                        continue
                    score = tuple(strength[c] for c in winners.values())
                    if best is None or score > best:
                        best, result = score, winners
            if best is not None:
                return result, list(dropped)
    raise AssertionError("Removing all claims must leave everyone filing")


def test_random_claim_graphs_match_full_enumeration():
    rng = Random(152)
    for size in range(1, 9):
        lines = range(1, size + 1)
        pairs = list(permutations(lines, 2))
        for _ in range(32):
            edges = rng.sample(pairs, rng.randint(0, min(14, len(pairs))))
            blockers = {(i,): set() for i in lines}
            for i in lines:
                if rng.random() < 0.3:
                    blockers[(i,)] = {
                        (j,) for j in lines if i != j and rng.random() < 0.3
                    }
            choices = [
                _claim(i, j, 1 if blockers[(j,)] else rng.randrange(4))
                for i, j in edges
            ]
            # Equal AGI within each group leaves both line tie-breaks in play.
            choices.sort(key=lambda c: (-c.priority, c.claimant, c.target))
            expected = _enumerate(choices, blockers)
            assert _resolve_claims(choices, blockers) == expected


def test_strongest_difference_beats_more_winners():
    # Either 1 and 3 file, or 2 files alone and claims both. Unit 1 has
    # the strongest single claim, breaking the AGI tie by head line.
    choices = [_claim(1, 2), _claim(2, 1), _claim(2, 3)]
    blockers = {(i,): set() for i in range(1, 4)}
    assert _resolve_claims(choices, blockers) == ({(2,): choices[0]}, [])


def test_longer_winning_list_breaks_a_prefix_tie():
    # Couples 3 and 4 protect each other if both file. Claiming both
    # instead extends the winning list after the common first claim.
    choices = [_claim(1, i) for i in (2, 3, 4)]
    blockers = {(1,): set(), (2,): set(), (3,): {(4,)}, (4,): {(3,)}}
    assert _resolve_claims(choices, blockers) == ({c.target: c for c in choices}, [])


def test_interleaved_cycles_drop_in_global_weakest_first_order():
    # Each independent triangle needs one deletion. Rank ties within and
    # across components break by claimant line.
    choices = [_claim(i, j) for i, j in enumerate((3, 4, 5, 6, 1, 2), 1)]
    blockers = {(i,): set() for i in range(1, 7)}
    assert _resolve_claims(choices, blockers) == (
        {(3,): choices[0], (4,): choices[1]},
        [choices[5], choices[4]],
    )


def test_lexicographic_removal_rechecks_dead_claims():
    # Each pair claims both members of the next pair around a cycle.
    # To let 3 file alongside 1 and 2 we must drop BOTH claims on 3,
    # even though 2's fallback is dead while 1's child claim remains.
    # Dropping both claims on 4 would work too, but (0, 3) beats (1, 2).
    choices = [
        _claim(3, 5, 3),
        _claim(3, 6, 3),
        _claim(4, 5, 3),
        _claim(4, 6, 3),
        _claim(5, 1, 3),
        _claim(5, 2, 3),
        _claim(6, 1, 3),
        _claim(6, 2, 3),
        _claim(1, 3, 2),
        _claim(1, 4),
        _claim(2, 4),
        _claim(2, 3, 0),
    ]
    blockers = {(i,): set() for i in range(1, 7)}
    assert _resolve_claims(choices, blockers) == (
        {(4,): choices[9], (5,): choices[0], (6,): choices[1]},
        [choices[11], choices[8]],
    )


def test_sixteen_units_in_three_cyclic_groups():
    # The 6, 5 and 5 members of each group claim everyone in the next.
    # With all groups filing we must drop at least three claims. With one
    # group absent, every member of the next has to file, costing at least
    # five removals. The weakest three feasible claims use the last lines.
    lines = range(1, 17)
    choices = [_claim(i, j) for i in lines for j in lines if (j - i) % 3 == 1]
    winners, dropped = _resolve_claims(choices, {(i,): set() for i in lines})
    assert dropped == [_claim(16, 14), _claim(15, 16), _claim(14, 15)]
    assert set(winners) == {(i,) for i in range(1, 14)}
