"""Household kinship for PolicyEngine dependency tests.

Parent edges point from parent to child. The reference person and all code-9
siblings share a virtual parent. Each missing code-7 intermediary is distinct.
Stepsibling paths require four distinct people. Spouses can independently
share an ancestor under (H). Only real people can file or contribute to support.
"""

from __future__ import annotations

from collections import defaultdict
from typing import TYPE_CHECKING

from microunit.rule_helpers import (
    REFERENCE_PERSON_CODES,
    REFERENCE_SPOUSE_CODES,
)
from microunit.rule_helpers import (
    CPSRelationshipCode as Code,
)

if TYPE_CHECKING:
    from microunit.tax_unit_construction import _HouseholdPerson


def _reachable(start: int, edges: dict[int, set[int]]) -> set[int]:
    seen = set()
    pending = [start]
    while pending:
        node = pending.pop()
        if node not in seen:
            seen.add(node)
            pending.extend(edges.get(node, ()))
    return seen - {start}


def _cyclic_edges(edges: set[tuple[int, int]]) -> set[tuple[int, int]]:
    """Mark every edge with a return path before deleting any of them."""
    children = defaultdict(set)
    for parent, child in edges:
        children[parent].add(child)
    return {
        (parent, child)
        for parent, child in edges
        if parent in _reachable(child, children)
    }


class KinshipGraph:
    """Store both directions of each relationship, independent of assignments."""

    def __init__(self, people: list[_HouseholdPerson]) -> None:
        self.by_line = rows = {p.line_no: p for p in people}
        references = [
            i for i, p in rows.items() if p.relationship_code in REFERENCE_PERSON_CODES
        ]
        self.reference = ref = references[0] if len(references) == 1 else None
        pointers = {
            (parent, i)
            for i, person in rows.items()
            for parent in person.parent_lines
            if parent in rows and parent != i
        }
        self.spouses = {
            i: p.spouse_line
            for i, p in rows.items()
            if p.spouse_line in rows
            and p.spouse_line != i
            and rows[p.spouse_line].spouse_line == i
        }
        self.foster: set[tuple[int, int]] = set()
        self.other: set[tuple[int, int]] = set()
        edges = pointers.copy()
        if ref is not None:
            for i, p in rows.items():
                code = p.relationship_code
                if code == Code.OWN_CHILD:
                    edges.add((ref, i))
                elif code == Code.PARENT:
                    edges.add((i, ref))
                elif code == Code.SIBLING:
                    # CPS lines are positive and the reference cannot be code 7,
                    # so -ref is distinct from every grandchild intermediary.
                    edges.update({(-ref, ref), (-ref, i)})
                elif code == Code.FOSTER_CHILD:
                    self.foster.add((ref, i))
                elif code == Code.OTHER_RELATIVE:
                    self.other.add((ref, i))
            # A unique uncontradicted spouse code can fill in missing pointers.
            matches = [
                i
                for i, p in rows.items()
                if p.relationship_code in REFERENCE_SPOUSE_CODES
                and rows[ref].spouse_line in (None, i)
                and p.spouse_line in (None, ref)
                and (ref, i) not in pointers
                and (i, ref) not in pointers
            ]
            if len(matches) == 1:
                self.spouses[ref] = matches[0]
                self.spouses[matches[0]] = ref

        # A pointer cycle can overlap one supplied by the codes. Mark both
        # on the same graph, before introducing any grandchild intermediaries.
        self.dropped_cycles = _cyclic_edges(edges)
        edges -= self.dropped_cycles
        self.pointers = pointers & edges
        pointer_links = defaultdict(set)
        for parent, child in self.pointers | set(self.spouses.items()):
            pointer_links[parent].add(child)
            pointer_links[child].add(parent)
        self.pointer_family = (
            _reachable(ref, pointer_links) if ref is not None else set()
        )
        self.parents = defaultdict(set)
        self.children = defaultdict(set)
        self.neighbors = defaultdict(set)
        for a, x in edges:
            self.parents[x].add(a)
            self.children[a].add(x)
        if ref is not None:
            above_reference = _reachable(ref, self.parents)
            for i, p in rows.items():
                if (
                    p.relationship_code == Code.GRANDCHILD
                    and i not in above_reference
                    and not self.children[ref] & self.parents[i]
                ):
                    self.parents[-i].add(ref)
                    self.parents[i].add(-i)
                    self.children[ref].add(-i)
                    self.children[-i].add(i)
                    edges.update({(ref, -i), (-i, i)})
        for a, x in edges | self.foster | self.other | set(self.spouses.items()):
            self.neighbors[a].add(x)
            self.neighbors[x].add(a)

        nodes = rows.keys() | self.parents.keys() | self.children.keys()
        self.ancestors = {i: _reachable(i, self.parents) for i in rows}
        self.siblings = {
            i: {s for parent in self.parents[i] for s in self.children[parent]} - {i}
            for i in nodes
        }
        down = {i: _reachable(i, self.children) for i in nodes}
        # Code 10 is a presumption only when the actual relationship is
        # unknown. Either leg may be empty, and a spouse may occur at each
        # endpoint and at the turn from ancestors to descendants.
        self.known_relatives = set()
        if self.other:
            starts = self._with_spouses({ref})
            tops = starts.union(*(self.ancestors[i] for i in starts))
            tops = self._with_spouses(tops)
            ends = tops.union(*(down[i] for i in tops))
            self.known_relatives = self._with_spouses(ends)
        # An eligible foster child is placed with the claimant. That child and
        # their descendants count for the claimant, never for the claimant's
        # own parents, siblings or children.
        fostered = defaultdict(set)
        for a, x in self.foster:
            fostered[a] |= {x} | down[x]
        # Establish shared ancestry between distinct people before allowing
        # a spouse at either endpoint. A spouse link alone cannot establish (H).
        shared_ancestry = {
            a: {
                x
                for x in rows
                if x != a and not self.ancestors[a].isdisjoint(self.ancestors[x])
            }
            for a in rows
        }
        self.qc = {}
        self.qr = {}
        self.household = {}
        for a in rows:
            spouse = self.spouses.get(a)
            step_routes = {
                (p, x)
                for p in self.parents[a]
                if p in self.spouses
                for x in self.children[self.spouses[p]]
                if len({a, p, self.spouses[p], x}) == 4
            }
            stepsiblings = {x for _, x in step_routes}
            peers = self.siblings[a] | stepsiblings
            descendants = down[a] | down.get(spouse, set()) | fostered[a]
            # IRC 152(c)(2) includes every generation below a sibling. A path
            # through a stepsibling never returns to the parent it turned at,
            # so that parent is not a descendant of the stepsibling here.
            self.qc[a] = (
                descendants
                | peers
                | {x for s in self.siblings[a] for x in down[s]}
                | {y for p, x in step_routes for y in down[x] - {p}}
            ) - {a}
            # IRC 152(d)(2)(A)-(G) stops at a sibling's son or daughter.
            self.qr[a] = (
                descendants
                | peers
                | self.ancestors[a]
                | {self.spouses[p] for p in self.parents[a] if p in self.spouses}
                | {x for s in self.siblings[a] for x in self.children[s]}
                | {x for p in self.parents[a] for x in self.siblings[p]}
                | {
                    self.spouses[x]
                    for x in self.children[a] | self.siblings[a]
                    if x in self.spouses
                }
                | self.parents.get(spouse, set())
                | self.siblings.get(spouse, set())
            ) - {a}
            self.household[a] = (
                self._with_spouses(shared_ancestry[a])
                | shared_ancestry.get(spouse, set())
            ) - {a}

    def _with_spouses(self, lines: set[int]) -> set[int]:
        return lines | {self.spouses[i] for i in lines if i in self.spouses}

    def family(self, line: int) -> set[int]:
        """Connected component for support, including code 10, excluding virtuals."""
        return (_reachable(line, self.neighbors) | {line}) & self.by_line.keys()

    def child(self, a: int, x: int) -> bool:
        """A son, daughter or stepchild. A foster placement alone doesn't count."""
        return x in self.children[a] or x in self.children.get(self.spouses.get(a), ())

    def relative_basis(self, a: int, x: int) -> str | None:
        if x in self.qr[a]:
            return "graph_qr"
        if x in self.household[a]:
            return "graph_qr_h"
        if (a, x) in self.other and x not in self.known_relatives:
            return "code10_qr"
        return None

    def can_claim(self, filers: tuple[int, ...], targets: tuple[int, ...]) -> bool:
        """The reference-person restriction applies to the whole target unit."""
        return self.reference not in targets or not self.pointer_family.isdisjoint(
            filers
        )
