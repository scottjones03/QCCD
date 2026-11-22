"""Layer 3 -- the rules R1..R19 as machine-checkable invariants.  PLAN §5.

Every rule traces to a source; the statements below are quoted from
`Knowledge/notes/constraints.yaml` (`python Knowledge/kg/query.py rules`).  Each check
runs against one replay cycle, so a violation names the instruction that caused it.

What each rule can and cannot see
---------------------------------
R1-R8, R11-R14      per-cycle state checks; complete
R9                  program-level: claimed metrics vs replayed ones
R10                 needs symbolic circuit tracking; reported as `skipped`, not `passed`
R15                 the interference term needs a phase model the corpus does not supply
                    for these primitives; additive composition is used and reported as an
                    upper bound, so R15 is `partial`
R16, R17            model-level assertions: does the model in use make gate error a
                    function of n-bar, and does it accrue heating with elapsed time?

A rule that cannot be checked reports `skipped` and never `passed`.  A verifier that
prints a green tick for a check it did not run is worse than no verifier.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Callable, Mapping, Sequence

from ..arch import Architecture, Segment
from ..arch.device import axis_label
from ..ir.tsir import (BROADCASTS, Instruction, broadcast_kind, iter_operands,
                       iter_pairs)

__all__ = [
    "Violation",
    "ResolvedMove",
    "CycleView",
    "action_label",
    "path_actions",
    "cycle_actions",
    "r4c_broadcast",
    "architecture_violations",
    "r19_lab_frame_channels",
    "r19_scope",
    "r4c_unjudged",
    "concurrency_violations",
    "RuleReport",
    "CYCLE_RULES",
    "check_cycle",
    "rule_statements",
    "geometry_violations",
    "geometry_limits",
    "motion_signature",
    "hop_label",
    "direction_label",
    "rails_to_loop",
    "conveyor_nodes",
    "loop_node_set",
]


RULE_SOURCES: Mapping[str, str] = {
    "R1": "deck_v3, 2004.04706, 2511.15910",
    "R2": "deck_v3, 2510.23519",
    "R3": "deck_v3, 2510.23519",
    "R4": "deck_v3, 2504.17886",
    "R4d": "deck_v3, 2403.00756, 2305.03828",
    "R4c": "deck_v3 p.4, 2504.17886, 2305.03828, 2511.15910",
    "R4b": "2504.17886",
    "R5": "deck_v3",
    "R6": "deck_v3, 2504.17886",
    "R6b": "2504.17886",
    "R7": "deck_v3, 2511.15910",
    "R7b": "2504.17886",
    "R7c": "2510.23519, 2606.06455",
    "R8": "deck_v3",
    "R9": "local",
    "R10": "local, zac",
    "R11": "2511.15910",
    "R12": "2511.15910, 2004.04706",
    "R13": "2511.15910, 2004.04706",
    "R14": "2510.23519",
    "R15": "2605.25118",
    "R16": "2510.23519, 2605.25118",
    "R17": "2605.25118",
    "R18": "quant-ph/0702175, 2305.03828, 1210.3655",
    "R19": "collaborator review 2026-09 (Ke), 2201.12579",
    "R19b": "deck_v3, 2403.00756, 2305.03828",
    "R20": "collaborator review 2026-09 (Ke; Jaewon; Jack), 2201.12579",
    "R21": "collaborator review 2026-09 (Ke), quant-ph/0702175",
    "R22": "collaborator review 2026-09 (Ke), 2510.23519, 2305.12773",
    "R23": "reader report 2026-09 (Jack), deck_v3, 2510.23519",
}

RULE_STATEMENTS: Mapping[str, str] = {
    "R1": "occupancy(site) <= site.capacity at every instant",
    "R2": "at most one ion occupies any junction at any instant",
    "R3": "at most segment.capacity ions occupy any shuttling segment",
    "R4": "at most max_simd_classes_per_cycle classes active; a class fixes "
          "(type, direction); participation is variadic",
    "R4d": "a cycle must be drivable by the declared control channels: one channel "
           "carries one waveform, and opting out needs a per-site switch",
    "R4c": "a declared broadcast must be producible by the declared control plane: "
           "'one' needs a single drive in the device's declared electrode frame, "
           "'per_direction' one per direction that frame requires, 'per_site' none "
           "shared; an optical broadcast needs addressing that reaches every lit zone",
    "R4b": "intra-trap and inter-trap transport never overlap in time",
    "R5": "no two ions exchange positions along one segment in a single step",
    "R6": "gate / measure / cool only where the zone type has the capability",
    "R6b": "a 2Q gate acts only on ions co-located in the same gate zone",
    "R7": "a 2Q gate requires both ions' n-bar <= ms_gate.max_quanta",
    "R7b": "per-gate-zone thermal duty-cycle budget, not just instantaneous occupancy",
    "R7c": "cooling is mandatory under broadcast wiring",
    "R8": "the ion->site map is a bijection over time outside explicit load/unload",
    "R9": "claimed steps/cost/duration/quanta equal the replayed values",
    "R10": "the compiled program implements the input circuit",
    "R11": "shuttling is unidirectional; a trap connects to <= 2 shuttling paths",
    "R12": "intra-trap parallelism = 1; inter-trap parallelism unconstrained",
    "R13": "2Q gate time degrades sharply above ~15 ions per trap",
    "R14": "an ion must be at a trap edge to split; getting there costs a 3-CX swap",
    "R15": "quanta compose with an interference term, not additively",
    "R16": "2Q gate error is a function of accumulated n-bar at gate time",
    "R17": "anomalous heating accrues with elapsed time whether or not an ion moves",
    "R18": "a node is a junction only if three or more trap axes meet at it",
    "R19": "a junction joins at most max_junction_degree rails (4 on a 2D surface trap)",
    "R19b": "a device whose electrode tiling is declared lab-frame needs one "
           "independently driven channel group per axis direction its declared rigid "
           "shift takes; a path-frame tiling needs one",
    "R20": "two rails meeting at a node subtend at least min_rail_angle_deg (60 degrees)",
    "R21": "rails are planar: a rail meets only the nodes it ends at, and rails cross only at a shared node",
    "R22": "one transport cycle is one waveform: every moving ion performs the same motion; a site may only opt out",
    "R23": "a junction is crossed, not rested on: no ion ends a cycle where three or more rails meet "
           "while the traps off the junctions have room, unless a conveyor carries it there",
}


@dataclass(frozen=True, slots=True)
class Violation:
    rule: str
    instr_id: int
    message: str
    severity: str = "error"

    def __str__(self) -> str:
        return f"[{self.rule}] instruction {self.instr_id}: {self.message}"


@dataclass(frozen=True, slots=True)
class ResolvedMove:
    """One participant's movement, with the segment it uses resolved."""

    ion: str
    src: str
    dst: str
    seg: Segment
    entails: tuple[str, ...] = ()


@dataclass
class CycleView:
    """Everything a per-cycle rule needs about one instruction."""

    arch: Architecture
    instr: Instruction
    moves: tuple[ResolvedMove, ...]
    pos_before: Mapping[str, str]
    pos_after: Mapping[str, str]
    occ_before: Mapping[str, int]
    occ_after: Mapping[str, int]
    quanta: Mapping[str, float]
    duration_us: float = 0.0
    config: Mapping[str, object] = field(default_factory=dict)
    #: node id -> how many ions pass THROUGH it this cycle without stopping there.
    #: A multi-segment move enters every node on its path; only the last is a resting
    #: place, and the others are transits.
    transits: Mapping[str, int] = field(default_factory=dict)

    def gate_sites(self) -> tuple[str, ...]:
        """Where the gates of this instruction actually happen.

        Derived from the *replayed* positions of the operands, not from the optional
        `sites` annotation.  A check driven by what a program claims about itself can be
        switched off by omitting the claim; the replay is the thing that establishes
        where the ions are, so R6, R6b and R13 read it.  `sites`, when present, is a
        claim that R6b cross-checks.
        """
        out: list[str] = []
        for operands in iter_operands(self.instr):
            for ion in operands:
                site = self.pos_before.get(ion)
                if site is not None and site not in out:
                    out.append(site)
        for site in self.instr.sites:
            if site not in out:
                out.append(site)
        return tuple(out)

    def gate_budget(self) -> float:
        """R7's n-bar budget: the policy override if one was supplied, else the
        architecture's `ms_gate.max_quanta`, else unbounded."""
        override = self.config.get("max_gate_quanta")
        if override is not None:
            return float(override)  # type: ignore[arg-type]
        try:
            spec = self.arch.primitives.scalar("ms_gate")
        except KeyError:
            return math.inf
        return float(spec.get("max_quanta", math.inf))


@dataclass
class RuleReport:
    """Outcome per rule across a whole replay."""

    violations: list[Violation] = field(default_factory=list)
    checked: set[str] = field(default_factory=set)
    skipped: dict[str, str] = field(default_factory=dict)
    partial: dict[str, str] = field(default_factory=dict)
    notes: dict[str, object] = field(default_factory=dict)

    def add(self, v: Violation | None) -> None:
        if v is not None:
            self.violations.append(v)

    def extend(self, vs: Sequence[Violation]) -> None:
        self.violations.extend(vs)

    def by_rule(self) -> dict[str, int]:
        c: Counter[str] = Counter(v.rule for v in self.violations)
        return dict(sorted(c.items()))

    def failed(self) -> set[str]:
        return {v.rule for v in self.violations if v.severity == "error"}

    def passed(self) -> list[str]:
        bad = self.failed()
        return sorted(
            r for r in self.checked if r not in bad and r not in self.skipped
        )

    def ok(self) -> bool:
        return not self.failed()

    def summary(self) -> dict:
        return {
            "passed": self.passed(),
            "failed": sorted(self.failed()),
            "partial": dict(self.partial),
            "skipped": dict(self.skipped),
            "violations": len(self.violations),
            "by_rule": self.by_rule(),
        }


# --------------------------------------------------------------------------- rules


def r1_capacity(v: CycleView) -> list[Violation]:
    """R1 -- `occupancy(site) <= site.capacity` **at every instant**.

    Two instants matter, and only one of them used to be checked:

    * where an ion **comes to rest**, which is the post-cycle occupancy; and
    * where an ion **passes through**. A move whose path crosses an occupied trap has to
      fit inside it on the way past, and if it does not, that trap is a *roadblock* --
      the central problem the whole field is organised around ("a filled trap can block
      the movement of another ion"; arXiv:2511.15910 calls the resulting serialization
      the reason grids lose on non-local codes).

    The transit test is deliberately conservative. The IR does not order events inside a
    cycle, so a resident that leaves during the cycle cannot be assumed to leave *first*;
    the check therefore uses `max(before, after)` occupancy and admits no ordering it was
    not told about. Junctions are excluded because they hold no ions by construction and
    are governed by R2, which is what a junction is for.
    """
    out = []
    dev = v.arch.device
    for node_id, occ in v.occ_after.items():
        cap = dev.nodes[node_id].capacity
        if occ > cap:
            out.append(
                Violation(
                    "R1",
                    v.instr.id,
                    f"site {node_id} holds {occ} ions but capacity is {cap}; "
                    f"a rebalance must be scheduled explicitly",
                )
            )
    for node_id, n in (v.transits or {}).items():
        node = dev.nodes.get(node_id)
        if node is None or node.kind != "site":
            continue  # a junction holds no ions; R2 governs it
        resident = max(v.occ_before.get(node_id, 0), v.occ_after.get(node_id, 0))
        if resident + n > node.capacity:
            out.append(
                Violation(
                    "R1",
                    v.instr.id,
                    f"ROADBLOCK: {n} ion(s) transit site {node_id}, which already holds "
                    f"{resident} of its {node.capacity}; there is no room to pass "
                    f"through and the route must go around or wait",
                )
            )
    return out


def r2_junction_exclusive(v: CycleView) -> list[Violation]:
    out = []
    dev = v.arch.device
    for node_id, occ in v.occ_after.items():
        if occ > 1 and dev.degree(node_id) >= 3:
            out.append(
                Violation(
                    "R2",
                    v.instr.id,
                    f"junction {node_id} (degree {dev.degree(node_id)}) holds {occ} ions",
                )
            )
    # two ions entering the same junction within one cycle is equally illegal
    entering: Counter[str] = Counter(
        m.dst for m in v.moves if dev.degree(m.dst) >= 3
    )
    for node_id, n in entering.items():
        if n > 1:
            out.append(
                Violation(
                    "R2", v.instr.id, f"{n} ions cross junction {node_id} in one cycle"
                )
            )
    return out


def r3_segment_capacity(v: CycleView) -> list[Violation]:
    use: Counter[str] = Counter(m.seg.id for m in v.moves)
    return [
        Violation(
            "R3",
            v.instr.id,
            f"segment {sid} carries {n} ions but capacity is "
            f"{v.arch.device.segments[sid].capacity}",
        )
        for sid, n in use.items()
        if n > v.arch.device.segments[sid].capacity
    ]


def r4_simd_classes(v: CycleView) -> list[Violation]:
    if v.instr.type != "simd":
        return []
    out = []
    limit = v.arch.max_simd_classes()
    # one instruction is one cycle and carries one class, so the count is 1 by
    # construction; what is worth checking is that the class was actually declared
    if v.instr.cls is not None and v.arch.simd_classes:
        if v.instr.cls not in v.arch.simd_classes:
            out.append(
                Violation(
                    "R4",
                    v.instr.id,
                    f"movement class {v.instr.cls!r} is not declared by the architecture",
                )
            )
    if 1 > limit:
        out.append(
            Violation("R4", v.instr.id, f"cycle uses 1 class but the limit is {limit}")
        )
    return out


def action_label(loop: str, delta: int) -> str:
    """The action signature a channel has to produce: `"L0:+1"`.

    Naming the path as well as the direction is what makes the verifier's message and
    the control panel's message byte-identical -- and it turns "asked to do 2 different
    things (-1 and 1)" into "(L0:+1 and L0:-1)", which says which conveyor.
    """
    return f"{loop}:{delta:+d}"


def path_actions(v: CycleView) -> dict[str, dict[str, int]]:
    """`{path: {source site: signed hops ALONG that path}}` for this cycle.

    The only frame in which the action is well defined: a named path is one conveyor, so
    "forward one slot" is the same instruction to every site on it, however the path
    bends in the lab frame.  Moves off a named path are ABSENT -- no conveyor, no
    direction, no verdict -- which is why `r4_drivable` is silent about a dock, and why
    silence there is not a pass.
    """
    dev = v.arch.device
    by_path: dict[str, dict[str, int]] = {}
    index: dict[str, dict[str, int]] = {}      # hoisted: was rebuilt per move
    for m in v.moves:
        if dev.nodes[m.src].kind != "site":
            continue
        loop = m.seg.loop
        if loop is None or loop not in dev.loops:
            continue                      # off a named path: no conveyor, no verdict
        seq = dev.loops[loop].nodes
        idx = index.get(loop)
        if idx is None:
            idx = index[loop] = {n: i for i, n in enumerate(seq)}
        if m.src not in idx or m.dst not in idx:
            continue
        k = len(seq)
        # how far and which way ALONG THE PATH, not in the lab frame: a conveyor drives
        # a whole loop forward with one waveform even where the loop bends
        d = (idx[m.dst] - idx[m.src]) % k
        by_path.setdefault(loop, {})[m.src] = d if d <= k // 2 else d - k
    return by_path


def cycle_actions(v: CycleView) -> dict[str, dict[str, str]]:
    """`{path: {source site: the action signature its channel must carry}}`.

    The one place the DECLARED ELECTRODE FRAME is applied, so that `r4_drivable` and the
    control panel cannot read the same cycle in two different frames.

    * `frame == "path"` (default) -- the label is `path_actions`' signed hop along the
      path, `"L0:+1"`.  A conveyor that follows the trap axis carries one waveform for
      the whole path, bends included (2305.03828).
    * `frame == "lab"` -- the label is the hop's AXIS DIRECTION, `"+x"`.  Electrodes
      fixed to the chip axes make `+x` and `-x` different waveforms, so the same rigid
      shift is several actions.  A hop with no axis direction is dropped, exactly as an
      off-path hop is: `pos` is anisotropic lattice units, an oblique hop has no
      determinate lab direction, and silence is not a pass (see `AXIS_LABELS`).
    """
    deltas = path_actions(v)
    if v.arch.control_plane.frame != "lab":
        return {loop: {s: action_label(loop, d) for s, d in acts.items()}
                for loop, acts in deltas.items()}
    dev = v.arch.device
    out: dict[str, dict[str, str]] = {loop: {} for loop in deltas}
    for m in v.moves:
        loop = m.seg.loop
        if loop not in out or m.src not in deltas[loop]:
            continue
        lab = axis_label(dev.nodes[m.src].pos, dev.nodes[m.dst].pos)
        if lab is not None:
            out[loop][m.src] = lab
    return {loop: acts for loop, acts in out.items() if acts}


def spur_actions(v: CycleView) -> tuple[dict[str, str], frozenset[str]]:
    """`({acting site: "spur:inward" | "spur:outward"}, every site that has a spur)`.

    The second thing a broadcast machine does besides rotate a loop: lift every rider that
    is beside a dock into its dock, together, with one waveform on the spur electrodes.
    A dock is a move off every named path, so `path_actions` says nothing about it -- and
    the schedules that win do so by docking a SUBSET of the docks in every batch (38 of
    55 batches on the code-aware BB round dock 12 of 24). That is drivable only where
    every spur site has its own switch; without switches every spur is all-or-nothing.
    So the action is judged against the sites that HAVE a spur, not against the whole
    channel: a rail slot with no spur cannot dock anything, and a waveform it ignores is
    not a site idling while its channel-mates move.

    A spur is what R22 calls one (`rails_to_loop`): a rail off every path whose off-path
    end has no other rail to a path.  A trap between two path sites is a chord, and a
    move across it is a translation for the lab-frame clause of `r4_drivable`, not a
    dock.  Both ends must also be SITES here, as before, because what R4d judges is
    which channel drives which site, and the control plane's channel groups contain only
    sites; R22's label needs no such condition, since a waveform moves an ion off a bare
    junction as surely as off a trap.
    """
    dev = v.arch.device
    on_loop = loop_node_set(dev)
    spur_sites: set[str] = set()
    for sg in dev.segments.values():
        if sg.loop is not None:
            continue
        a, b = sg.ends
        if dev.nodes[a].kind == "site" and dev.nodes[b].kind == "site" \
                and (a in on_loop) != (b in on_loop) \
                and rails_to_loop(dev, on_loop, b if a in on_loop else a) == 1:
            spur_sites.update((a, b))
    acts: dict[str, str] = {}
    for m in v.moves:
        seg = m.seg
        if seg.loop is not None or m.src not in spur_sites or m.dst not in spur_sites:
            continue
        label = "spur:inward" if (m.src in on_loop and m.dst not in on_loop) else "spur:outward"
        acts[m.src] = label
        acts[m.dst] = label
    return acts, frozenset(spur_sites)


def r4_drivable(v: CycleView) -> list[Violation]:
    """R4, derived from the wiring rather than declared.

    A movement class is not a label the program picks; it is whatever one setting of the
    control channels can produce. So the real check is: given which electrodes share a
    channel, can these sites be asked to do these things at the same instant?

    Scoped to one path at a time, deliberately. Within a single named path the verdict is
    layout-independent and absolute: a path is one conveyor, so two ions on it that share
    a channel cannot be driven in opposite directions, however the electrodes are shaped.
    ACROSS paths there is no verdict, because whether one waveform advances a top-rail
    and a bottom-rail ion alike depends on whether their electrode layouts are mirrored
    or translated -- a field solve over one device's geometry, which is exactly what
    PLAN §2 puts out of scope. Silence there is the honest answer, not a pass.

    An architecture that has not declared its channel map is not judged at all.
    """
    if v.instr.type != "simd" or not v.moves:
        return []
    plane = v.arch.control_plane
    if not plane.declared or not plane.groups:
        return []
    dev = v.arch.device
    occ = getattr(v, "occ_before", {}) or {}

    def judge(where: str, labels: dict[str, str], must_act: set[str]) -> None:
        """Two failures, one channel at a time: two different things on one waveform
        (impossible with or without switches), and -- without switches -- a site in
        `must_act` idling while its channel-mates move.  `must_act` is the set the
        all-or-nothing rule is judged over: the OCCUPIED sites of this path, or the
        riders standing beside a dock.  An empty slot under a waveform is not a site
        idling, it is a site with nothing to move; and a site off this path gets no
        verdict here, because whether one waveform moves a rail ion and a spur-end ion
        alike is a field solve over the electrode layout (PLAN §2), not a rule."""
        for e in plane.engagement(labels):
            g = e.group
            if len(e.actions) > 1:
                a, b = sorted(e.actions)[:2]
                out.append(Violation(
                    "R4", v.instr.id,
                    f"{where}: channel {g.id!r} drives {len(g.sites)} sites with one "
                    f"waveform, but they are asked to do {len(e.actions)} different "
                    f"things ({a} and {b}); that needs {len(e.actions)} channels"))
            elif not plane.switch_per_site:
                idle = sorted((g.sites & must_act) - set(labels))
                if idle:
                    out.append(Violation(
                        "R4", v.instr.id,
                        f"{where}: channel {g.id!r} has no per-site switch, so its "
                        f"{len(g.sites & must_act)} loaded sites here are all-or-nothing; "
                        f"{len(idle)} would have to idle while the rest move "
                        f"(e.g. {idle[:4]})"))

    out: list[Violation] = []
    for loop, labels in sorted(cycle_actions(v).items()):
        loaded = {s for s in dev.loops[loop].nodes if occ.get(s, 0) > 0}
        judge(f"on path {loop!r}", labels, loaded)
    # Moves on no named path at all -- a lattice, a rung, a highway on-ramp.  There is no
    # conveyor to take a direction along, so the action is the direction in the LAB frame.
    #
    # Asking something here matters: a grid has no loops, so `path_actions` is empty and
    # R4d judged nothing at all on the whole family, which let a lattice report the same
    # programme under broadcast wiring as under direct -- 57 DACs against 12,480.
    #
    # But only the COUNTING question can be asked, and this is the correction to the first
    # version of this clause.  That version asked, per channel group, whether the sites
    # sharing it were being asked to do two different things -- the same question the
    # named-path clause asks.  It is the wrong question here, because NO device document in
    # this repository partitions its sites across channels: every declared plane makes each
    # channel an all-sites group (checked across `arch/*.arch.json` and the built devices),
    # since the documents record a channel COUNT and a per-site switch, never which sites a
    # given channel reaches.  Under an all-sites plane the per-group question always finds
    # a conflict as soon as an instruction moves two ions differently anywhere on the
    # device -- which failed `deck_unit_cell` on a walk that merely turns a corner, and
    # would fail every lattice programme ever compiled.  It was a false positive, not a
    # discovery, and the honest verdict on WHICH waveform drives which site is silence:
    # with a per-site switch the assignment of sites to channels is free, so the document
    # simply does not say.
    #
    # What the document does say is how many channels exist.  An instruction that asks for
    # `k` distinct lab-frame directions needs `k` of them, whatever the layout and whatever
    # the switch assignment -- so `k > len(groups)` is a real, layout-independent
    # impossibility, and it is the only one available at this level of description.
    acts, spur_sites = spur_actions(v)
    free = {}
    for m in v.moves:
        # a spur is the mirrored case, and it has its own clause below: a dock on the top
        # rail moves an ion down while a dock on the bottom rail moves one up, and one
        # waveform on symmetric spur electrodes does both.  In the lab frame those look
        # like two directions, and judging them there would fail every ring ever compiled.
        if (m.seg.loop is not None or dev.nodes[m.src].kind != "site"
                or m.src in spur_sites or m.dst in spur_sites):
            continue
        a, b = dev.nodes[m.src].pos, dev.nodes[m.dst].pos
        free[m.src] = f"dir:{round(b[0] - a[0], 6):+g},{round(b[1] - a[1], 6):+g}"
    want = sorted(set(free.values()))
    if len(want) > len(plane.groups):
        out.append(Violation(
            "R4", v.instr.id,
            f"off any named path: {len(free)} ions are asked to move in {len(want)} "
            f"different directions at once (e.g. {want[0]} and {want[1]}), but the "
            f"device declares {len(plane.groups)} channels; that needs {len(want)}"))

    # the spurs: every acting spur must do the same thing, and without per-site switches
    # every rider standing beside a dock must dock (inward) and every docked rider must
    # leave (outward) together
    if acts:
        on_loop: set[str] = set()
        for lp in dev.loops.values():
            on_loop.update(lp.nodes)
        inward = any(a == "spur:inward" for a in acts.values())
        if inward:
            must = {s for s in spur_sites if s in on_loop and occ.get(s, 0) > 0}
        else:
            must = {s for s in spur_sites if s not in on_loop and occ.get(s, 0) > 1}
        judge("on the spurs", acts, must)
    return out


def r4b_intra_inter(v: CycleView) -> list[Violation]:
    out = []
    if v.instr.type == "simd":
        if v.instr.mode not in ("intra", "inter"):
            out.append(
                Violation("R4b", v.instr.id, f"transport cycle has mode {v.instr.mode!r}")
            )
        if v.instr.pairs or v.instr.gate:
            out.append(
                Violation(
                    "R4b",
                    v.instr.id,
                    "a cycle carries both transport and gates: intra- and inter-trap "
                    "control pathways are distinct and cannot overlap",
                )
            )
    return out


def r5_no_exchange(v: CycleView) -> list[Violation]:
    seen: dict[str, set[tuple[str, str]]] = defaultdict(set)
    out = []
    for m in v.moves:
        seen[m.seg.id].add((m.src, m.dst))
    for sid, pairs in seen.items():
        for src, dst in pairs:
            if (dst, src) in pairs:
                out.append(
                    Violation(
                        "R5",
                        v.instr.id,
                        f"ions exchange positions across segment {sid} in one step",
                    )
                )
                break
    return out


def r6_capability(v: CycleView) -> list[Violation]:
    out = []
    arch = v.arch
    if v.instr.type == "gate":
        for site in v.gate_sites():
            if not arch.can(site, "gate"):
                zt = arch.device.nodes[site].zone_type
                out.append(
                    Violation(
                        "R6", v.instr.id, f"gate at {site} whose zone type {zt!r} has gate=false"
                    )
                )
    elif v.instr.type in ("measure", "reset"):
        for ion in v.instr.ions:
            site = v.pos_before.get(ion)
            if site is None:
                out.append(Violation("R6", v.instr.id, f"{v.instr.type} on unplaced ion {ion}"))
            elif not arch.can(site, "spam"):
                out.append(
                    Violation("R6", v.instr.id, f"{v.instr.type} at {site}: no spam capability")
                )
    elif v.instr.type == "cool":
        ions = v.instr.ions or tuple(v.pos_before)
        for ion in ions:
            site = v.pos_before.get(ion)
            if site is None:
                out.append(Violation("R6", v.instr.id, f"cool on unplaced ion {ion}"))
            elif not arch.can(site, "cool"):
                out.append(Violation("R6", v.instr.id, f"cool at {site}: no cool capability"))
    return out


def r6b_colocation(v: CycleView) -> list[Violation]:
    if v.instr.type != "gate":
        return []
    out = []
    declared = set(v.instr.sites)
    for a, b in iter_pairs(v.instr):
        sa, sb = v.pos_before.get(a), v.pos_before.get(b)
        if sa is None or sb is None:
            out.append(Violation("R6b", v.instr.id, f"gate on unplaced ion(s) {a}, {b}"))
            continue
        if sa != sb:
            out.append(
                Violation("R6b", v.instr.id, f"2Q gate on {a}@{sa} and {b}@{sb}: not co-located")
            )
        elif declared and sa not in declared:
            out.append(
                Violation(
                    "R6b",
                    v.instr.id,
                    f"gate on {a},{b} happens at {sa} but the instruction declares {sorted(declared)}",
                )
            )
    return out


def r7_thermal(v: CycleView) -> list[Violation]:
    if v.instr.type != "gate":
        return []
    budget = v.gate_budget()
    out = []
    for a, b in iter_pairs(v.instr):
        for ion in (a, b):
            n = v.quanta.get(ion, 0.0)
            if n > budget:
                out.append(
                    Violation(
                        "R7",
                        v.instr.id,
                        f"ion {ion} enters a 2Q gate at n-bar={n:.3f} > {budget}; "
                        f"a cooling operation must precede it",
                    )
                )
    return out


def r8_bijection(v: CycleView) -> list[Violation]:
    out = []
    if set(v.pos_before) != set(v.pos_after):
        lost = sorted(set(v.pos_before) - set(v.pos_after))[:5]
        made = sorted(set(v.pos_after) - set(v.pos_before))[:5]
        out.append(
            Violation("R8", v.instr.id, f"ion set changed outside load/unload (lost {lost}, new {made})")
        )
    once: Counter[str] = Counter(p.ion for p in v.instr.participants)
    for ion, n in once.items():
        if n > 1:
            out.append(
                Violation(
                    "R8",
                    v.instr.id,
                    f"ion {ion} is a participant {n} times in one cycle; the ion->site "
                    f"map would not be a function",
                )
            )
    # the ion's declared origin is the FIRST resolved hop's source, not the last:
    # a participant whose `via` crosses several segments produces several ResolvedMoves,
    # and the intermediate nodes are not where the ion started
    origin: dict[str, str] = {}
    for m in v.moves:
        origin.setdefault(m.ion, m.src)
    for ion, before in v.pos_before.items():
        after = v.pos_after.get(ion)
        if after == before:
            continue
        if ion not in origin:
            out.append(
                Violation("R8", v.instr.id, f"ion {ion} moved {before} -> {after} with no participant")
            )
        elif origin[ion] != before:
            out.append(
                Violation("R8", v.instr.id, f"ion {ion} declared from {origin[ion]} but was at {before}")
            )
    return out


def r11_unidirectional(v: CycleView) -> list[Violation]:
    """Shuttling is unidirectional per path.

    Within one cycle every ion moving along a given loop must move the same way.  The
    complementary half of R11 -- that a trap connecting to more than two shuttling paths
    needs a junction -- is a property of the architecture rather than of a cycle, and is
    checked once per program by `architecture_violations`.
    """
    out = []
    per_loop: dict[str, set[int]] = defaultdict(set)
    for m in v.moves:
        loop = m.seg.loop
        if loop is None:
            continue
        seq = v.arch.device.loops[loop].nodes
        idx = {n: i for i, n in enumerate(seq)}
        k = len(seq)
        per_loop[loop].add((idx[m.dst] - idx[m.src]) % k)
    for loop, deltas in per_loop.items():
        if len(deltas) > 1:
            out.append(
                Violation(
                    "R11",
                    v.instr.id,
                    f"ions move along loop {loop} by {sorted(deltas)} in one cycle; "
                    f"shuttling is unidirectional per path",
                )
            )
    return out


def concurrency_violations(arch: Architecture, prog) -> list[Violation]:
    """R4 and R4b across *time*, once a program carries explicit `t0`/`t1`.

    One instruction is one class, so the per-cycle check is trivially satisfied and says
    nothing about a machine that can drive several classes at once. The real constraint
    lives between instructions that OVERLAP IN TIME: at any instant, at most
    `max_simd_classes_per_cycle` distinct movement classes may be active (R4), and
    intra- and inter-trap transport may never be active together (R4b).

    Without explicit times a program is a strict sequence and nothing overlaps, so this
    check is a no-op -- which is the honest answer for a program that has not been
    scheduled, not a pass.
    """
    out: list[Violation] = []
    timed = [i for i in prog.instructions
             if i.t0 is not None and i.t1 is not None and i.t1 > i.t0]
    if not timed:
        return out
    limit = arch.max_simd_classes()

    # sweep the interval endpoints; between two consecutive endpoints the active set is
    # constant, so checking there checks every instant
    points = sorted({i.t0 for i in timed} | {i.t1 for i in timed})
    for a, b in zip(points, points[1:]):
        mid = (a + b) / 2
        live = [i for i in timed if i.t0 <= mid < i.t1]
        transport = [i for i in live if i.type == "simd"]
        classes = {i.cls for i in transport if i.cls}
        if len(classes) > limit:
            out.append(Violation(
                "R4", transport[0].id,
                f"{len(classes)} movement classes active together at t={mid:.3f} us "
                f"({sorted(classes)}) but the machine drives {limit}"))
        modes = {i.mode for i in transport if i.mode}
        if len(modes) > 1:
            out.append(Violation(
                "R4b", transport[0].id,
                f"intra- and inter-trap transport overlap at t={mid:.3f} us; they use "
                f"distinct control pathways"))
    return out


def _independent_blocks(plane, sites: Sequence[str]) -> int:
    """How many DIFFERENT things this channel map can ask these sites to do at once.

    Two sites that share a channel are welded together: one channel carries one
    waveform.  So the achievable number of distinct simultaneous actions is the number
    of connected components of the site--channel bipartite graph restricted to `sites`.
    Under `broadcast` that is 1 however many channels there are; under `direct` it is
    len(sites); under an `explicit` map it is the number of groups that actually
    partition them.  This is the number R19's message reports as `available`; the
    VERDICT comes from `ControlPlane.drivable`, which is strictly finer -- 4 blocks do
    not help if the direction assignment is not constant on each of them.
    """
    parent: dict[str, str] = {s: s for s in sites}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    inside = set(sites)
    for g in plane.groups:
        members = sorted(g.sites & inside)
        for m in members[1:]:
            union(members[0], m)
    return len({find(s) for s in sites}) if sites else 0


def _closed_shift_classes(arch: Architecture) -> list[str]:
    """The ids of every declared `shift` class whose orbit is a CLOSED path."""
    dev = arch.device
    out = []
    for cls_id, spec in sorted(arch.simd_classes.items()):
        if str(spec.get("type", "shift")) != "shift":
            continue
        loop = dev.loops.get(str(spec.get("orbit", "")))
        if loop is not None and loop.closed:
            out.append(cls_id)
    return out


def r4c_unjudged(arch: Architecture, instr: Instruction) -> str | None:
    """Why R4c could reach no verdict on this instruction's claim, or `None`.

    R4c's clauses each need an input the architecture may simply not declare, and every
    one of those paths used to `return` an empty violation list -- indistinguishable, in
    the report, from "checked and found nothing".  That is the false green
    `docs/notes.md` 5 exists to catalogue, and the sibling rule already has the cure
    (`r19_scope`).  This is the per-CLAIM form, because the missing input depends on
    which clause the claim lands in: a device may be able to judge a transport broadcast
    and not an optical one.
    """
    kind = broadcast_kind(instr)
    if not kind:
        return None
    if kind not in BROADCASTS:
        return (f"declares broadcast={kind!r}, which is not one of "
                f"{', '.join(BROADCASTS)}; R4c judges only the words it defines")
    plane = arch.control_plane
    if instr.type == "simd":
        if not plane.declared or not plane.groups:
            return (f"{arch.name} declares no control.channels, so there is nothing to "
                    f"judge a transport broadcast against")
        if kind == "per_direction":
            return ("'per_direction' states no count -- the device supplies it -- and "
                    "R4c defers the producibility question to R4d, so this claim is "
                    "recorded and not judged")
        return None
    if instr.type == "cool":
        try:
            arch.primitives.scalar("cool")
        except KeyError:
            return f"{arch.name} declares no primitives.cool to judge broadcastable against"
        return None
    if instr.type in ("gate", "measure", "reset"):
        if not (arch.control.get("optical") or {}):
            return (f"{arch.name} declares no control.optical, so there is nothing to "
                    f"judge an optical broadcast against")
        if not str((arch.control.get("optical") or {}).get("addressing", "")):
            return (f"{arch.name} declares control.optical with no `addressing`, so the "
                    f"beam's reach is unstated")
        return None
    return f"R4c has no clause for an instruction of type {instr.type!r}"


def r19_scope(arch: Architecture) -> str | None:
    """Why R19b said nothing about this architecture, or `None` if it reached a verdict.

    Silence is not a pass, and this is the function that keeps it from being reported as
    one.  R19b is a CONDITIONAL claim about a lab-frame tiling; a device that tiles along
    the path has discharged it by declaration, not by check, and a "R19b passed" that
    meant "this device is not lab-frame" would be exactly the false green
    `docs/notes.md` 5 catalogues.  So R19b is `checked` only where it can fail.
    """
    plane = arch.control_plane
    if not plane.declared or not plane.groups:
        return (f"{arch.name} declares no control.channels, so no claim is made about "
                f"what drives its rotation")
    if plane.frame != "lab":
        return (f"{arch.name} declares control.channels.frame={plane.frame!r}: the "
                f"tiling follows the trap axis, so one waveform drives a whole path "
                f"however it bends and R19b's premise does not apply")
    if not _closed_shift_classes(arch):
        return (f"{arch.name} declares no shift class on a closed path, so it never "
                f"claims it can rotate rigidly and there is nothing to drive")
    return None


def r19_lab_frame_channels(arch: Architecture) -> list[Violation]:
    """R19b -- a lab-frame conveyor needs a channel group per axis direction.

    The architecture-level sibling of R4d, and it exists because the two rules read the
    same rigid shift in two different frames.

    `path_actions` gives every site on a named path the SAME action, `"L0:+1"`, and says
    so: "a named path is one conveyor, so 'forward one slot' is the same instruction to
    every site on it, **however the path bends in the lab frame**."  That is a claim
    about the metal, and it is true of H2 -- one continuous RF null whose curved end
    zones are ordinary conveyor regions on the same `{a,b,c}` tiling as the straights
    (2305.03828, `docs/PLAN.md:132`, `generators.py:404-406`).  It is false of a machine
    whose electrodes are tiled on the chip axes, where "+x" and "-x" are two waveforms
    and a bend needs its own.  Nothing in the graph decides which machine this is, so
    the device declares it: `control.channels.frame`, `"path"` (default) or `"lab"`.

    Three things make this an ARCHITECTURE check and not a per-cycle one:

    * the count is already a device property -- `len(Device.corners(loop))`, cached,
      printed by `python -m qccd show`;
    * on a closed path the displacements telescope to zero, so a rigid rotation always
      needs >= 3 directions and 4 on anything axis-aligned.  Fired per cycle it would be
      a theorem, not a check;
    * it has no free program variable.  It quantifies over (device, channel map, the
      shift classes the device DECLARES) and reaches a verdict with no program at all,
      which is exactly R11(b)'s shape.

    Conditioned twice on a declaration, never on geometry alone: the device must declare
    `frame: "lab"`, and it must declare a `shift` class whose `orbit` is a closed loop.
    A lab-frame device that never claims it can rotate is not judged.
    """
    plane = arch.control_plane
    if not plane.declared or not plane.groups or plane.frame != "lab":
        return []
    dev = arch.device
    out: list[Violation] = []

    # One verdict per (path, per-site direction ASSIGNMENT), listing every class that
    # asks for it.  Keyed on the assignment and not on the direction SET, because the
    # two are not the same question: rotate_cw and rotate_ccw take the same four
    # directions {+x,-x,+y,-y} but assign them to different sites, and a four-group map
    # cut for one of them drives the other nowhere.  Keying on the set would check
    # delta=+1 only and pass a map that cannot reverse.
    #
    # `delta` is normalized to its sign: `replay.py:123-161` decomposes a |delta| > 1
    # template into |delta| UNIT sub-cycles and rule-checks each, so the hop the
    # hardware actually drives is the unit one.
    seen: dict[tuple[str, tuple[tuple[str, str], ...]], list[str]] = {}
    deltas: dict[tuple, int] = {}
    for cls_id in _closed_shift_classes(arch):
        spec = arch.simd_classes[cls_id]
        orbit = str(spec.get("orbit", ""))
        delta = int(spec.get("delta", 1) or 1)
        step = 1 if delta > 0 else -1
        labels, _ = dev.shift_directions(orbit, step)
        key = (orbit, tuple(sorted(labels.items())))
        seen.setdefault(key, []).append(cls_id)
        deltas[key] = step

    for key in sorted(seen, key=lambda k: (k[0], deltas[k])):
        orbit, assignment = key
        classes = seen[key]
        step = deltas[key]
        labels, oblique = dev.shift_directions(orbit, step)
        dirs = tuple(sorted(set(labels.values())))
        # The oblique report comes FIRST and unconditionally.  Ordering it after the
        # `len(dirs) < 2` shortcut made a loop whose hops are ALL oblique -- `dirs`
        # empty, so `< 2` -- return a silent green: no axis direction is determined, no
        # verdict is possible, and the report said `passed`.
        if oblique:
            out.append(Violation(
                "R19b", -1,
                f"path {orbit!r} shifted by {step:+d} has {len(oblique)} hop(s) "
                f"with no axis direction "
                f"(e.g. {', '.join(sorted(oblique)[:4])}); `pos` is in anisotropic "
                f"lattice units, so their lab direction is not determined by the graph "
                f"and R19b counts {len(dirs)} distinct directions as a LOWER BOUND",
                severity="warning" if dirs else "error"))
        if len(dirs) < 2:
            continue                  # a straight conveyor: one direction, one channel
        actions = {n: d for n, d in labels.items() if dev.nodes[n].kind == "site"}
        need = len(dirs)
        corners = len(dev.corners(orbit))
        available = _independent_blocks(plane, sorted(actions))
        # `drivable` only judges channels that HAVE a participating site, so a map that
        # simply omits a site drives it with nothing and is judged clean -- deleting
        # wiring would buy off the rule.  A site the plane does not reach is the failure,
        # not the absence of one.  (`ControlPlane.engagement` has the same hole, so
        # `r4_drivable` inherits it; this guard is R19b-local and the plane is the right
        # place for the general fix.)
        unwired = sorted(s for s in actions if not plane.channels_of(s))
        if unwired:
            out.append(Violation(
                "R19b", -1,
                f"path {orbit!r} needs {need} distinct drives for the unit shift "
                f"({step:+d}), but {len(unwired)} of its {len(actions)} sites are on no "
                f"declared channel at all (e.g. {', '.join(unwired[:4])}); an undriven "
                f"site is not a satisfied one"))
        ok, problems = plane.drivable(actions)
        if not ok:
            welded = sum(1 for e in plane.engagement(actions) if len(e.actions) > 1)
            out.append(Violation(
                "R19b", -1,
                f"path {orbit!r} turns in {need} axis directions "
                f"({', '.join(dirs)}) and the tiling is declared frame='lab', so the "
                f"unit shift ({step:+d}) declared by "
                f"{', '.join(repr(c) for c in classes)} is "
                f"{need} different waveforms, not one. The {plane.grouping} channel "
                f"map can drive {available} independent group(s) over those "
                f"{len(actions)} sites, and {welded} channel(s) are asked for more than "
                f"one waveform at once: {problems[0]} "
                f"(the path has {corners} corner(s); on every loop the fleet ships the "
                f"two numbers agree, but they are not the same quantity -- an L-shaped "
                f"loop has 6 corners and 4 axis directions)"))
        if oblique:
            out.append(Violation(
                "R19b", -1,
                f"path {orbit!r} shifted by {step:+d} has {len(oblique)} hop(s) "
                f"with no axis direction "
                f"(e.g. {', '.join(sorted(oblique)[:4])}); `pos` is in anisotropic "
                f"lattice units, so their lab direction is not determined by the graph "
                f"and R19b counts {need} distinct directions as a LOWER BOUND",
                severity="warning"))
    return out


def architecture_violations(arch: Architecture) -> list[Violation]:
    """Program-level checks that need the architecture but no state.

    R11's structural half: every node the graph makes a junction has to be *priceable*
    at that degree, or the architecture cannot charge for what it built.  R18 then reads
    the price off the degree.  R19b asks the same kind of question of the control plane:
    can the wiring drive the rigid shift the device says it has?
    """
    out: list[Violation] = []
    dev = arch.device
    try:
        curve = arch.primitives.degree_curve("junction_cross")
    except KeyError:
        curve = None
    for nid in dev.junction_nodes:
        deg = dev.degree(nid)
        if curve is None or curve.get(deg) is None:
            out.append(
                Violation(
                    "R11",
                    -1,
                    f"node {nid} has degree {deg} but the architecture prices no "
                    f"junction_cross at degree {deg}",
                )
            )
    out += r19_lab_frame_channels(arch)
    return out


# ---------------------------------------------------------------- R19-R21: geometry

#: The limits a document may declare in `budget`; these are the surface-trap defaults.
DEFAULT_MAX_JUNCTION_DEGREE = 4
DEFAULT_MIN_RAIL_ANGLE_DEG = 60.0
#: Coincidence tolerance for R21, in lattice units.  Positions are declared numbers, so
#: a rail is "through" a node when the node is within this distance of the rail's axis.
RAIL_EPS = 1e-6
#: Slack on R20's angle, in degrees.  Generators store COMPUTED positions, so a corner drawn
#: at exactly the limit comes back a hair under it: a surface17 design whose rails meet at
#: 60 degrees reads 59.99998, and a tolerance of 1e-9 failed it.  A thousandth of a degree is
#: far below anything a drawing or a fabricated trap can mean, and far above float noise.
R20_TOL_DEG = 1e-3


def geometry_limits(arch: Architecture) -> tuple[int, float]:
    """`(max_junction_degree, min_rail_angle_deg)` from the document's `budget`, else the
    surface-trap defaults (4 rails at a junction, 60 degrees between rails)."""
    b = arch.budget or {}
    return (int(b.get("max_junction_degree", DEFAULT_MAX_JUNCTION_DEGREE)),
            float(b.get("min_rail_angle_deg", DEFAULT_MIN_RAIL_ANGLE_DEG)))


def _xy(pos) -> tuple[float, float]:
    return (float(pos[0]), float(pos[1]) if len(pos) > 1 else 0.0)


def rail_angle_deg(dev, node_id: str, seg_a: str, seg_b: str) -> float:
    """The angle, in degrees, between two rails leaving `node_id`: each rail's direction
    is the straight line from the node to the rail's other end."""
    o = _xy(dev.nodes[node_id].pos)
    a = _xy(dev.nodes[dev.segments[seg_a].other(node_id)].pos)
    b = _xy(dev.nodes[dev.segments[seg_b].other(node_id)].pos)
    ax, ay, bx, by = a[0] - o[0], a[1] - o[1], b[0] - o[0], b[1] - o[1]
    la, lb = math.hypot(ax, ay), math.hypot(bx, by)
    if la == 0.0 or lb == 0.0:
        return 0.0
    c = (ax * bx + ay * by) / (la * lb)
    c = 1.0 if c > 1.0 else -1.0 if c < -1.0 else c
    return math.degrees(math.acos(c))


def _point_on_segment(p, a, b, eps: float = RAIL_EPS) -> bool:
    """Is `p` strictly inside the straight segment `a`-`b` (not at either end)?"""
    abx, aby = b[0] - a[0], b[1] - a[1]
    apx, apy = p[0] - a[0], p[1] - a[1]
    l2 = abx * abx + aby * aby
    if l2 == 0.0:
        return False
    cross = abx * apy - aby * apx
    if abs(cross) > eps * math.sqrt(l2):
        return False
    t = (apx * abx + apy * aby) / l2
    return eps < t < 1.0 - eps


def _segments_cross(a, b, c, d, eps: float = RAIL_EPS) -> bool:
    """Do the straight segments `a`-`b` and `c`-`d` cross at an interior point of both?
    Touching at an end or running collinear is not a crossing here: the shared-node case
    is excluded by the caller, and collinear overlap is caught as a node on a rail."""
    def orient(p, q, r):
        return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])
    o1, o2, o3, o4 = orient(a, b, c), orient(a, b, d), orient(c, d, a), orient(c, d, b)
    return (o1 > eps and o2 < -eps or o1 < -eps and o2 > eps) and \
           (o3 > eps and o4 < -eps or o3 < -eps and o4 > eps)


def geometry_violations(arch: Architecture) -> list[Violation]:
    """R19, R20 and R21: the shape of the rail graph, judged from the declared node
    positions alone.  These need no programme and no technology; they say whether the
    drawing is a surface trap at all.

    R19  no node has more rails than `budget.max_junction_degree` (default 4)
    R20  at every node with two or more rails, any two of them subtend at least
         `budget.min_rail_angle_deg` (default 60)
    R21  rails are planar: no rail passes through a node it does not end at, and no
         two rails cross except at a node they share
    """
    out: list[Violation] = []
    dev = arch.device
    max_deg, min_ang = geometry_limits(arch)
    for nid in sorted(dev.nodes):
        deg = dev.degree(nid)
        if deg > max_deg:
            out.append(Violation(
                "R19", -1,
                f"node {nid} has degree {deg}, but a junction on this device may join at "
                f"most {max_deg} rails (budget.max_junction_degree)"))
        segs = list(dev.incidence[nid])
        for i in range(len(segs)):
            for j in range(i + 1, len(segs)):
                ang = rail_angle_deg(dev, nid, segs[i], segs[j])
                if ang < min_ang - R20_TOL_DEG:
                    out.append(Violation(
                        "R20", -1,
                        f"rails {segs[i]} and {segs[j]} meet at {nid} at {ang:.1f} degrees, "
                        f"less than the {min_ang:g} degrees the device requires "
                        f"(budget.min_rail_angle_deg)"))
    pos = {nid: _xy(n.pos) for nid, n in dev.nodes.items()}
    sids = sorted(dev.segments)
    boxes = {}
    for sid in sids:
        a, b = dev.segments[sid].ends
        pa, pb = pos[a], pos[b]
        boxes[sid] = (min(pa[0], pb[0]) - RAIL_EPS, min(pa[1], pb[1]) - RAIL_EPS,
                      max(pa[0], pb[0]) + RAIL_EPS, max(pa[1], pb[1]) + RAIL_EPS)
    for sid in sids:
        a, b = dev.segments[sid].ends
        x0, y0, x1, y1 = boxes[sid]
        for nid in sorted(dev.nodes):
            if nid == a or nid == b:
                continue
            p = pos[nid]
            if p[0] < x0 or p[0] > x1 or p[1] < y0 or p[1] > y1:
                continue
            if _point_on_segment(p, pos[a], pos[b]):
                out.append(Violation(
                    "R21", -1,
                    f"rail {sid} ({a}-{b}) passes through node {nid}, which it does not "
                    f"end at; a rail may only meet a node it is joined to"))
    for i in range(len(sids)):
        s1 = sids[i]
        a, b = dev.segments[s1].ends
        bx0, by0, bx1, by1 = boxes[s1]
        for j in range(i + 1, len(sids)):
            s2 = sids[j]
            c, d = dev.segments[s2].ends
            if a == c or a == d or b == c or b == d:
                continue
            cx0, cy0, cx1, cy1 = boxes[s2]
            if cx0 > bx1 or cx1 < bx0 or cy0 > by1 or cy1 < by0:
                continue
            if _segments_cross(pos[a], pos[b], pos[c], pos[d]):
                out.append(Violation(
                    "R21", -1,
                    f"rails {s1} ({a}-{b}) and {s2} ({c}-{d}) cross without a junction; "
                    f"rails may only cross at a node they share"))
    return out


# ---------------------------------------------------------------- R22: one waveform

def motion_signature(v: CycleView, ion: str) -> str:
    """What one ion does in this cycle, as the waveform it needs: the class and, hop by
    hop, the direction -- along a named path as `L0:+1`, on a spur as `spur:inward` /
    `spur:outward`, and anywhere else as the lab-frame direction: `+x`, `-y` along an
    axis, `+x+y@30` off one (see `direction_label`).

    Two ions with the same signature ride the same waveform; two with different ones
    need two cycles under broadcast control.  The compiler's uniformising pass and R22
    agree because they both call this.
    """
    dev = v.arch.device
    on_loop = loop_node_set(dev)
    hops = [hop_label(dev, on_loop, m.src, m.dst, m.seg) for m in v.moves if m.ion == ion]
    return f"{v.instr.cls or 'shuttle'} {','.join(hops)}"


def loop_node_set(dev) -> frozenset[str]:
    """Every node that lies on a named loop or path."""
    out: set[str] = set()
    for lp in dev.loops.values():
        out.update(lp.nodes)
    return frozenset(out)


def conveyor_nodes(dev) -> frozenset[str]:
    """Every node of a CLOSED loop -- a conveyor, whose slots ride one moving potential --
    which the split/merge price asks about (`replay.move_entails`): a hop from one to a dead
    end is a dock.  Closed as the RAILS say: as many rails carry the loop's id as it has nodes
    (an open path of k nodes has k - 1).  Read off the rails rather than `Loop.closed`, because
    the browser is handed the loops as bare node lists and the rails with their `loop`, and it
    must decide this exactly as the replay does (`_conveyorNodes` in engine.js)."""
    count = Counter(s.loop for s in dev.segments.values() if s.loop is not None)
    out: set[str] = set()
    for lid, lp in dev.loops.items():
        if len(lp.nodes) > 2 and count.get(lid, 0) >= len(lp.nodes):
            out.update(lp.nodes)
    return frozenset(out)


def rails_to_loop(dev, on_loop, node: str) -> int:
    """How many rails join `node` to a node on a named path.

    A spur is a dead end, so its off-path end has exactly ONE: a dock, or the first trap
    of a longer spur.  A trap with two is a chord -- both its ends are on the path, as on
    a loop declared through junctions -- and an ion crossing it is translated, not
    docked.  R22 (`hop_label`) and R4d (`spur_actions`) both ask this, so they agree on
    what a spur is.
    """
    return sum(1 for sid in dev.incidence[node] if dev.segments[sid].other(node) in on_loop)


#: Added before `direction_label` rounds an angle to whole degrees, so that a rail at
#: exactly x.5 degrees (a chord of an 8-site circle runs at 112.5) rounds the same way in
#: Python, OCaml and JavaScript.  Their `atan2` can come from different libms (V8 ships
#: its own) and may differ in the last bit; without the nudge
#: `floor(112.49999999999999 + 0.5)` and `floor(112.5 + 0.5)` would label one hop 112 in
#: the verifier and 113 in the router.  A last-bit difference is ~1e-14 degrees, far
#: inside the nudge, and no rail anyone draws sits 1e-9 degrees below a half degree.
HOP_ANGLE_TIE = 1e-9


def direction_label(dx: float, dy: float) -> str:
    """A hop's lab-frame direction, as R22 labels a hop that has no path or spur to be
    labelled by: `+x`, `-y` (or `0`) along an axis, and off an axis the signs AND the
    angle, `+x+y@30` -- whole degrees counter-clockwise from +x, in [0, 360).

    The signs alone were the label until 2026-10 (issue #19), and they are too coarse:
    rails at 30 and 60 degrees both read `+x+y`, so R22 let one broadcast waveform drive
    two hops in two directions.  Only PARALLEL hops share a waveform, so the angle is
    part of the label.  Whole degrees, so that a 60-degree rail a generator stored as
    59.99998 is still parallel to one stored as 60.0; `floor(x + 0.5)` rather than
    `round`, whose half-to-even has no twin in OCaml or JavaScript.  The signs stay in
    front so that an axis-aligned hop -- every hop on a grid, a ladder or a rectangular
    ring -- keeps its old label byte for byte; and a hop at 45 degrees is `+x+y@45` like
    any other.
    """
    sx = "+x" if dx > RAIL_EPS else "-x" if dx < -RAIL_EPS else ""
    sy = "+y" if dy > RAIL_EPS else "-y" if dy < -RAIL_EPS else ""
    if not (sx and sy):
        return (sx + sy) or "0"
    deg = math.degrees(math.atan2(dy, dx))
    if deg < 0.0:
        deg += 360.0
    return f"{sx}{sy}@{math.floor(deg + 0.5 + HOP_ANGLE_TIE) % 360}"


def hop_label(dev, on_loop, src: str, dst: str, seg) -> str:
    """One hop's motion label, the unit R22's signature is made of: `L0:+1` along a
    named path, `spur:inward` / `spur:outward` on a spur, else the lab-frame direction
    (`direction_label`)."""
    loop = seg.loop
    # CLOSED loops only.  A rotation is one waveform whose ions move in different lab-frame
    # directions, so the loop-relative step is the honest label there.  An open path's `+1`
    # is a plain translation, and two parallel rails shifted the same way are one waveform:
    # labelling those `TOP:+1` and `BOTTOM:+1` invents a difference the electrodes do not
    # have, and made R22 refuse a legal shift of both rails of a ladder.
    if loop is not None and loop in dev.loops and dev.loops[loop].closed:
        seq = dev.loops[loop].nodes
        if src in seq and dst in seq:
            k = len(seq)
            d = (seq.index(dst) - seq.index(src)) % k
            d = d if d <= k // 2 else d - k
            return action_label(loop, d)
    # A spur is labelled by which way it is taken, not by where it points: one waveform
    # on symmetric spur electrodes docks the riders above a rail and below it alike.
    # That holds only for a DEAD END, whose off-path end has one rail to the path.  A trap
    # between two path nodes is a chord, and labelling it this way gave J1->T->J2 and
    # J2->T->J1 the same signature `spur:inward,spur:outward` -- two opposite
    # translations on one waveform (issue #18).  A chord is labelled by direction.
    if loop is None and (src in on_loop) != (dst in on_loop):
        if rails_to_loop(dev, on_loop, dst if src in on_loop else src) == 1:
            return "spur:inward" if src in on_loop else "spur:outward"
    a, b = _xy(dev.nodes[src].pos), _xy(dev.nodes[dst].pos)
    return direction_label(b[0] - a[0], b[1] - a[1])


def r22_uniform_motion(v: CycleView) -> list[Violation]:
    """R22.  Under broadcast control one cycle is one waveform, so every ion that moves in
    a cycle must do the exact same thing; a site may opt out, never do something else."""
    if v.instr.type != "simd" or not v.moves:
        return []
    if str(v.arch.control.get("model", "simd_classes")) == "direct":
        return []
    ions: list[str] = []
    for m in v.moves:
        if m.ion not in ions:
            ions.append(m.ion)
    sigs = sorted({motion_signature(v, ion) for ion in ions})
    if len(sigs) <= 1:
        return []
    return [Violation(
        "R22", v.instr.id,
        f"{len(ions)} ions move in {len(sigs)} different ways in one cycle "
        f"({sigs[0]} and {sigs[1]}); one cycle is one waveform, so unlike motions need "
        f"{len(sigs)} cycles")]


# ---------------------------------------------------------------- R23: junctions are crossed
#
# R2 says how MANY ions a junction holds at an instant (one).  It does not say an ion may
# stay, and a router that reads it as a capacity parks ions there: on a hexagon lattice
# whose corners were declared as sites, a Steane round stopped an ion on a corner 77 times,
# once for 17 instructions, with empty traps on every side (reported 2026-09-29).  An ion
# standing where three rails meet blocks every route through it.
#
# Two things are NOT that, and the rule says so rather than failing them:
#
#   * a slot of a loop the programme ROTATES.  A conveyor carries every ion on it through
#     every slot, the dock slots of a ring included; the ion is being conveyed, and it is
#     the device's design, not a router's choice, that the slot has a spur on it.
#   * a device with NO ROOM off its junctions.  If the traps where fewer than three rails
#     meet cannot hold the programme's ions, some ion has to stand on a crossing.
#
# Room is counted the way the compiler counts it (`Arch.eff_capacity`): a trap's capacity,
# capped at R13's chain limit.

#: R13's bound on a chain that will host a gate; the compiler's `gate_chain_limit`.
R23_CHAIN_LIMIT = 15


def r23_junctions_crossed(v: CycleView) -> list[Violation]:
    """R23.  Reported once per stay, at the first cycle the ion is seen resting."""
    dev = v.arch.device
    cache = v.config if isinstance(v.config, dict) else {}
    facts = cache.get("_r23")
    if facts is None or facts[0] is not dev:
        junctions = frozenset(dev.junction_nodes)
        room = sum(min(n.capacity, R23_CHAIN_LIMIT) for i, n in dev.nodes.items()
                   if n.kind == "site" and i not in junctions)
        conveyor = frozenset(n for lid in (v.config.get("rotated_loops") or ())
                             if lid in dev.loops for n in dev.loops[lid].nodes)
        facts = (dev, junctions - conveyor, room, set())
        cache["_r23"] = facts
    _, parked_on, room, resting = facts
    if not parked_on or room < len(v.pos_after):
        resting.clear()
        return []
    now = {(ion, s) for ion, s in v.pos_after.items() if s in parked_on}
    new = sorted(now - resting)
    resting.clear()
    resting.update(now)
    return [Violation(
        "R23", v.instr.id,
        f"ion {ion} comes to rest on junction {s} ({dev.degree(s)} rails meet there) while "
        f"the traps off the junctions have room for all {len(v.pos_after)} ions "
        f"({room} places); a junction is crossed in one move, not stood on")
        for ion, s in new]


def r12_intra_parallelism(v: CycleView) -> list[Violation]:
    if v.instr.type != "gate":
        return []
    per_site: Counter[str] = Counter()
    for operands in iter_operands(v.instr):
        # intra-trap parallelism is 1 for a gate of ANY arity: one trap, one beam
        site = v.pos_before.get(operands[0])
        if site is not None:
            per_site[site] += 1
    return [
        Violation("R12", v.instr.id, f"{n} gates in trap {site} in one cycle; intra-trap parallelism is 1")
        for site, n in per_site.items()
        if n > 1
    ]


def r13_chain_length(v: CycleView, limit: int = 15) -> list[Violation]:
    if v.instr.type != "gate":
        return []
    out = []
    for site in set(v.gate_sites()):
        occ = v.occ_before.get(site, 0)
        if occ > limit:
            out.append(
                Violation(
                    "R13",
                    v.instr.id,
                    f"2Q gate in a chain of {occ} ions at {site}; gate time degrades "
                    f"sharply above ~{limit}",
                )
            )
    return out


def r14_split_at_edge(v: CycleView) -> list[Violation]:
    """An ion must be at the end of its chain to split out of it.

    With capacity <= 2 every ion is at an edge, so the hidden 3-CX swap is free; the
    check exists so that raising capacity in a sweep does not silently stop paying it.
    """
    out = []
    for m in v.moves:
        if "split" not in m.entails:
            continue
        occ = v.occ_before.get(m.src, 0)
        if occ > 2 and not v.instr.meta.get("gate_swaps"):
            out.append(
                Violation(
                    "R14",
                    v.instr.id,
                    f"ion {m.ion} splits from a chain of {occ} at {m.src} with no "
                    f"gate_swap accounted; R14 charges 3 CX to reach the edge",
                )
            )
    return out


def _lit_zones(v: CycleView) -> tuple[str, ...]:
    """The zones an OPTICAL instruction lights, from the replayed positions.

    `gate_sites()` for a gate/measure/reset; for a `cool` it is every ion the replay
    would actually cool -- `replay.py:448` reads a broadcast cool as reaching every
    placed ion, so the lit set has to be read the same way or R4c and the replay would
    be talking about two different beams.
    """
    instr = v.instr
    if instr.type == "cool":
        ions = instr.ions or (tuple(v.pos_before) if instr.broadcast else ())
        seen: list[str] = []
        for ion in ions:
            site = v.pos_before.get(ion)
            if site is not None and site not in seen:
                seen.append(site)
        return tuple(seen)
    return v.gate_sites()


def r4c_broadcast(v: CycleView) -> list[Violation]:
    """R4c -- the broadcast an instruction CLAIMS, checked against the device.

    R4 says a class fixes (type, direction) and participation is variadic.  What no TSIR
    document has ever said is whether the participants of one cycle are driven by ONE
    waveform or by one waveform each: `{"type":"simd","class":"shuttle",...}` reads
    identically on `deck_unit_cell` (broadcast wiring, 44 DACs) and on `grid9x9` (direct
    wiring, 5,760 DACs), which are the same 225-node graph.  `broadcast` is the claim,
    and this is the check.

    THE INSTRUCTION DECLARES INTENT, NEVER A DEVICE FACT.  It names no channel -- a
    ring144 rotation engages `linear_h`, `linear_v` and `junction` groups at once, so a
    singular channel field would be a category error -- and it states no count, because
    the number of distinct drives is `len(Device.corners(loop))`, a cached device
    property `python -m qccd show` already prints.  The message below is the only place
    that number appears, and it is computed off the device.

    Four clauses:

    * `"one"` on TRANSPORT -- the cycle must need exactly one action signature in the
      frame the device declares (`control.channels.frame`).  On a path-frame tiling a
      whole rigid rotation is one waveform, which is H2's `{a,b,c}` conveyor
      (2305.03828); on a lab-frame tiling the same rotation is one per direction the
      path turns into, and the claim is false.  This is the clause that makes the two
      readings distinguishable IN THE FILE.
    * `"per_site"` -- no two acting sites may share a channel, or they are welded to one
      waveform and the claim of independent addressing is false.
    * `"one"` on OPTICS -- lighting more than one zone from one beam needs addressing
      that can reach them: `control.optical.addressing`.  `steerable_raman` steers to
      one zone at a time; only a `global_beam` sheet covers many.  Scoped to
      gate/measure/reset: cooling is not steered (R7c, and every device's own
      `primitives.cool` says `scope: "global"`), so a `cool` is judged against
      `primitives.cool.broadcastable` instead.
    * `"one"` on OPTICS without `per_zone_switch` -- a zone that cannot opt out is lit
      whether or not it was named, so a broadcast naming a proper subset of the occupied
      capable zones is not producible.  This is `switch_per_site`'s optical twin, and it
      is the branch `stationary_chain` exercises.

    `"per_direction"` asserts a PARTITION, not a cardinality, so it never fails on the
    count -- only through `drivable`, which is R4d's job and stays there.  Silence is not
    a pass: an instruction that claims nothing is not judged, and a device that declares
    neither `control.channels` nor `control.optical` is not judged either.
    """
    kind = broadcast_kind(v.instr)
    if kind is None or kind not in BROADCASTS:
        return []
    arch, instr = v.arch, v.instr
    out: list[Violation] = []

    if instr.type == "simd" and v.moves:
        plane = arch.control_plane
        if not plane.declared or not plane.groups:
            return out
        # `per_site` is about channel SHARING, which needs no direction and no path, so
        # it reads the acting sites straight off the moves.  `one` is about how many
        # WAVEFORMS the cycle needs, which is only defined on a named path in a declared
        # frame -- off a path there is no conveyor direction, and silence is not a pass.
        acting = sorted({m.src for m in v.moves
                         if arch.device.nodes[m.src].kind == "site"})
        acts = cycle_actions(v)
        signatures = {a for labels in acts.values() for a in labels.values()}
        if kind == "one" and len(signatures) > 1:
            corners = sum(len(arch.device.corners(pth)) for pth in acts
                          if arch.device.loops[pth].closed)
            out.append(Violation(
                "R4c", instr.id,
                f"claims broadcast='one' but in this device's declared "
                f"frame={plane.frame!r} the cycle needs {len(signatures)} distinct "
                f"drives ({', '.join(sorted(signatures))}) over {len(acting)} site(s) "
                f"on path(s) {', '.join(sorted(acts))}; that count is a device property "
                f"-- len(corners) = {corners} -- not something a program can assert "
                f"away. Say broadcast='per_direction', or declare frame='path'"))
        elif kind == "per_site":
            for e in plane.engagement({s: "x" for s in acting}):
                if e.acting > 1:
                    out.append(Violation(
                        "R4c", instr.id,
                        f"claims broadcast='per_site' but channel {e.group.id!r} drives "
                        f"{e.acting} of the {len(acting)} acting site(s) with one "
                        f"waveform; independent addressing needs a channel map that "
                        f"separates them (grouping is {plane.grouping!r})"))
                    break
        return out

    if kind != "one":
        return out

    if instr.type == "cool":
        # Cooling is NOT a steered beam and must not be judged by `optical.addressing`,
        # which describes the Raman gate path.  Every shipped device declares
        # `primitives.cool` as `broadcastable: true, scope: "global"` with the note
        # "Doppler sheet beams cover the whole trap, so one cooling operation cools every
        # ion" -- which is R7c's own premise.  So the cool clause reads that primitive,
        # and nothing else.  (This gives `primitives.<name>.broadcastable` its first
        # reader; `schema.py`'s consumer table lists it as `None` today.)
        try:
            spec = arch.primitives.scalar("cool")
        except KeyError:
            return out
        if not bool(spec.get("broadcastable", False)):
            out.append(Violation(
                "R4c", instr.id,
                f"claims broadcast='one' but {arch.name} declares "
                f"primitives.cool.broadcastable=false, so cooling serializes per ion"))
        return out

    if instr.type in ("gate", "measure", "reset"):
        optical: Mapping = arch.control.get("optical") or {}
        if not optical:
            return out
        lit = _lit_zones(v)
        if not lit:
            return out
        addressing = str(optical.get("addressing", ""))
        if len(lit) > 1 and addressing and addressing != "global_beam":
            out.append(Violation(
                "R4c", instr.id,
                f"claims broadcast='one' over {len(lit)} zones "
                f"({', '.join(sorted(lit)[:4])}) but {arch.name} declares "
                f"control.optical.addressing={addressing!r}, which reaches one zone at "
                f"a time; a single beam covering many zones is 'global_beam'"))
        if not bool(optical.get("per_zone_switch", False)):
            cap = "spam" if instr.type in ("measure", "reset") else "gate"
            reachable = {s for s in v.pos_before.values() if arch.can(s, cap)}
            missed = sorted(reachable - set(lit))
            if missed:
                out.append(Violation(
                    "R4c", instr.id,
                    f"claims broadcast='one' at {len(lit)} zone(s) but {arch.name} "
                    f"declares control.optical.per_zone_switch=false, so the "
                    f"{len(missed)} other occupied {cap}-capable zone(s) cannot opt out "
                    f"and would be lit too (e.g. {', '.join(missed[:4])})"))
    return out


#: Rules evaluated once per replayed cycle.
CYCLE_RULES: Mapping[str, Callable[[CycleView], list[Violation]]] = {
    "R1": r1_capacity,
    "R2": r2_junction_exclusive,
    "R3": r3_segment_capacity,
    "R4": r4_simd_classes,
    "R4c": r4c_broadcast,
    "R4d": r4_drivable,
    "R4b": r4b_intra_inter,
    "R5": r5_no_exchange,
    "R6": r6_capability,
    "R6b": r6b_colocation,
    "R7": r7_thermal,
    "R8": r8_bijection,
    "R11": r11_unidirectional,
    "R12": r12_intra_parallelism,
    "R13": r13_chain_length,
    "R14": r14_split_at_edge,
    "R22": r22_uniform_motion,
    "R23": r23_junctions_crossed,
}


def check_cycle(view: CycleView, only: Sequence[str] | None = None) -> list[Violation]:
    out: list[Violation] = []
    for name, fn in CYCLE_RULES.items():
        if only is not None and name not in only:
            continue
        out.extend(fn(view))
    return out


def _rule_order(rule: str) -> tuple[int, str]:
    """R1 < R4 < R4b < R4d < R7 < R7b ... -- numeric first, then the letter suffix."""
    digits = "".join(c for c in rule[1:] if c.isdigit())
    return (int(digits or 0), rule)


def rule_statements() -> dict[str, dict[str, str]]:
    return {
        r: {"statement": RULE_STATEMENTS[r], "sources": RULE_SOURCES.get(r, "")}
        for r in sorted(RULE_STATEMENTS, key=_rule_order)
    }
