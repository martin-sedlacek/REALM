"""The run-log line of :func:`realm.sim.colliders.author.apply_collider_rules`, one per collider-rule mode."""
from __future__ import annotations


def off_log(collider_rows, mass_decisions) -> str:
    """Log line of ``REALM_COLLIDER_RULES=off``: what ``auto`` would change; empty when nothing."""
    would = {}
    for new, rule in collider_rows:
        if new:
            would[rule] = would.get(rule, 0) + 1
    for decision in mass_decisions:
        if decision["decision"] == "estimate":
            was = f"{decision['authored_kg']:.3g}" if decision["authored_kg"] else "none"
            would[f"mass {was}->{decision['mass_kg']:.3g}kg"] = 1
    return ("off, as shipped; auto would: " + ", ".join(f"{r} {n}" for r, n in sorted(would.items()))) if would else ""


def legacy_log(upgraded: int, hulls: int) -> str:
    "The log line of the legacy rules (coarse colliders upgraded, Newton full hulls); empty when neither."
    return f"{upgraded} coarse -> convexDecomposition, {hulls} full hulls" if upgraded or hulls else ""


def auto_log(counts: dict, hulls: int, notes) -> str:
    """Log line of the ``auto`` rules: {rule: count}, Newton full hulls and per-body mass notes."""
    if not counts and not hulls:
        return ""
    return (", ".join(f"{rule} {n}" for rule, n in sorted(counts.items())) + f"; {hulls} full hulls"
            + ("; mass: " + "; ".join(notes) if notes else ""))
