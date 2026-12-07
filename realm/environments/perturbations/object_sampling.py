"""Catalogue draws for V-SC, VSB-NOBJ, SB-VRB: ``rng.choice`` without replacement over the SORTED candidates."""
from __future__ import annotations


def candidates(catalog, *, category=None, exclude_categories=None, max_dim=None, exclude_packages=()):
    """Sorted catalogue entries matching the filters."""
    indexed = getattr(catalog, "candidates", None)
    if indexed is not None:
        return indexed(category=category, exclude_categories=exclude_categories, max_dim=max_dim,
                       exclude_packages=exclude_packages)
    if category is not None:
        pool = list(catalog.by_category(category))
    else:
        pool = [e for c in sorted(catalog.categories()) for e in catalog.by_category(c)]
    excluded = set(exclude_categories or ())
    out = []
    for entry in pool:
        if entry.category in excluded or entry.package in exclude_packages:
            continue
        if max_dim is not None and (entry.extent is None or max(entry.extent) > max_dim):
            continue
        out.append(entry)
    out.sort(key=lambda e: e.package)
    return out


def draw(rng, entries, n):
    """``n`` entries without replacement via one ``rng.choice`` (fewer when the pool is short)."""
    if not entries or n <= 0:
        return []
    n = min(n, len(entries))
    idx = rng.choice(len(entries), size=n, replace=False)
    return [entries[int(i)] for i in idx]


def sample_objects(rng, catalog, n, *, category=None, categories=None, exclude_categories=None,
                   max_dim=None, exclude_packages=()):
    """``n`` entries: draw 1 among those fitting ``max_dim``, draw 2 only if short; may return fewer, even []."""
    def pool(limit):
        if not categories:
            return candidates(catalog, category=category, exclude_categories=exclude_categories,
                              max_dim=limit, exclude_packages=exclude_packages)
        merged = {}
        for cat in categories:
            for e in candidates(catalog, category=cat, exclude_categories=exclude_categories,
                                max_dim=limit, exclude_packages=exclude_packages):
                merged.setdefault(e.package, e)
        return sorted(merged.values(), key=lambda e: e.package)

    chosen = draw(rng, pool(max_dim), n)
    if len(chosen) < n and max_dim is not None:
        taken = {e.package for e in chosen} | set(exclude_packages)
        rest = [e for e in pool(None) if e.package not in taken]
        chosen += draw(rng, rest, n - len(chosen))
    return chosen
