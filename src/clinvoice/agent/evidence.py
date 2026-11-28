"""Verify LLM evidence quotes against the transcript. Pure and deterministic.

Design rule 3: every non-null value must carry a quote that appears in the
transcript. A value whose quote is missing or not found is a suspected
hallucination: it is set to ``null`` and flagged, never silently kept.
"""

import copy
import logging
import re
from collections.abc import Mapping
from typing import Any

from clinvoice.models import ClinicSchema, Flag

logger = logging.getLogger(__name__)

_WHITESPACE = re.compile(r"\s+")


def normalize(text: str) -> str:
    """Light normalisation for quote matching: collapse whitespace, ignore case."""
    return _WHITESPACE.sub(" ", text).strip().casefold()


def _leaf(data: Mapping[str, Any], group: str | None, name: str) -> dict[str, Any] | None:
    holder: Any = data.get(group) if group else data
    if not isinstance(holder, dict):
        return None
    leaf = holder.get(name)
    return leaf if isinstance(leaf, dict) else None


def verify_evidence(
    schema: ClinicSchema, extraction: Mapping[str, Any], transcript: str
) -> tuple[dict[str, Any], list[Flag]]:
    """Null out every non-null value whose evidence is not in ``transcript``.

    ``extraction`` is a validated extraction dumped to a plain dict. It is not
    modified; a corrected copy and the ``evidence_unverified`` flags are returned.
    Flags never contain the value or the quote, because both may be PHI.
    """
    verified: dict[str, Any] = copy.deepcopy(dict(extraction))
    haystack = normalize(transcript)
    flags: list[Flag] = []

    for spec in schema.specs:
        leaf = _leaf(verified, spec.group, spec.name)
        if leaf is None or leaf.get("value") is None:
            continue

        evidence = leaf.get("evidence")
        if not isinstance(evidence, str) or not normalize(evidence):
            reason = "evidence quote is missing"
        elif normalize(evidence) not in haystack:
            reason = "evidence quote was not found in the transcript"
        else:
            continue

        leaf["value"] = None
        leaf["evidence"] = None
        if "unit" in leaf:
            leaf["unit"] = None
        flags.append(
            Flag(
                field=spec.path,
                kind="evidence_unverified",
                message=f"{reason}; value set to null",
            )
        )

    if flags:
        logger.warning("dropped %d value(s) with unverified evidence", len(flags))
    return verified, flags
