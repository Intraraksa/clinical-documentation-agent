"""Stage 3: deterministic checks (BMI, ranges, flags). No LLM."""

import logging
from collections.abc import Mapping
from typing import Any

from clinvoice.models import ClinicSchema, Flag, PostprocessResult
from clinvoice.postprocess.compute import compute_values
from clinvoice.postprocess.flags import collect_range_flags, collect_red_flags

logger = logging.getLogger(__name__)


def run_postprocess(schema: ClinicSchema, extraction: Mapping[str, Any]) -> PostprocessResult:
    """Compute derived values, then collect range flags and red flags."""
    computed, overridden = compute_values(schema.specs, extraction)
    flags = [
        Flag(
            field=path,
            kind="bmi_overridden",
            message=f"{path}: the model's value differed from the computed value and was replaced",
        )
        for path in overridden
    ]
    flags.extend(collect_range_flags(schema, extraction, computed))
    red_flags = collect_red_flags(schema, extraction)
    logger.info(
        "postprocess done (%d computed, %d flags, %d red flags)",
        len(computed),
        len(flags),
        len(red_flags),
    )
    return PostprocessResult(computed=computed, flags=flags, red_flags=red_flags)
