"""lyt1 diagnostic numeric semantics; the upstream legacy API is unchanged."""

# The lyt1 leave-one-out bounds use the numerically stable implementation that
# upstream exposes separately as v2; all other primitive contracts are shared.
from evaluation.src.metrics.metrics import (check, nonnegative, scalar, describe, rms_from_distances,
                      compare_values, compare_errors, random_pass_at_k,
                      coverage_matching, paired_difference_v2 as paired_difference)
