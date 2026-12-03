from pathlib import Path

import numpy as np
import pytest

from pickinsta.models import ImageScore
from pickinsta.pipeline.rider_limit import select_with_rider_limit


@pytest.mark.parametrize("cap", [2, 3])
def test_rider_limit_backfills_in_rank_order(cap):
    candidates = [ImageScore(Path(str(i))) for i in range(7)]
    vectors = [np.array([1.0, 0.0])] * 4 + [None, None, np.array([0.0, 1.0])]
    selected, groups = select_with_rider_limit(
        candidates, cap + 3, cap, lambda path: vectors[int(path.name)]
    )
    assert selected == candidates[:cap] + candidates[4:]
    assert list(groups.values()) == [1] * cap + [None, None, 2]
