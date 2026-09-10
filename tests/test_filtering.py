from rehand.hand.filtering import OneEuroFilter


def test_one_euro_filter_reduces_slow_jitter():
    filter_ = OneEuroFilter(minimum_cutoff=1.0, beta=0.01)
    values = [100.0, 101.0, 99.0, 101.0, 99.0]
    filtered = [filter_.update(value, index / 60.0) for index, value in enumerate(values)]

    assert max(filtered[1:]) - min(filtered[1:]) < max(values) - min(values)


def test_one_euro_filter_reacts_faster_to_large_motion():
    adaptive = OneEuroFilter(minimum_cutoff=1.0, beta=0.05)
    static = OneEuroFilter(minimum_cutoff=1.0, beta=0.0)
    adaptive.update(0.0, 0.0)
    static.update(0.0, 0.0)

    assert adaptive.update(500.0, 1 / 60.0) > static.update(500.0, 1 / 60.0)
