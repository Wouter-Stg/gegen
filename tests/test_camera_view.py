from gegen.api import camera_view


def test_levels():
    assert camera_view(dict(h=7, Y=40, W=68))["level"] == "good"      # mast, 6 m back
    assert camera_view(dict(h=3, Y=40, W=68))["level"] == "low"       # short tripod
    assert camera_view(dict(h=7, Y=50, W=68))["level"] == "limited"   # 16 m back
    assert camera_view(dict(h=7, Y=60, W=68))["level"] == "low"       # 26 m back
    assert camera_view({}) is None
