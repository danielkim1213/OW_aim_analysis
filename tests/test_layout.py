import math

import pytest

from ow_aim.core.layout import (
    Layout,
    Rect,
    angular_size_deg,
    compute_layout,
    coverage_deg,
    focal_length_px,
    main_source_rect,
    normalize_rect,
    obs_crop,
)


def test_fhd_reference_is_exact():
    r = main_source_rect(1920, 1080)
    assert r == Rect(460, 220, 1000, 640)


@pytest.mark.parametrize(
    "res, expected",
    [
        ((1280, 720), Rect(307, 147, 666, 426)),
        ((1920, 1080), Rect(460, 220, 1000, 640)),
        ((2560, 1440), Rect(613, 293, 1334, 854)),
        ((3840, 2160), Rect(920, 440, 2000, 1280)),
    ],
)
def test_main_region_scales_with_resolution(res, expected):
    assert main_source_rect(*res) == expected


@pytest.mark.parametrize("res", [(1280, 720), (1600, 900), (2560, 1440), (3840, 2160), (2560, 1080), (3440, 1440)])
def test_same_view_angle_everywhere(res):
    ref_x, ref_y = coverage_deg()
    r = main_source_rect(*res)
    f = focal_length_px(*res)
    assert abs(angular_size_deg(r.w, f) - ref_x) < 0.2
    assert abs(angular_size_deg(r.h, f) - ref_y) < 0.2
    # centered (within one pixel) and even-sized
    assert abs((r.x + r.w / 2) - res[0] / 2) <= 1
    assert abs((r.y + r.h / 2) - res[1] / 2) <= 1
    assert r.w % 2 == 0 and r.h % 2 == 0


def test_coverage_matches_plan():
    ax, ay = coverage_deg()
    assert abs(ax - 66) < 0.5 and abs(ay - 46) < 0.6


def test_focal_length_formula():
    assert focal_length_px(1920, 1080) == pytest.approx(960 / math.tan(math.radians(51.5)))
    # ultrawide keeps the 16:9 vertical view (Hor+)
    assert focal_length_px(2560, 1080) == pytest.approx(focal_length_px(1920, 1080))


def test_composite_frame_with_ammo():
    ammo = Rect(1640, 930, 120, 60)
    lay = compute_layout((1920, 1080), ammo)
    assert lay.main_frame == Rect(0, 0, 1000, 640)
    assert lay.ammo_frame == Rect(1000 - 120, 640, 120, 60)  # right-aligned below main
    assert lay.frame_size == (1000, 700)
    assert all(v % 2 == 0 for v in lay.frame_size)


def test_composite_frame_with_margin_and_odd_height():
    lay = compute_layout((1920, 1080), Rect(1640, 930, 120, 61), ammo_margin=3)
    assert lay.ammo_frame.y == 643
    assert lay.frame_size[1] % 2 == 0 and lay.frame_size[1] >= 643 + 61


def test_ammo_outside_screen_rejected():
    with pytest.raises(ValueError):
        compute_layout((1920, 1080), Rect(1900, 1000, 100, 100))


def test_crop_values():
    crop = obs_crop(Rect(460, 220, 1000, 640), (1920, 1080))
    assert crop == {"cropLeft": 460, "cropTop": 220, "cropRight": 460, "cropBottom": 220}


def test_layout_roundtrip():
    lay = compute_layout((2560, 1440), Rect(2200, 1250, 160, 80))
    assert Layout.from_dict(lay.to_dict()).to_dict() == lay.to_dict()


def test_normalize_rect():
    r = normalize_rect(Rect(1910, 1075, 51, 33), (1920, 1080))
    assert r.right <= 1920 and r.bottom <= 1080
    assert r.w % 2 == 0 and r.h % 2 == 0

