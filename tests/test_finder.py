import zxingcpp
from make_sample import damaged_qr, data_matrix, qr_image
from PIL import Image, ImageOps

from qr_code_sentry.finder import has_finder_pattern


def with_quiet_zone(im: Image.Image) -> Image.Image:
    return ImageOps.expand(im, border=im.width // 8, fill=255)


def test_qr_code_has_finder_pattern():
    assert has_finder_pattern(with_quiet_zone(qr_image("hello", 290)))


def test_inverted_qr_code_has_finder_pattern():
    assert has_finder_pattern(ImageOps.invert(with_quiet_zone(qr_image("hello", 290))))


def test_damaged_qr_code_keeps_finder_pattern():
    damaged = with_quiet_zone(damaged_qr(400))
    assert not [r for r in zxingcpp.read_barcodes(damaged) if r.valid]
    assert has_finder_pattern(damaged)


def test_data_matrix_has_no_finder_pattern():
    assert not has_finder_pattern(with_quiet_zone(data_matrix(300)))


def test_blank_image_has_no_finder_pattern():
    assert not has_finder_pattern(Image.new("L", (200, 200), 255))
