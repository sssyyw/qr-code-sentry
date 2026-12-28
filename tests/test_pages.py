import pytest

from qr_code_sentry.scan import parse_page_ranges


@pytest.mark.parametrize(
    ("spec", "expected"),
    [("1", [0]), ("1,3-5", [0, 2, 3, 4]), ("-2", [0, 1]), ("9-", [8, 9]), ("2,2,1-2", [0, 1]), (" 3 , ", [2])],
)
def test_parse_page_ranges(spec, expected):
    assert parse_page_ranges(spec, 10) == expected


@pytest.mark.parametrize("spec", ["0", "11", "5-3", "a", "1-b"])
def test_parse_page_ranges_rejects(spec):
    with pytest.raises(ValueError):
        parse_page_ranges(spec, 10)
