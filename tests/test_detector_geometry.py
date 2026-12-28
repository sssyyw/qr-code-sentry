from qr_code_sentry.detector import TILE_PX, add_region, detection_views, is_same_symbol, touches_inner_edge


def test_small_image_is_a_single_view():
    assert detection_views(800, 600) == [(0, 0, 800, 600)]


def test_large_image_views_cover_it_with_overlapping_tiles():
    width, height = 4000, 3000
    views = detection_views(width, height)
    assert views[0] == (0, 0, width, height)
    tiles = views[1:]
    assert all(x1 - x0 <= TILE_PX and y1 - y0 <= TILE_PX for x0, y0, x1, y1 in tiles)
    assert max(x1 for _, _, x1, _ in tiles) == width
    assert max(y1 for _, _, _, y1 in tiles) == height
    # Any square smaller than the tile overlap lies fully inside at least one tile.
    side = TILE_PX // 3
    for x in range(0, width - side, 97):
        for y in range(0, height - side, 89):
            assert any(x0 <= x and y0 <= y and x + side <= x1 and y + side <= y1 for x0, y0, x1, y1 in tiles)


def test_touches_inner_edge_ignores_image_borders():
    view = (0, 0, 1280, 1280)
    assert not touches_inner_edge((0, 0, 100, 100), view, 1280, 1280, edge=5)
    assert touches_inner_edge((1200, 0, 1279, 100), view, 4000, 1280, edge=5)
    assert not touches_inner_edge((1100, 0, 1200, 100), view, 4000, 1280, edge=5)


def test_add_region_merges_the_same_symbol():
    regions = []
    add_region(regions, (0, 0, 100, 100), 0.6)
    add_region(regions, (10, 5, 110, 100), 0.9)
    add_region(regions, (500, 500, 600, 600), 0.7)
    assert regions == [((0, 0, 110, 100), 0.9), ((500, 500, 600, 600), 0.7)]


def test_is_same_symbol_uses_the_smaller_box():
    assert is_same_symbol((0, 0, 100, 100), (40, 40, 60, 60))
    assert not is_same_symbol((0, 0, 100, 100), (90, 90, 190, 190))
