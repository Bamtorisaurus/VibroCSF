"""The section 6 designs (v2, 2026-09-27): nine screens from three official,
openly licensed design systems (CC BY 4.0). Sources: images/designs/README.md.

Every script that analyses the designs imports this list, so the tables, the
figure and the supplement describe the same material.

EXCLUDE (x0, y0, x1, y1, 1x px) can list regions to skip; currently empty, so every
patch of every screen is analysed.
"""
import numpy as np

DESIGNS = [
    # tag, system, screen, file
    ('S1', 'SDS', 'home',           'images/designs/sds_home.png'),
    ('S2', 'SDS', 'portfolio',      'images/designs/sds_portfolio.png'),
    ('S3', 'SDS', 'product detail', 'images/designs/sds_product_detail.png'),
    ('M1', 'M3',  'detailed view',  'images/designs/m3_detailed_view.png'),
    ('M2', 'M3',  'messaging',      'images/designs/m3_messaging.png'),
    ('M3', 'M3',  'reviews',        'images/designs/m3_reviews.png'),
    ('C1', 'Car', 'home',           'images/designs/car_home.png'),
    ('C2', 'Car', 'messages',       'images/designs/car_messages.png'),
    ('C3', 'Car', 'settings',       'images/designs/car_settings.png'),
]

SYSTEMS = {
    'SDS': 'Simple Design System (Figma)',
    'M3':  'Material 3 Design Kit (Google)',
    'Car': 'Car App Templates Design Kit (Google, Android for Cars)',
}

EXCLUDE = {}   # 2026-09-27: third-party photos and marks are analysed like the rest (CC BY 4.0 kits)

# single-design analyses (window choice, illustrative patches, cap and
# viewing-condition sensitivity, the three controls) use this one
REFERENCE = 'M1'


def path_of(tag):
    return next(d[3] for d in DESIGNS if d[0] == tag)


def mask_grid(grid, tag, N, stride):
    """NaN every patch of a (rows, cols) grid that overlaps an excluded box."""
    boxes = EXCLUDE.get(tag, [])
    if not boxes:
        return grid
    g = np.array(grid, dtype=float, copy=True)
    for j in range(g.shape[0]):
        for i in range(g.shape[1]):
            oy, ox = j * stride, i * stride
            for x0, y0, x1, y1 in boxes:
                if not (ox + N <= x0 or ox >= x1 or oy + N <= y0 or oy >= y1):
                    g[j, i] = np.nan
    return g
