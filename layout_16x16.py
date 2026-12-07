"""OMNISTOCK single 16x16 warehouse layout. Replaces the old 12x12 layout module."""
from collections import deque

LAYOUT_ID = "default_16x16_v1"
GRID = [
    "......C.........",
    "..###.###.###...",
    "P.###.###.###...",
    "...............D",
    "..###.###.###...",
    "P.###.###.###...",
    "................",
    "................",
    "..###.###.###..D",
    "P.###.###.###...",
    "................",
    "..###.###.###...",
    "................",
    "...............D",
    "..###.###.###...",
    ".........C......",
]
W = H = 16

# Stations intentionally sit on the perimeter so that every storage aisle stays connected.
PICKUPS = [(0, 2), (0, 5), (0, 9)]           # P1, P2, P3
DELIVERIES = [(15, 3), (15, 8), (15, 13)]    # D1, D2, D3
CHARGERS = [(6, 0), (9, 15)]                 # C1, C2
ROBOT_STARTS = {"robot_1": (1, 0), "robot_2": (14, 15)}

if len(GRID) != H or any(len(row) != W for row in GRID):
    raise ValueError("The canonical OMNISTOCK layout must be exactly 16x16.")

# Cross-check the station manifest against the glyph map to prevent silent coordinate drift.
for symbol, expected in (("P", PICKUPS), ("D", DELIVERIES), ("C", CHARGERS)):
    actual = [(x, y) for y, row in enumerate(GRID) for x, ch in enumerate(row) if ch == symbol]
    if actual != expected:
        raise ValueError(f"GRID {symbol} cells {actual!r} do not match manifest {expected!r}")

SHELVES = frozenset((x, y) for y, row in enumerate(GRID) for x, ch in enumerate(row) if ch == "#")
FREE = frozenset((x, y) for x in range(W) for y in range(H) if (x, y) not in SHELVES)
STATION_NAMES = {
    **{c: f"P{i+1}" for i, c in enumerate(PICKUPS)},
    **{c: f"D{i+1}" for i, c in enumerate(DELIVERIES)},
    **{c: f"C{i+1}" for i, c in enumerate(CHARGERS)},
}
TARGET_ID = {"P1": 0, "P2": 1, "P3": 2, "D1": 3, "D2": 4, "D3": 5, "C1": 6, "C2": 7, "NONE": 8}

# Three deterministic ping-pong forklift patrols. Every patrol cell is an open aisle cell.
PATROLS = {
    "M1": [(x, 7) for x in range(1, 15)],
    "M2": [(5, y) for y in range(1, 15)],
    "M3": [(9, y) for y in range(1, 15)],
}
PATROL_CELLS = frozenset(c for route in PATROLS.values() for c in route)
STATIONS = frozenset(PICKUPS + DELIVERIES + CHARGERS)
BLOCKABLE = sorted(FREE - STATIONS - PATROL_CELLS)

# Action IDs are part of the existing environment/agent contract; do not change robot mechanics.
MOVES = {0: (0, -1), 1: (0, 1), 2: (-1, 0), 3: (1, 0)}  # UP DOWN LEFT RIGHT


def neighbors(c, blocked=frozenset()):
    x, y = c
    for dx, dy in MOVES.values():
        n = (x + dx, y + dy)
        if n in FREE and n not in blocked:
            yield n


def grid_distance_map(goal, blocked=frozenset()):
    d = {goal: 0}
    q = deque([goal])
    while q:
        c = q.popleft()
        for n in neighbors(c, blocked):
            if n not in d:
                d[n] = d[c] + 1
                q.append(n)
    return d


def connected(blocked):
    cells = FREE - set(blocked)
    if not cells:
        return True
    start = next(iter(cells))
    return len(grid_distance_map(start, frozenset(blocked))) == len(cells)


STATIC_DIST = {s: grid_distance_map(s) for s in PICKUPS + DELIVERIES + CHARGERS}

# Fail fast if a future layout edit strands a station or robot start.
if not connected(()) or any(s not in FREE for s in STATIONS) or any(s not in FREE for s in ROBOT_STARTS.values()):
    raise ValueError("Invalid 16x16 layout: disconnected aisle, station or robot start on a shelf.")
if any(not route or any(c not in FREE for c in route) for route in PATROLS.values()):
    raise ValueError("Invalid 16x16 layout: forklift patrol crosses a shelf or leaves the grid.")


def layout_view():
    return {
        "layout_id": LAYOUT_ID,
        "width": W,
        "height": H,
        "shelves": sorted(SHELVES),
        "pickups": [{"id": f"P{i+1}", "x": x, "y": y} for i, (x, y) in enumerate(PICKUPS)],
        "deliveries": [{"id": f"D{i+1}", "x": x, "y": y} for i, (x, y) in enumerate(DELIVERIES)],
        "chargers": [{"id": f"C{i+1}", "x": x, "y": y} for i, (x, y) in enumerate(CHARGERS)],
        "robot_starts": {k: list(v) for k, v in ROBOT_STARTS.items()},
        "patrols": {k: [list(c) for c in route] for k, route in PATROLS.items()},
    }
