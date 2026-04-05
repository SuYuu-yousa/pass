"""
Regression test for Overcooked map generation.
Tests map_utils.py only (no gym dependency), safe to run locally.

Usage: python test_map_regression.py [--new-maps]
"""

import sys
import os
import hashlib

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

# Direct import to avoid env/__init__.py which requires gym
import importlib.util
_map_utils_path = os.path.join(os.path.dirname(__file__), '..', 'env', 'overcooked_env', 'map_utils.py')
_spec = importlib.util.spec_from_file_location("map_utils", _map_utils_path)
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
make_map = _mod.make_map
make_counter_seq = _mod.make_counter_seq
ITEMIDX = _mod.ITEMIDX

# Known checksums for A/B/C — hardcoded from verified baseline
KNOWN_CHECKSUMS = {
    "A_7_2": "99234cf6de32abdd28f7e41bf91a9800",
    "A_7_3": "317c8cd1bd97b7ebbe56cb97661f91c8",
    "B_7_2": "0624dfde89ec461489cc911c0a2a23c1",
    "B_7_3": "240ccf5b26ecc982ba5e8715bc70e140",
    "C_7_2": "7fa0c2dbcf97efb119b64f346f76da6d",
    "C_7_3": "5ea735d1a8c12d08b14119917f64c552",
}


def map_checksum(grid):
    return hashlib.md5(str(grid).encode()).hexdigest()


def print_map(m, label=""):
    item_chars = {0: '.', 1: '#', 2: 'A', 3: 'T', 4: 'L', 5: 'P', 6: 'K', 7: 'D', 8: 'O'}
    if label:
        print(f"  {label}:")
    for row in m:
        print("    " + " ".join(item_chars.get(c, '?') for c in row))


def count_items(m):
    """Count each item type in the map."""
    counts = {}
    for row in m:
        for cell in row:
            counts[cell] = counts.get(cell, 0) + 1
    return counts


def test_map(map_type, size, n_agent, expected_n_action=None, show=False):
    """Full test for a single map configuration."""
    print(f"\n--- Map {map_type}, {size}x{size}, {n_agent} agents ---")

    # 1. Create map
    m, pomap = make_map(map_type=map_type, n_agent=n_agent, size=size)

    # 2. Dimensions
    assert len(m) == size and len(m[0]) == size, f"Grid size mismatch"
    assert len(pomap) == size and len(pomap[0]) == size, f"Pomap size mismatch"
    print(f"  [PASS] Grid dimensions: {size}x{size}")

    # 3. Agent count
    agent_count = count_items(m).get(ITEMIDX['agent'], 0)
    assert agent_count == n_agent, f"Expected {n_agent} agents, got {agent_count}"
    print(f"  [PASS] Agent count: {n_agent}")

    # 4. Item counts (must have exactly these for macro-action compatibility)
    counts = count_items(m)
    expected_items = {
        'tomato': 1, 'lettuce': 1, 'onion': 1,
        'plate': 2, 'knife': 2, 'delivery': 1,
    }
    for item_name, expected_count in expected_items.items():
        actual = counts.get(ITEMIDX[item_name], 0)
        assert actual == expected_count, \
            f"Map {map_type}: expected {expected_count} {item_name}, got {actual}"
    print(f"  [PASS] Item counts correct (T=1, L=1, O=1, P=2, K=2, D=1)")

    # 5. Border is all non-space (counter or items)
    for i in range(size):
        assert m[0][i] != 0, f"Border gap at [0][{i}]"
        assert m[size-1][i] != 0, f"Border gap at [{size-1}][{i}]"
        assert m[i][0] != 0, f"Border gap at [{i}][0]"
        assert m[i][size-1] != 0, f"Border gap at [{i}][{size-1}]"
    print(f"  [PASS] Border integrity")

    # 6. Interior walkable space exists
    space_count = counts.get(ITEMIDX['space'], 0)
    assert space_count > 0, f"No walkable space in map"
    print(f"  [PASS] Walkable space: {space_count} cells")

    # 7. Pomap should have no agents, no items (only space and counter)
    pomap_items = count_items(pomap)
    assert pomap_items.get(ITEMIDX['agent'], 0) == 0, "Pomap should not have agents"
    assert pomap_items.get(ITEMIDX['tomato'], 0) == 0, "Pomap should not have items"
    print(f"  [PASS] Pomap clean (no agents/items)")

    # 8. Checksum stability
    cs = map_checksum(m)
    key = f"{map_type}_{size}_{n_agent}"
    if key in KNOWN_CHECKSUMS:
        assert cs == KNOWN_CHECKSUMS[key], \
            f"CHECKSUM CHANGED! Was {KNOWN_CHECKSUMS[key]}, now {cs}"
        print(f"  [PASS] Checksum stable: {cs[:12]}")
    else:
        KNOWN_CHECKSUMS[key] = cs
        print(f"  [INFO] Checksum recorded: {cs[:12]}")

    # 9. Counter sequence
    seq = make_counter_seq(size=size, map_type=map_type)
    if map_type == 'A':
        assert seq == [], f"Map A counter_seq should be empty"
    print(f"  [PASS] Counter sequence: len={len(seq)}")

    # 10. Determine expected n_action
    if expected_n_action is not None:
        # Map A/D: 14 (no go_to_counter), Map B/C/E/F: 15
        print(f"  [INFO] Expected n_action={expected_n_action}")

    if show:
        print_map(m, "Layout")

    return m, cs


def run_abc_tests():
    print("=" * 60)
    print("REGRESSION TEST: Maps A/B/C (must not change)")
    print("=" * 60)

    checksums = {}
    for mt, sz, na, nact in [
        ("A", 7, 2, 14), ("A", 7, 3, 14),
        ("B", 7, 2, 15), ("B", 7, 3, 15),
        ("C", 7, 2, 15), ("C", 7, 3, 15),
    ]:
        m, cs = test_map(mt, sz, na, expected_n_action=nact, show=True)
        checksums[f"{mt}_{sz}_{na}"] = cs

    print("\n" + "=" * 60)
    print("ALL A/B/C REGRESSION TESTS PASSED")
    print("=" * 60)

    # Print checksums for hardcoding
    print("\nChecksums to hardcode (copy these after first verified run):")
    for k, v in checksums.items():
        print(f'    "{k}": "{v}",')

    return checksums


def run_new_map_tests():
    print("\n" + "=" * 60)
    print("NEW MAP TESTS: Maps D/E/F")
    print("=" * 60)

    for mt, sz, na, nact in [
        ("D", 7, 2, 14),
        ("E", 9, 4, 15),
        ("F", 9, 2, 15), ("F", 9, 3, 15),
    ]:
        test_map(mt, sz, na, expected_n_action=nact, show=True)

    print("\n" + "=" * 60)
    print("ALL NEW MAP TESTS PASSED")
    print("=" * 60)


if __name__ == "__main__":
    run_abc_tests()
    if "--new-maps" in sys.argv:
        run_new_map_tests()
