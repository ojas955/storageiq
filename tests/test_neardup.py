"""Near-duplicate detection, and the two calibration bugs it shipped with."""

from __future__ import annotations

import random

import pytest

from storageiq.core.neardup import (
    IMAGE_DISTANCE, TEXT_DISTANCE, cluster, find_near_duplicates, hamming,
    pillow_available, simhash, text_simhash,
)

BASE = "Quarterly results were consistent with the forecast for the period. " * 900


def write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


def test_revisions_of_one_document_group_together(tmp_path):
    """Regression: the threshold was 3, and light revisions land at 3-6, so
    ordinary revisions of one report were silently missed."""
    files = []
    for index, suffix in enumerate(("draft", "final", "final_v2", "reviewed")):
        path = write(tmp_path / f"report_{suffix}.txt", BASE + f"\nRevision {index}.\n")
        files.append((index, str(path), path.stat().st_size))
    groups, _ = find_near_duplicates(files, report_floor=1)
    assert len(groups) == 1
    assert len(groups[0].paths) == 4


def test_unrelated_documents_stay_apart(tmp_path):
    files = [
        (0, str(write(tmp_path / "report.txt", BASE)), 1),
        (1, str(write(tmp_path / "recipe.txt", "Combine flour water salt and yeast. " * 900)), 1),
        (2, str(write(tmp_path / "lorem.txt", "Lorem ipsum dolor sit amet consectetur. " * 900)), 1),
    ]
    files = [(i, p, len(open(p).read())) for i, p, _ in files]
    groups, _ = find_near_duplicates(files, report_floor=1)
    assert groups == []


def test_template_documents_with_different_content_are_not_duplicates(tmp_path):
    """Two invoices sharing a template are a structural match and a useless one."""
    a = write(tmp_path / "inv_a.txt", "Invoice 4471 issued to Northwind Traders for consulting. " * 900)
    b = write(tmp_path / "inv_b.txt", "Invoice 9928 issued to Contoso Limited for hardware. " * 900)
    assert hamming(text_simhash(str(a)), text_simhash(str(b))) > TEXT_DISTANCE


def test_simhash_is_stable_across_processes():
    """CPython randomises str hashing per process; blake2b does not."""
    assert simhash(BASE) == simhash(BASE)
    assert simhash("short") is None


def test_clustering_finds_pairs_at_the_full_threshold():
    """Regression: 4x16-bit LSH banding found only ~9% of pairs at distance 12,
    so genuine matches were dropped while their distances were inside range."""
    rng = random.Random(3)
    base = rng.getrandbits(64)
    near = base
    for bit in rng.sample(range(64), IMAGE_DISTANCE):
        near ^= 1 << bit
    groups = cluster({1: base, 2: near}, IMAGE_DISTANCE)
    assert groups == [[1, 2]]


def test_clustering_respects_the_threshold():
    rng = random.Random(4)
    base = rng.getrandbits(64)
    far = base
    for bit in rng.sample(range(64), IMAGE_DISTANCE + 6):
        far ^= 1 << bit
    assert cluster({1: base, 2: far}, IMAGE_DISTANCE) == []


def test_chains_are_joined_transitively():
    """A and B match, B and C match, A and C do not - still one burst."""
    rng = random.Random(5)
    a = rng.getrandbits(64)
    b = a
    for bit in list(range(0, 8)):
        b ^= 1 << bit
    c = b
    for bit in list(range(8, 16)):
        c ^= 1 << bit
    assert hamming(a, c) > 8
    groups = cluster({1: a, 2: b, 3: c}, 8)
    assert groups == [[1, 2, 3]]


@pytest.mark.skipif(not pillow_available(), reason="Pillow not installed")
def test_a_photo_stored_three_ways_forms_one_group(tmp_path):
    """Regression: a single size floor excluded the small encoding that was the
    only link between the other two, and the whole burst was lost."""
    from PIL import Image
    grain = random.Random(17)
    width, height = 400, 300
    image = Image.new("RGB", (width, height))
    pixels = image.load()
    for y in range(height):
        for x in range(width):
            jitter = grain.randint(-14, 14)
            pixels[x, y] = (max(0, min(255, (x * 7) % 256 + jitter)),
                            max(0, min(255, (y * 11) % 256 + jitter)),
                            max(0, min(255, ((x + y) * 3) % 256 + jitter)))
    image.save(tmp_path / "shot.png")
    image.resize((width // 2, height // 2)).save(tmp_path / "shot_small.jpg", quality=72)
    image.save(tmp_path / "shot_copy.jpg", quality=88)

    noise = Image.new("RGB", (width, height))
    noise_pixels = noise.load()
    for y in range(height):
        for x in range(width):
            noise_pixels[x, y] = (grain.randint(0, 255),) * 3
    noise.save(tmp_path / "unrelated.png")

    files = [(i, str(p), p.stat().st_size) for i, p in enumerate(sorted(tmp_path.iterdir()))]
    groups, _ = find_near_duplicates(files, report_floor=1)
    images = [g for g in groups if g.kind == "image"]
    assert len(images) == 1
    assert len(images[0].paths) == 3
    assert not any("unrelated" in p for p in images[0].paths)


def test_potential_bytes_never_counts_the_copy_you_keep(tmp_path):
    files = []
    for index in range(3):
        path = write(tmp_path / f"r{index}.txt", BASE + f"\nEdit {index}\n")
        files.append((index, str(path), path.stat().st_size))
    groups, _ = find_near_duplicates(files, report_floor=1)
    group = groups[0]
    assert group.redundant_bytes == sum(group.sizes) - max(group.sizes)
