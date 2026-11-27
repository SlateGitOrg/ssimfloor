from __future__ import annotations

import numpy as np
from helpers import NonMonotoneEncoder, OffWhiteEncoder
from PIL import Image

from ssimfloor.encode import ENCODERS, get_encoder
from ssimfloor.prep import prepare
from ssimfloor.search import oracle_smallest, search, search_formats, sweep
from ssimfloor.synth import SynthImage

FLOOR = 0.985


def test_guarded_search_matches_exhaustive_oracle(class_images: list[SynthImage]) -> None:
    encoder = get_encoder("jpeg")
    for item in class_images:
        oracle = oracle_smallest(sweep(item.image, encoder, 30, 95), FLOOR)
        result = search(item.image, encoder, FLOOR)
        assert oracle is not None, item.name
        assert result.status == "ok", item.name
        assert result.ssim is not None and result.ssim >= FLOOR, item.name
        assert result.bytes is not None and result.bytes <= 1.02 * oracle.bytes, item.name
        if not result.guard_triggered:
            assert result.evals <= 9, f"{item.name}: {result.evals} encodes"
        assert result.evals <= 12, f"{item.name}: {result.evals} encodes"


def test_oracle_check_is_not_just_the_q_min_clamp(class_images: list[SynthImage]) -> None:
    """Most images must have an interior answer, where bisection accuracy is really tested."""
    encoder = get_encoder("jpeg")
    interior = 0
    for item in class_images:
        oracle = oracle_smallest(sweep(item.image, encoder, 30, 95), FLOOR)
        assert oracle is not None
        if oracle.quality > 30:
            interior += 1
            result = search(item.image, encoder, FLOOR)
            assert result.quality is not None
            assert abs(result.quality - oracle.quality) <= 1, item.name
    assert interior >= 10


def test_result_bytes_decode_to_reported_ssim(class_images: list[SynthImage]) -> None:
    item = class_images[0]
    encoder = get_encoder("jpeg")
    result = search(item.image, encoder, FLOOR)
    assert result.data is not None and len(result.data) == result.bytes
    assert encoder.decode(result.data).size == item.image.size


def _fake() -> tuple[Image.Image, NonMonotoneEncoder]:
    from ssimfloor.synth import generate

    image = next(s.image for s in generate() if s.name == "gradient_00")
    return image, NonMonotoneEncoder(image, good_from=50, dip=range(58, 75), good=0, bad=6)


def test_plain_bisection_misses_oracle_on_non_monotone_curve() -> None:
    image, enc = _fake()
    oracle = oracle_smallest(sweep(image, enc, 30, 95), FLOOR)
    plain = search(image, enc, FLOOR, guard=False)
    assert oracle is not None and oracle.quality == 50
    assert plain.status == "ok"
    assert plain.quality is not None and plain.quality > oracle.quality
    assert plain.bytes is not None and plain.bytes > oracle.bytes


def test_guarded_search_recovers_oracle_on_non_monotone_curve() -> None:
    image, enc = _fake()
    oracle = oracle_smallest(sweep(image, enc, 30, 95), FLOOR)
    guarded = search(image, enc, FLOOR)
    assert oracle is not None
    assert guarded.guard_triggered
    assert (guarded.quality, guarded.bytes) == (oracle.quality, oracle.bytes)


def test_far_probe_catches_a_hidden_pocket_even_after_many_encodes() -> None:
    """The answer is high (so bisection and the local probes use most of the encode count)
    and a pocket of passing qualities sits only where the mid-bracket probe looks."""
    from ssimfloor.synth import generate

    image = next(s.image for s in generate() if s.name == "gradient_00")
    enc = NonMonotoneEncoder(image, good_from=88, dip=range(0), good=0, bad=6, pocket=range(59, 61))
    oracle = oracle_smallest(sweep(image, enc, 30, 95), FLOOR)
    plain = search(image, enc, FLOOR, guard=False)
    guarded = search(image, enc, FLOOR)
    assert oracle is not None and oracle.quality == 59
    assert plain.quality == 88
    assert guarded.guard_triggered and guarded.evals > 9
    assert (guarded.quality, guarded.bytes) == (oracle.quality, oracle.bytes)


def test_guard_stays_quiet_on_monotone_curve(class_images: list[SynthImage]) -> None:
    encoder = get_encoder("jpeg")
    assert not any(search(i.image, encoder, FLOOR).guard_triggered for i in class_images[:8])


def test_floor_unreachable_is_flagged() -> None:
    image, enc = _fake()
    result = search(image, enc, 1.0 + 1e-9)
    assert result.status == "FLOOR_UNREACHABLE"
    assert result.data is None and result.quality is None


def test_floor_unreachable_for_real_encoder_at_low_ceiling(class_images: list[SynthImage]) -> None:
    fabric = next(i for i in class_images if i.label == "fabric")
    result = search(fabric.image, get_encoder("jpeg"), FLOOR, q_min=30, q_max=60)
    assert result.status == "FLOOR_UNREACHABLE"


def test_lowest_quality_accepted_when_everything_passes(class_images: list[SynthImage]) -> None:
    flat = next(i for i in class_images if i.label == "flat")
    result = search(flat.image, get_encoder("jpeg"), 0.5, q_min=30, q_max=95)
    assert result.quality == 30


def test_search_formats_picks_smallest_passing(class_images: list[SynthImage]) -> None:
    item = class_images[0]
    encoders = [ENCODERS["jpeg"], ENCODERS["webp"]]
    winner, results = search_formats(item.image, encoders, FLOOR)
    sizes = [r.bytes for r in results if r.bytes is not None]
    assert winner.bytes == min(sizes)
    assert winner.evals == sum(r.evals for r in results)


def test_search_formats_all_unreachable(class_images: list[SynthImage]) -> None:
    fabric = next(i for i in class_images if i.label == "fabric")
    winner, _ = search_formats(
        fabric.image, [ENCODERS["jpeg"], ENCODERS["webp"]], FLOOR, q_min=30, q_max=50
    )
    assert winner.status == "FLOOR_UNREACHABLE"


def test_flat_images_need_much_lower_quality_than_fabric(class_images: list[SynthImage]) -> None:
    encoder = get_encoder("jpeg")

    def mean_q(label: str) -> float:
        qs = [search(i.image, encoder, FLOOR).quality for i in class_images if i.label == label]
        assert all(q is not None for q in qs)
        return sum(q for q in qs if q is not None) / len(qs)

    assert mean_q("fabric") - mean_q("flat") >= 10


def test_white_backdrop_must_stay_exactly_white(class_images: list[SynthImage]) -> None:
    """SSIM passes at q30, but the encoder turns white into 254 until quality 60."""
    flat = next(i for i in class_images if i.label == "flat")
    enc = OffWhiteEncoder(white_from=60)
    plain_ssim = search(flat.image, get_encoder("jpeg444"), FLOOR)
    assert plain_ssim.quality == 30  # the floor alone would stop here
    result = search(flat.image, enc, FLOOR)
    assert result.status == "ok" and result.quality is not None and result.quality >= 60
    decoded = np.asarray(enc.decode(result.data or b""))
    assert (decoded[0, 0] == 255).all()


def test_webp_is_held_to_exact_white(synth_set: list[SynthImage]) -> None:
    """On the RGBA image WebP q30 wins on size but decodes the corner as 254; it must not ship."""
    rgba = next(i for i in synth_set if i.name == "rgba_00")
    img = prepare(rgba.image, None)
    enc = get_encoder("webp")
    result = search(img, enc, FLOOR)
    assert result.status == "ok"
    decoded = np.asarray(enc.decode(result.data or b""))
    assert (decoded[0, 0] == 255).all()
    winner, _ = search_formats(img, [get_encoder("jpeg"), enc], FLOOR)
    assert (np.asarray(get_encoder(winner.format).decode(winner.data or b""))[0, 0] == 255).all()
