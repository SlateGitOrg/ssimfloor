from __future__ import annotations

import pytest

from ssimfloor.demo import DemoResult, run_demo
from ssimfloor.synth import SynthImage, generate


@pytest.fixture(scope="session")
def synth_set() -> list[SynthImage]:
    return generate()


@pytest.fixture(scope="session")
def class_images(synth_set: list[SynthImage]) -> list[SynthImage]:
    """The 16 labelled images (no exif / rgba specials)."""
    return [s for s in synth_set if s.label in ("flat", "fabric", "text", "gradient")]


@pytest.fixture(scope="session")
def demo_result() -> DemoResult:
    """One demo run shared by every test that needs it (the slowest step in the suite)."""
    return run_demo()
