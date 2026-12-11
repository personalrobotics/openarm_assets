# SPDX-FileCopyrightText: 2026 Tobias Loew <tloew@uw.edu>
# SPDX-License-Identifier: MPL-2.0
"""One client, two backends: node.yaml on the MuJoCo simulation and on the hardware backend with the robot's drivers on fake buses
(configs/hardware_fake.yaml). The client does not change between them, so what runs on the fakes is what will run on the arms.
Skipped without openarm_driver (its library: OPENARM_DRIVER_LIBRARY or an install)."""

import pathlib

import numpy as np
import pytest

testing = pytest.importorskip("gafro_robot_node.testing", reason="gafro_robot_node with its testing module")
pytest.importorskip("gafro_robot_interface")

from openarm_assets import MODELS_DIR  # noqa: E402

CONFIGS = pathlib.Path(MODELS_DIR).parent / "configs"
MODEL = MODELS_DIR / "openarm" / "generated" / "openarm_bimanual_head_cap.xml"
STEP = np.array([0.3, 0.2, -0.2, 0.3, 0.2, 0.2, 0.3])


@pytest.fixture(scope="module")
def driver():
    try:
        import openarm_driver  # noqa: F401  (registers `driver: openarm` and `openarm_hand`)
    except (ImportError, OSError) as error:
        pytest.skip(f"no openarm_driver: {error}")


def harness(backend):
    overrides = {"robot": {"model": str(MODEL)}}
    if backend == "hardware":
        overrides["robot"]["hardware_config"] = str(CONFIGS / "hardware_fake.yaml")
    return testing.NodeHarness(CONFIGS / "node.yaml", model=MODEL, overrides=overrides, backend=backend)


def track_right(node) -> dict:
    """The client: a joint path for the right arm, then the behaviour that tracks it. Knows nothing about the backend."""
    node.run_for(0.5)
    arm = node.controlled("right")
    start = node.q[arm]
    node.send_joint_path("right/path", testing.smooth_path(start, start + STEP))
    status = node.run("track_right")
    node.run_for(0.3)
    return {"status": status, "error": float(np.abs(node.q[arm] - (start + STEP)).max())}


@pytest.mark.parametrize("backend", ["sim", "hardware"])
def test_one_client_runs_on_each_backend(backend, driver):
    with harness(backend) as node:
        result = track_right(node)
        assert node.q.shape == (18,)
    assert result["status"] == "success", result
    # the right arm reached its goal on both; the fake bus follows its command, so it is not a test of tracking quality
    assert result["error"] < 0.05, result


def test_the_fake_drivers_refuse_a_model_faster_than_the_motors(driver):
    decorated = MODELS_DIR / "openarm" / "generated" / "openarm_bimanual_decorated.xml"
    overrides = {"robot": {"model": str(decorated), "hardware_config": str(CONFIGS / "hardware_fake.yaml")}}
    with pytest.raises(Exception, match="overspeed"):
        with testing.NodeHarness(CONFIGS / "node.yaml", overrides=overrides, backend="hardware"):
            pass
