"""Scenes: a Pinocchio model, its contact points and a terrain.

A contact point is a sphere of given radius centred on a frame of the model
(e.g. a foot); only these spheres collide, with the terrain.
"""

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pinocchio as pin

from contactsim.terrain import FlatTerrain, Terrain


@dataclass
class Scene:
    """Everything the simulator needs.

    Attributes:
        model, data: Pinocchio model and data.
        visual_model: geometry for display (Meshcat), may be ``None``.
        contact_frames: names of the frames carrying a contact sphere.
        contact_radius: radius of these spheres.
        terrain: the ground.
        mu: friction coefficient between the spheres and the ground.
        q0: initial configuration.
    """

    model: pin.Model
    visual_model: pin.GeometryModel | None
    contact_frames: list[str]
    contact_radius: float
    terrain: Terrain
    mu: float
    q0: np.ndarray
    data: pin.Data = field(init=False, repr=False)
    frame_ids: list[int] = field(init=False, repr=False)

    def __post_init__(self):
        self.data = self.model.createData()
        self.frame_ids = [self.model.getFrameId(name) for name in self.contact_frames]


# --- Solo-12 -------------------------------------------------------------------

SOLO_FEET = ["FL_FOOT", "FR_FOOT", "HL_FOOT", "HR_FOOT"]
SOLO_FOOT_RADIUS = 0.019  # m: feet touch z = 0 in the "standing" configuration
# Reflected rotor inertia of each joint (kg m^2). Assumption: rotor inertia
# ~6e-6 kg m^2 times the squared gear ratio 9 of Solo's actuators; the URDF
# has none, and without it the light lower legs make the PD loop stiff.
SOLO_ARMATURE = 5e-4
SOLO_TORQUE_LIMIT = 2.7  # N m, Solo's actuators (0.025 N m/A x 12 A x gear 9)


def _example_robot_data_dir() -> Path:
    """``share/`` directory of the conda package example-robot-data."""
    import sys

    path = Path(sys.prefix) / "share"
    if not (path / "example-robot-data").is_dir():
        raise FileNotFoundError("example-robot-data not found: run `pixi add example-robot-data`")
    return path


def make_solo(terrain: Terrain | None = None, mu: float = 0.9) -> Scene:
    """Solo-12 (free-flyer + 12 joints) standing on ``terrain`` (flat by default)."""
    share = _example_robot_data_dir()
    robot_dir = share / "example-robot-data" / "robots" / "solo_description"
    model, _, visual_model = pin.buildModelsFromUrdf(
        str(robot_dir / "robots" / "solo12.urdf"), str(share), pin.JointModelFreeFlyer()
    )
    pin.loadReferenceConfigurations(model, str(robot_dir / "srdf" / "solo.srdf"))
    model.armature[6:] = SOLO_ARMATURE
    model.effortLimit[6:] = SOLO_TORQUE_LIMIT
    q0 = model.referenceConfigurations["standing"].copy()
    return Scene(
        model=model,
        visual_model=visual_model,
        contact_frames=list(SOLO_FEET),
        contact_radius=SOLO_FOOT_RADIUS,
        terrain=FlatTerrain() if terrain is None else terrain,
        mu=mu,
        q0=q0,
    )
