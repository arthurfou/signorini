# Copied verbatim from the MVA robotics exercises (tp2/visualization.py), BSD 3-Clause.

def sub_sample(xs, duration, fps):
    nb_frames = len(xs)
    nb_subframes = int(duration*fps)
    if nb_frames<nb_subframes:
        return xs
    else:
        step = nb_frames//nb_subframes
        xs_sub = [xs[i] for i in range(0,nb_frames, step)]
        return xs_sub


# --- Animations in Meshcat (not from the TP) ---------------------------------------
#
# A scene is a set of free-flying boxes (one Pinocchio free-flyer joint each),
# a ground, optional static lines and arrows. The motion is stored as a Meshcat
# animation that does not start by itself: "Open Controls" -> "Animations" ->
# "play" in the viewer. The Meshcat server keeps it for browser tabs opened later.

import numpy as np  # noqa: E402

ARROW_RADIUS = 0.006  # m


def _hex_to_rgba(color: str, alpha: float = 1.0) -> np.ndarray:
    color = color.lstrip("#")
    return np.array([int(color[i : i + 2], 16) / 255 for i in (0, 2, 4)] + [alpha])


def _hex_to_int(color: str) -> int:
    return int(color.lstrip("#"), 16)


def boxes_viewer(sizes, colors, ground=(-0.3, 1.2, -0.3, 1.0), open=False):
    """Meshcat viewer with one free-flying box per entry of ``sizes`` / ``colors``.

    Args:
        sizes: box dimensions ``(lx, ly, lz)`` (or a scalar for a cube), in m.
        colors: hex strings, e.g. ``"#0072B2"``.
        ground: ``(x_min, x_max, y_min, y_max)`` of the grey ground plate at
            ``z = 0``, or ``None``.

    Returns the Pinocchio ``MeshcatVisualizer``: ``viz.viewer.jupyter_cell()``
    embeds it in a notebook, ``viz.viewer.url()`` gives its address.
    """
    import coal
    import meshcat
    import pinocchio as pin
    from pinocchio.visualize import MeshcatVisualizer

    model, visual = pin.Model(), pin.GeometryModel()
    for i, (size, color) in enumerate(zip(sizes, colors)):
        size = np.broadcast_to(np.asarray(size, dtype=float), (3,))
        joint = model.addJoint(0, pin.JointModelFreeFlyer(), pin.SE3.Identity(), f"box_{i}")
        model.appendBodyToJoint(joint, pin.Inertia.FromBox(1.0, *size), pin.SE3.Identity())
        geom = pin.GeometryObject(f"box_{i}", joint, pin.SE3.Identity(), coal.Box(*size))
        geom.meshColor = _hex_to_rgba(color)
        visual.addGeometryObject(geom)
    viz = MeshcatVisualizer(model, visual, visual)
    viz.initViewer(open=open)
    viz.loadViewerModel()
    viz.arrows = []
    if ground is not None:
        x0, x1, y0, y1 = ground
        plate = meshcat.geometry.Box([x1 - x0, y1 - y0, 0.002])
        viz.viewer["ground"].set_object(plate, meshcat.geometry.MeshLambertMaterial(color=0xBBBBBB))
        placement = np.eye(4)
        placement[:3, 3] = [0.5 * (x0 + x1), 0.5 * (y0 + y1), -0.001]
        viz.viewer["ground"].set_transform(placement)
    return viz


def box_configurations(positions, rotations=None):
    """Configurations ``q`` of :func:`boxes_viewer`'s model, one per step.

    Args:
        positions: one array ``(n, 3)`` of box centres per box.
        rotations: one array ``(n, 3, 3)`` per box, or ``None`` (no rotation).
    """
    import pinocchio as pin

    n = len(positions[0])
    rotations = rotations or [None] * len(positions)
    identity = np.array([0.0, 0.0, 0.0, 1.0])
    qs = []
    for k in range(n):
        q = []
        for p, R in zip(positions, rotations):
            quat = identity if R is None else pin.Quaternion(R[k]).coeffs()
            q.append(np.concatenate([p[k], quat]))
        qs.append(np.concatenate(q))
    return qs


def add_line(viz, name, points, color="#000000"):
    """Static polyline through ``points`` (``(m, 3)``), e.g. a reference direction."""
    import meshcat

    points = np.asarray(points, dtype=float).T
    viz.viewer[f"lines/{name}"].set_object(
        meshcat.geometry.Line(meshcat.geometry.PointsGeometry(points),
                              meshcat.geometry.LineBasicMaterial(color=_hex_to_int(color), linewidth=2))
    )


def add_arrows(viz, name, count, color, radius=ARROW_RADIUS):
    """Create ``count`` arrows (cylinders) animated by :func:`set_animation`.

    Their tips and tails are given per step by the ``arrows`` argument of
    :func:`set_animation`, in the order the groups were added.
    """
    import meshcat

    paths = [f"arrows/{name}/{i}" for i in range(count)]
    for path in paths:
        viz.viewer[path].set_object(meshcat.geometry.Cylinder(1.0, radius),
                                    meshcat.geometry.MeshLambertMaterial(color=_hex_to_int(color)))
    viz.arrows.extend(paths)
    return paths


def _arrow_pose(base, vector, min_length=1e-4):
    """Transform and scale placing a unit y-cylinder from ``base`` along ``vector``."""
    import pinocchio as pin

    length = max(np.linalg.norm(vector), min_length)
    direction = vector / length if np.linalg.norm(vector) > min_length else np.array([0.0, 1.0, 0.0])
    T = np.eye(4)
    T[:3, :3] = pin.Quaternion.FromTwoVectors(np.array([0.0, 1.0, 0.0]), direction).toRotationMatrix()
    T[:3, 3] = base + 0.5 * length * direction
    return T, [1.0, length, 1.0]


def look_at(viz, target, eye):
    """Point the Meshcat camera at ``target`` from ``eye`` (world frame, z up).

    The orbit controls then rotate around ``target``. (Pinocchio's
    ``setCameraTarget`` relies on a function missing from meshcat-python 0.3.)
    """
    target, eye = np.asarray(target, dtype=float), np.asarray(eye, dtype=float)
    transform = np.eye(4)
    transform[:3, 3] = target
    viz.viewer["/Cameras/default"].set_transform(transform)
    offset = eye - target
    # the camera node lives in a y-up frame: (x, y, z)_world -> (x, z, -y)
    viz.viewer["/Cameras/default/rotated/<object>"].set_property("position", [offset[0], offset[2], -offset[1]])


def set_animation(viz, qs, dt, slow_motion=4.0, fps=30, arrows=None):
    """Store the motion as a Meshcat animation, paused (press play in the viewer).

    Args:
        qs: configurations of the boxes, one every ``dt`` s.
        slow_motion: how many times slower than real time.
        fps: frames per second of the animation.
        arrows: optional array ``(n, n_arrows, 2, 3)``: for each step and each
            arrow of :func:`add_arrows`, its base and its vector (m).
    """
    import pinocchio as pin
    from meshcat.animation import Animation

    step = max(1, round(1.0 / (fps * slow_motion * dt)))
    animation = Animation(default_framerate=fps)
    geometries = viz.visual_model.geometryObjects
    for frame, k in enumerate(range(0, len(qs), step)):
        pin.forwardKinematics(viz.model, viz.data, qs[k])
        pin.updateGeometryPlacements(viz.model, viz.data, viz.visual_model, viz.visual_data)
        with animation.at_frame(viz.viewer, frame) as anim_frame:
            for i, geom in enumerate(geometries):
                name = viz.getViewerNodeName(geom, pin.GeometryType.VISUAL)
                anim_frame[name].set_transform(viz.visual_data.oMg[i].homogeneous)
            if arrows is not None:
                for path, (base, vector) in zip(viz.arrows, arrows[k]):
                    T, scale = _arrow_pose(base, vector)
                    anim_frame[path].set_transform(T)
                    anim_frame[path].set_property("scale", "vector3", scale)
    viz.viewer.set_animation(animation, play=False)
    viz.display(qs[0])
    if arrows is not None:  # initial pose of the arrows, before play
        for path, (base, vector) in zip(viz.arrows, arrows[0]):
            T, scale = _arrow_pose(base, vector)
            viz.viewer[path].set_transform(T @ np.diag(scale + [1.0]))
    return animation
