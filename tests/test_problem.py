import dataclasses

import numpy as np
import pytest

from signorini import ContactProblem


def test_from_dynamics_builds_delassus():
    rng = np.random.default_rng(0)
    M = np.diag([1.0, 2.0, 3.0, 4.0])
    J = rng.normal(size=(3, 4))
    v_f = rng.normal(size=4)
    problem = ContactProblem.from_dynamics(M, J, v_f, 0.5, R=0.1)
    np.testing.assert_allclose(problem.G, J @ np.linalg.inv(M) @ J.T, atol=1e-12)
    np.testing.assert_allclose(problem.g, J @ v_f)
    np.testing.assert_allclose(problem.G_eff, problem.G + 0.1 * np.eye(3))
    assert problem.nc == 1 and problem.has_dynamics


def test_partial_dynamics_rejected():
    with pytest.raises(ValueError, match="together"):
        ContactProblem(np.eye(3), np.zeros(3), 0.5, 1, M=np.eye(3))


def test_compliance_validation_and_replace():
    with pytest.raises(ValueError, match="compliance"):
        ContactProblem(np.eye(3), np.zeros(3), 0.5, 1, R=-1.0)
    soft = ContactProblem(np.eye(3), np.zeros(3), 0.5, 1, R=0.2)
    hard = dataclasses.replace(soft, R=0.0)
    np.testing.assert_allclose(hard.G_eff, np.eye(3))


def test_indices():
    problem = ContactProblem(np.eye(6), np.zeros(6), 0.5, 2)
    np.testing.assert_array_equal(problem.normal_idx, [2, 5])
    np.testing.assert_array_equal(problem.tangent_idx, [0, 1, 3, 4])
