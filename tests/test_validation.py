"""Analytical and dimensional controls for the acoustic reference suite."""

import numpy as np

from auralis_isaac.validation import FREQ, compare, cues, sphere_transfer


def test_sphere_orders_and_mirror_symmetry():
    x = np.array([[0, 0.13, 0], [0, -0.13, 0]])
    directions = np.array([[0, 1.0, 0], [0, -1.0, 0], [1.0, 0, 0]])
    h = sphere_transfer(directions, x, FREQ)
    np.testing.assert_allclose(h, sphere_transfer(directions, x, FREQ, terms=64), atol=1e-10)
    np.testing.assert_allclose(h[0], h[1, ::-1])
    np.testing.assert_allclose(h[2, 0], h[2, 1])
    assert cues(h)[0][0] < 0


def test_sphere_neumann_boundary():
    a = 0.0875
    dr = 1e-6
    x = np.outer(a + np.arange(3) * dr, [0, 1.0, 0])
    h = sphere_transfer(np.eye(3), x, FREQ)
    derivative = (-3 * h[:, 0] + 4 * h[:, 1] - h[:, 2]) / (2 * dr)
    np.testing.assert_allclose(derivative, 0, atol=1e-4)


def test_delay_and_level_signs():
    response = np.ones((1, 2, len(FREQ)), complex)
    response[:, 0] = 2 * np.exp(-2j * np.pi * FREQ * 300e-6)
    delay, level = cues(response)
    np.testing.assert_allclose(delay, 300)
    np.testing.assert_allclose(level, 20 * np.log10(2))
    assert compare(response, response)["directional_mae_db"] == 0
