"""Detachment law of the peduncle measured by Li et al. (2016), the same during the whole episode and for every apple.

Li, Karkee, Zhang, Xiao, Feng (2016), Characterizing apple picking patterns for robotic harvesting, Computers and
Electronics in Agriculture 127, 633-640 (Gala; quasi-static tests on cut branches).

  theta   angle of the peduncle from its natural growth direction, about the stem-branch joint, deg
  pull    the fruit detaches when the peduncle tension exceeds  s * Fd(theta),
          Fd = 0.015 theta^2 - 1.155 theta + 26.09 N: the mean of their Eq. 3 (bending against the growth direction) and
          Eq. 4 (along it), as used by Jain et al. (2026). Measured at 10, 20, 30 deg: 0 deg is extrapolated, and above
          30 deg the 30 deg value is kept.
  bend    without any pull it detaches at theta_d (their pendulum test).
  s, theta_d   drawn per apple from the measured values themselves: the 60 points of Fig. 8 divided by Fd, and the 50
          angles of Fig. 7, read from the vector figures (docs/thesis/build/extraer_li2016_fig8.py).

numpy / torch agnostic (only arithmetic): the Isaac stem (harvest.PendulumStem) and the MuJoCo stem share it.
"""
THETA_MAX = 30.0
S_RATIO = [0.45, 0.567, 0.583, 0.621, 0.622, 0.643, 0.669, 0.687, 0.722, 0.728, 0.732, 0.773, 0.81, 0.836, 0.844, 0.848, 0.851, 0.871, 0.872, 0.879, 0.892, 0.894, 0.912, 0.912, 0.92, 0.923, 0.949, 0.95, 0.951, 0.966, 0.968, 1.01, 1.013, 1.023, 1.033, 1.042, 1.054, 1.063, 1.085, 1.141, 1.174, 1.179, 1.199, 1.218, 1.222, 1.235, 1.259, 1.296, 1.305, 1.315, 1.343, 1.356, 1.401, 1.413, 1.444, 1.452, 1.513, 1.546, 1.583, 1.587]
BEND_DEG = [30.5, 31.1, 33.0, 34.1, 34.2, 36.5, 38.2, 39.0, 39.2, 39.9, 40.3, 41.3, 41.9, 42.0, 42.0, 42.1, 43.0, 44.0, 44.8, 45.0, 45.9, 46.1, 46.6, 46.7, 47.0, 47.2, 47.7, 48.3, 48.3, 48.3, 49.0, 49.3, 49.4, 49.6, 50.4, 51.1, 51.3, 52.0, 52.3, 52.3, 52.9, 55.2, 58.4, 59.4, 60.9, 61.9, 62.0, 63.8, 64.7, 70.9]


def fd(theta_clamped):
    """N, for theta already limited to [0, THETA_MAX] deg"""
    return 0.015 * theta_clamped ** 2 - 1.155 * theta_clamped + 26.09
