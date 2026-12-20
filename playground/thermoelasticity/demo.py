"""Illustrative package with a top die and a nonuniform nodal temperature."""

import numpy as np

from thermoelastic import Material, solve, write_vtu


def supports(xyz):
    # 3-2-1 supports on three bottom corners remove the rigid modes.
    x, y, z = xyz.T
    u = np.full_like(xyz, np.nan)
    u[(x == 0) & (y == 0) & (z == 0)] = 0
    u[(x == x.max()) & (y == 0) & (z == 0), 1:] = 0
    u[(x == 0) & (y == y.max()) & (z == 0), 2] = 0
    return u


def main():
    knots = [0, 60, 150]
    # Synthetic off-axis substrate with shear-extension coupling.
    c = 1e9 * np.array([
        [36, 7, 4, 0, 0, 3],
        [7, 24, 3, 0, 0, 2],
        [4, 3, 12, 0, 0, 0],
        [0, 0, 0, 5, 1, 0],
        [0, 0, 0, 1, 6, 0],
        [3, 2, 0, 0, 0, 9],
    ])
    a = 1e-6 * np.array([13, 19, 40, 0, 0, 4])
    substrate = Material(knots, [c, .91*c, .65*c], [a, 1.1*a, 1.4*a], 25)

    c = 1e9 * np.diag([102, 102, 102, 80, 80, 80])
    c[:3, :3] += 64e9
    a = 1e-6 * np.array([2.6, 2.6, 2.6, 0, 0, 0])
    die = Material(knots, [c, .99*c, .97*c], [a, 1.15*a, 1.35*a], 25)

    axes = (np.linspace(0, .012, 9), np.linspace(0, .009, 7),
            np.array([0, .0004, .0007]))
    materials = np.full((8, 6, 2), None)
    materials[:, :, 0] = substrate
    materials[2:6, 1:5, 1] = die
    x, y, z = np.meshgrid(*axes, indexing="ij")
    radius2 = (x - .006)**2 + (y - .0045)**2
    temperature = 45 + (55 + 4e4*z) * np.exp(-radius2 / .003**2)
    result = solve(axes, temperature, materials, supports)
    write_vtu("package.vtu", *result)
    print(f"Vertical displacement range: {np.ptp(result[2][..., 2])*1e6:.3f} um")


if __name__ == "__main__":
    main()
