"""Small-strain thermoelasticity on conforming Cartesian Hex27 cells."""

from itertools import product
from pathlib import Path

import numpy as np
from scipy.interpolate import make_interp_spline
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve


class Material:
    """Piecewise linear stiffness and instantaneous engineering CTE in global axes."""

    def __init__(self, temperatures, stiffness, alpha, reference):
        c = np.asarray(stiffness, float)
        a = np.asarray(alpha, float)
        n = len(temperatures)
        if n < 2 or c.shape != (n, 6, 6) or a.shape != (n, 6):
            raise ValueError("Expected at least two samples of C[6,6] and alpha[6]")
        if not np.allclose(c, c.transpose(0, 2, 1)):
            raise ValueError("Stiffness must be symmetric")
        np.linalg.cholesky(c)
        self.stiffness = make_interp_spline(temperatures, c, k=1)
        self.primitive = make_interp_spline(temperatures, a, k=1).antiderivative()
        self.origin = self.primitive(reference, extrapolate=False)
        if not np.isfinite(self.origin).all():
            raise ValueError("Reference temperature outside material table")

    def __call__(self, t):
        c = self.stiffness(t, extrapolate=False)
        if not np.isfinite(c).all():
            raise ValueError("Temperature outside material table")
        return c, self.primitive(t) - self.origin


# VTK_TRIQUADRATIC_HEXAHEDRON, on [-1,1]^3
NODES = np.array([
    (-1,-1,-1), (1,-1,-1), (1,1,-1), (-1,1,-1),
    (-1,-1,1), (1,-1,1), (1,1,1), (-1,1,1),
    (0,-1,-1), (1,0,-1), (0,1,-1), (-1,0,-1),
    (0,-1,1), (1,0,1), (0,1,1), (-1,0,1),
    (-1,-1,0), (1,-1,0), (1,1,0), (-1,1,0),
    (-1,0,0), (1,0,0), (0,-1,0), (0,1,0),
    (0,0,-1), (0,0,1), (0,0,0),
])


def basis(points):
    x = points[:, None, :]
    thermal = ((1 + x * NODES[:8]) / 2).prod(axis=2)
    # Tensor products of the three 1D Lagrange polynomials.
    f = np.where(NODES == 0, 1 - x*x, x * (x + NODES) / 2)
    df = np.where(NODES == 0, -2*x, x + NODES / 2)
    return thermal, df * np.roll(f, 1, axis=2) * np.roll(f, 2, axis=2)


def strain_matrix(gradient):
    b = np.zeros((len(gradient), 6, 81))
    dx, dy, dz = gradient.transpose(2, 0, 1)
    b[:, 0, 0::3], b[:, 1, 1::3], b[:, 2, 2::3] = dx, dy, dz
    b[:, 3, 1::3], b[:, 3, 2::3] = dz, dy
    b[:, 4, 0::3], b[:, 4, 2::3] = dz, dx
    b[:, 5, 0::3], b[:, 5, 1::3] = dy, dx
    return b


def solve(axes, temperature, materials, prescribe):
    """Return element-local positions, temperature, displacement and Cauchy stress."""
    axes = tuple(np.asarray(axis, float) for axis in axes)
    shape = tuple(map(len, axes))
    if temperature.shape != shape or materials.shape != tuple(n-1 for n in shape):
        raise ValueError("Expected vertex temperatures and cell materials in xyz order")
    if any(not np.all(np.diff(axis) > 0) for axis in axes):
        raise ValueError("Axes must increase strictly")

    cells = np.argwhere(np.not_equal(materials, None))
    if not len(cells):
        raise ValueError("No solid cells")
    corners = cells[:, None, :] + (NODES[:8] + 1) // 2
    t = temperature[tuple(np.moveaxis(corners, -1, 0))]
    laws = materials[tuple(cells.T)]
    widths = np.column_stack([np.diff(a)[i] for a, i in zip(axes, cells.T)])

    # Integer half-grid indices identify shared DOFs even on nonuniform grids.
    keys = 2*cells[:, None, :] + NODES + 1
    indices, conn = np.unique(keys.reshape(-1, 3), axis=0, return_inverse=True)
    conn = conn.reshape(-1, 27)
    xyz = np.column_stack([np.interp(i/2, np.arange(len(a)), a)
                           for a, i in zip(axes, indices.T)])
    dofs = (3*conn[..., None] + np.arange(3)).reshape(-1, 81)
    q, w = np.polynomial.legendre.leggauss(3)
    weights = np.prod(list(product(w, repeat=3)), axis=1)
    h, grad = basis(np.array(list(product(q, repeat=3))))
    blocks = np.empty((len(cells), 81, 81))
    rhs = np.zeros(xyz.size)
    for e, (law, size, ids) in enumerate(zip(laws, widths, dofs)):
        # Preserve constant endpoint temperatures despite quadrature roundoff.
        tq = np.clip(h @ t[e], t[e].min(), t[e].max())
        c, eth = law(tq)
        b = strain_matrix(grad * (2 / size))
        dv = weights * (size / 2).prod()
        btc = (b.transpose(0, 2, 1) @ c) * dv[:, None, None]
        blocks[e] = (btc @ b).sum(axis=0)
        rhs[ids] += np.einsum("qij,qj->i", btc, eth)

    rows, cols = np.broadcast_arrays(dofs[:, :, None], dofs[:, None, :])
    k = coo_matrix((blocks.ravel(), (rows.ravel(), cols.ravel())),
                   shape=(xyz.size, xyz.size)).tocsr()
    u = np.asarray(prescribe(xyz), float).reshape(xyz.shape).flatten()
    free = np.isnan(u)
    u[free] = 0
    u[free] = spsolve(k[free][:, free], (rhs - k @ u)[free])
    if not np.isfinite(u).all():
        raise ValueError("Failed displacement solve, check constraints")

    h, grad = basis(NODES)
    tn = t @ h.T
    stress = np.empty((len(cells), 27, 6))
    for e, (law, size, ids) in enumerate(zip(laws, widths, dofs)):
        c, eth = law(tn[e])
        strain = strain_matrix(grad * (2 / size)) @ u[ids]
        stress[e] = np.einsum("qij,qj->qi", c, strain - eth)
    return xyz[conn], tn, u.reshape(-1, 3)[conn], stress


def write_vtu(path, xyz, temperature, displacement, stress):
    # Duplicate interface points only in the file to retain one-sided stresses.
    n = temperature.size
    with Path(path).open("w", encoding="utf-8") as out:
        def array(name, data, components=1, dtype="Float64"):
            out.write(f'<DataArray Name="{name}" type="{dtype}" '
                      f'NumberOfComponents="{components}" format="ascii">\n')
            np.savetxt(out, data.reshape(-1, components),
                       fmt="%.16g" if dtype == "Float64" else "%d")
            out.write("</DataArray>\n")

        out.write('<VTKFile type="UnstructuredGrid" version="1.0" byte_order="LittleEndian">'
                  f'<UnstructuredGrid><Piece NumberOfPoints="{n}" NumberOfCells="{len(xyz)}">'
                  '<PointData Scalars="Temperature" Vectors="Displacement" Tensors="Stress">')
        array("Temperature", temperature)
        array("Displacement", displacement, 3)
        array("Stress", stress[..., [0, 5, 4, 5, 1, 3, 4, 3, 2]], 9)
        out.write("</PointData><Points>")
        array("Points", xyz, 3)
        out.write("</Points><Cells>")
        array("connectivity", np.arange(n), dtype="Int64")
        array("offsets", np.arange(27, n+1, 27), dtype="Int64")
        array("types", np.full(len(xyz), 29), dtype="UInt8")
        out.write("</Cells></Piece></UnstructuredGrid></VTKFile>\n")
