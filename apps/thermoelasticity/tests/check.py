"""End-to-end constrained expansion of a uniformly heated bar."""

import math
from pathlib import Path
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET

fixtures = Path(__file__).parent
exe, study = sys.argv[1:]
if study == "Steady":
    boundary = '<OtherThermalBondary i:type="FirstType"><a:Temperature>320</a:Temperature></OtherThermalBondary>'
    power = "0"
    mechanics = "mechanics.xml"
    shift, ay, az = 0, 1.25e-5, 1.25e-5
    frames = [(0, 20)]
else:
    boundary = '<OtherThermalBondary i:type="SecondType"><a:HeatFlux>0</a:HeatFlux></OtherThermalBondary>'
    power = "1e7"  # q / (rho c) = 10 K/s
    mechanics = "tensor.xml"
    shift, ay, az = 1e-8, 2e-5, 3e-5
    frames = [(0, 0), (1, 10), (1.5, 15)]


def check(actual, expected, atol):
    if not math.isclose(actual, expected, abs_tol=atol, rel_tol=2e-5):
        raise AssertionError((actual, expected))


def values(root, name, size):
    data = list(map(float, root.find(f".//DataArray[@Name='{name}']").text.split()))
    if len(data) != size:
        raise AssertionError((name, len(data), size))
    return data


with tempfile.TemporaryDirectory() as tmp:
    out = Path(tmp)
    project = out / "project.xml"
    xml = (fixtures / "project.xml.in").read_text()
    project.write_text(xml.replace("@study@", study).replace("@boundary@", boundary).replace("@power@", power))
    subprocess.run([exe, project, fixtures / mechanics, out], check=True)
    if len(list(out.glob("*.vtu"))) != len(frames):
        raise AssertionError("Unexpected number of snapshots")
    for i, (time, delta) in enumerate(frames):
        root = ET.parse(out / f"stress_{i}.vtu")
        check(values(root, "TimeValue", 1)[0], time, 1e-12)
        points = values(root, "Points", 162)
        displacement = values(root, "Displacement", 162)
        # Axial restraint gives sigma_x = -E alpha delta, with Poisson expansion only in the isotropic case.
        for j, u in enumerate(displacement):
            expected = shift if j % 3 == 0 else (ay if j % 3 == 1 else az) * delta * points[j]
            check(u, expected, 1e-12)
        for vm in values(root, "VonMises", 54):
            check(vm, 1e6 * delta, 1)

    if study == "Steady":
        # Removing the z support leaves a free translation.
        invalid = out / "unsupported.xml"
        invalid.write_text("\n".join(line for line in (fixtures / mechanics).read_text().splitlines() if "uz=" not in line))
        failure = subprocess.run([exe, project, invalid, out], capture_output=True)
        if failure.returncode == 0 or b"rigid motion" not in failure.stderr:
            raise AssertionError(failure.stderr)
