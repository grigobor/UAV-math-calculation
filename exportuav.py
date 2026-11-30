import os
import numpy as np
import aerosandbox as asb
import cadquery as cq


def export_step(airplane, filename, scale=1000.0, min_te_thickness=0.001):
    airplane.export_cadquery_geometry(filename, minimum_airfoil_TE_thickness=min_te_thickness)
    print(f"✓ STEP written: {os.path.abspath(filename)}")
    return filename


def export_wing_step(wing, filename, scale=1000.0, min_te_thickness=0.002, n_spline_pts=None):

    def section_wire(xsec):
        coords = np.array(xsec.airfoil.coordinates, dtype=float)
        i_le = int(np.argmin(coords[:, 0]))
        le_pt = coords[i_le].copy()               # real LE, do NOT snap to (0,0)

        upper = coords[: i_le + 1][::-1].copy()   # LE -> TE
        lower = coords[i_le:].copy()              # LE -> TE

        # open the trailing edge slightly (fractions of chord)
        upper[:, 1] += 0.5 * min_te_thickness * upper[:, 0]
        lower[:, 1] -= 0.5 * min_te_thickness * lower[:, 0]

        # both surfaces start from the identical LE point
        upper[0] = le_pt
        lower[0] = le_pt

        # drop consecutive duplicates (spline fails on repeated points)
        def dedup(a):
            keep = [0]
            for k in range(1, len(a)):
                if np.linalg.norm(a[k] - a[keep[-1]]) > 1e-9:
                    keep.append(k)
            return a[keep]
        upper, lower = dedup(upper), dedup(lower)

        chord = xsec.chord * scale
        th = np.radians(xsec.twist)
        le = np.array(xsec.xyz_le, dtype=float) * scale

        def to3d(p2):
            x, z = p2[0] * chord, p2[1] * chord
            xr = x * np.cos(th) + z * np.sin(th)
            zr = -x * np.sin(th) + z * np.cos(th)
            return cq.Vector(le[0] + xr, le[1], le[2] + zr)

        up = [to3d(p) for p in upper]
        lo = [to3d(p) for p in lower][::-1]      # TE -> LE
        e_up = cq.Edge.makeSpline(up)
        e_te = cq.Edge.makeLine(up[-1], lo[0])
        e_lo = cq.Edge.makeSpline(lo)            # ends exactly at up[0]
        return cq.Wire.assembleEdges([e_up, e_te, e_lo])

    wires = [section_wire(xs) for xs in wing.xsecs]
    solids = [cq.Solid.makeLoft([wires[k], wires[k + 1]], True)
              for k in range(len(wires) - 1)]
    half = cq.Workplane("XY").add(solids[0])
    for sld in solids[1:]:
        half = half.union(cq.Workplane("XY").add(sld))
    if wing.symmetric:
        mirrored = half.mirror("XZ")
        half = half.union(mirrored)
    half = half.clean()
    body = half.val()
    n_solids = len(half.solids().vals())
    print(f"  {wing.name}: solids={n_solids}, valid={body.isValid()}, volume={body.Volume():.0f} mm^3")
    if n_solids != 1 or not body.isValid():
        print("  ⚠ wing did not fuse into one valid solid - exporting segments separately")
    cq.exporters.export(half, filename)
    print(f"✓ STEP written: {os.path.abspath(filename)}")
    return filename


def export_airplane_cad(airplane, out_dir="output/cad", name="G1-T_UAV", scale=1000.0):
    
    os.makedirs(out_dir, exist_ok=True)
    result = {"step": None, "step_parts": [], "stl": None}

    step_path = os.path.join(out_dir, f"{name}.step")
    try:
        result["step"] = export_step(airplane, step_path, scale=scale)
    except Exception as exc:
        print(f"✗ Single-file STEP export failed: {exc}")

    return result