# PRUEBA cilA_Q2Q1_m4_sinViscRes
# Cilindro A: Q2Q1 malla 4 SIN el termino viscoso del residuo VMS (mu lap u).
# Copia de cylinder_vms_qs_3d.py con estos valores fijos (ver TEST SETTINGS y
# DISCRETIZATION CHOICES). Correr con: sbatch cilA_Q2Q1_m4_sinViscRes.sh
"""
DFG benchmark 3D-3Z with VMS stabilization (quasi-static subscales).
Unsteady flow around a cylinder in a square channel (Re = 100 at t = 4 s,
time interval [0, 8] s).

This is the 3D Galerkin Picard cylinder solver with the VMS formulation of the
2D quasi-static cylinder code added (algebraic subgrid scales, quasi-static,
linear subscales; section 3.3 of the VMS-ROM paper):

    subscales    u' = -tau1 R_m,      p' = -tau2 R_c
    residuals    R_m = rho du/dt + rho (u_k . grad) u + grad p - mu lap u
                 R_c = div u
    VMS terms    + sum_K tau1 (R_m, rho (u_k . grad) v + grad q + mu lap v)_K
                 + sum_K tau2 (div u, div v)_K
    parameters   tau1 = [C1 mu / h_v^2 + C2 rho |u_k| / h_c + C4 rho / dt]^-1
                 tau2 = C3 h_v^2 / tau1
                 h_v = h / k^2, h_c = h / k   (k = velocity degree; h_v = h_c = h for Q1)

The BDF time derivative is part of R_m, so the extra terms vanish for the exact
solution (consistent method).

Options (top of the file; most can also be given on the command line):
    QUICK_TEST     True: run to T = 1 s only; False: full run to T = 8 s
    C1..C4, DT     VMS constants and time step
    ELEMENT        "Q1Q1" (equal order) or "Q2Q1" (Taylor-Hood), both with VMS.
                   Can also be given on the command line (see below).
    MESH_TYPE      "hex" (FeatFlow O-grid), "extruded" (2D quads extruded in z),
                   "tet"
    OUTLET         "do_nothing" (benchmark: -p div v, no pressure condition) or
                   "pressure" (p = 0 on the outlet)
    NONLINEAR      "picard" (iterate to tol) or "semi_implicit" (one solve per
                   step with u_k = 2 u^n - u^(n-1))
    LINEAR_SOLVER  "mumps" (direct) or "gmres" (GMRES + block Jacobi/ILU,
                   falls back to MUMPS when it does not converge)

Command line (optional; overrides the defaults at the top of the file):
    mpirun -n 16 python cylinder_vms_qs_3d.py Q2Q1               -> Q2Q1, MESH_FACTOR 4
    mpirun -n 16 python cylinder_vms_qs_3d.py Q1Q1               -> Q1Q1, MESH_FACTOR 8
    mpirun -n 16 python cylinder_vms_qs_3d.py Q1Q1 4             -> Q1Q1, MESH_FACTOR 4
    mpirun -n 16 python cylinder_vms_qs_3d.py Q1Q1 8 --c3 0.25   -> other VMS constant
Options: --c1 --c2 --c3 --c4 --dt --nonlinear --outlet --solver --quick
(python cylinder_vms_qs_3d.py --help lists them).
Each configuration writes to its own folder, e.g.
results3DCylVMS_Q1Q1_m8_c3-0.25 (options that differ from the defaults are in
the name). Under Slurm the job ID is appended (..._job<ID>), so a rerun never
overwrites an earlier one. The folder also gets config.json (all parameters,
status and run time) and coefficients.txt (updated every 0.05 s).

Drag and lift: surface integral over the cylinder,
    c = (2 / (rho U^2 D H)) * int_S (mu grad(u) n - p n) dS
If featflow_benchvalues.txt (FeatFlow BenchValues: Time, Drag, Lift, ZForce) is
next to this script, the plots include the reference and the run prints errors.

Geometry (Schäfer & Turek 1996):
    channel  [0, 2.5] x [0, 0.41] x [0, 0.41]
    cylinder diameter D = 0.1, axis parallel to z, centre (x, y) = (0.5, 0.2),
             spanning the full channel height in z
Inflow:
    u(0, y, z, t) = 16 Um y z (H - y)(H - z) sin(pi t / 8) / H^4,  Um = 2.25
    -> mean velocity U_mean = 4 Um / 9 = 1.0 at t = 4, Re = U_mean D / nu = 100
Coefficients:
    c_D = 2 F_D / (rho U_mean^2 D H),   c_L = 2 F_L / (rho U_mean^2 D H)
    delta_p = p(0.45, 0.2, 0.205) - p(0.55, 0.2, 0.205)
"""

import argparse
import gmsh
import json
import numpy as np
import ufl
import adios4dolfinx
import os
import shutil
import sys
import time

from mpi4py import MPI
from petsc4py import PETSc

from basix.ufl import element, mixed_element
from dolfinx import geometry
from dolfinx.io import gmsh as gmshio
from dolfinx.io import XDMFFile
from dolfinx.fem import (
    Constant,
    Function,
    functionspace,
    form,
    locate_dofs_topological,
    dirichletbc,
    extract_function_spaces,
    assemble_scalar
)
from dolfinx.fem.petsc import (
    assemble_matrix,
    assemble_vector,
    apply_lifting,
    set_bc,
    create_matrix,
    create_vector,
)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pathlib import Path

comm = MPI.COMM_WORLD

# =============================================================================
# RUN LENGTH
# =============================================================================
# QUICK_TEST = True: run only to T = 1 s to check that everything works
#              (Re is still ~38 at t = 1, so no vortex shedding yet).
# QUICK_TEST = False: full benchmark interval [0, 8] s.
QUICK_TEST = False

# =============================================================================
# TEST SETTINGS (a test file sets these; command-line options still override)
# =============================================================================
RUN_NAME = "cilA_Q2Q1_m4_sinViscRes"  # e.g. "cilA_Q2Q1_m4_sinViscRes": results go to
                             # results_<RUN_NAME>_job<ID> and the plots use this name
MESH_FACTOR_DEFAULT = None   # None: 4 for Q2Q1, 8 for Q1Q1
VISC_RESIDUAL_MODE = "off"  # mu lap(u) in the VMS residual: "auto" (on for Q2Q1,
                             # off for Q1Q1), "on" or "off"

# =============================================================================
# DISCRETIZATION CHOICES
# =============================================================================
# ELEMENT
#   "Q1Q1": equal-order velocity/pressure (P1/P1 on tets), as in the 2D
#           quasi-static VMS code. Here the VMS terms are what make the
#           pressure stable.
#   "Q2Q1": Taylor-Hood (P2/P1 on tets) plus the same VMS terms.
ELEMENT = "Q2Q1"

# Stabilization constants (same as the 2D quasi-static code)
C1 = 4.0      # viscous part of tau1
C2 = 2.0     # convective part of tau1
C3 = 1.0     # tau2 = C3 h^2 / tau1 (C3 = 1/C1 gives the paper's eq. 48)
C4 = 0.0     # dt part of tau1 (0 = quasi-static, as in the 2D code)

# Time step (snapshots are still written every 0.05 s)
DT = 0.01

# OUTLET
#   "do_nothing": pressure term written as -p div v, no pressure condition;
#                 natural condition mu du/dn - p n = 0 (as in the benchmark).
#   "pressure":   grad p term, p = 0 imposed on the outlet (previous version).
OUTLET = "do_nothing"

# NONLINEAR
#   "picard":        iterate until ||u_new - u_k|| < tol (at most maxiter).
#   "semi_implicit": one linear solve per step, convection and tau evaluated
#                    with u_k = 2 u^n - u^(n-1). Second order with BDF2, and
#                    cheaper when Picard needs 2 or more iterations.
NONLINEAR = "semi_implicit"

# Picard initial guess: 2 u^n - u^(n-1) instead of u^n (fewer iterations).
# Always on for "semi_implicit".
EXTRAPOLATE = True

# LINEAR_SOLVER
#   "mumps": direct LU (robust, memory grows quickly with mesh size).
#   "gmres": GMRES + block Jacobi with ILU(0) on each process. Works because
#            the VMS terms put tau1 (grad p, grad q) in the pressure block.
#            Much cheaper per solve than refactorizing with MUMPS every step.
#            If GMRES does not converge, that solve is redone with MUMPS; after
#            MAX_FALLBACKS failures in a row the run switches to MUMPS for good.
#            (On the cluster runs of Dec 2026 GMRES failed for both Q2Q1 m4
#            and Q1Q1 m8, so MUMPS is the default.)
LINEAR_SOLVER = "mumps"
GMRES_RTOL = 1e-8
GMRES_MAXIT = 500
GMRES_RESTART = 100
MAX_FALLBACKS = 3

# =============================================================================
# COMMAND LINE (overrides the defaults above)
# =============================================================================
#   python cylinder_vms_qs_3d.py [ELEMENT] [MESH_FACTOR] [--c1 X] [--c2 X]
#       [--c3 X] [--c4 X] [--dt X] [--nonlinear picard|semi_implicit]
#       [--outlet do_nothing|pressure] [--solver mumps|gmres] [--quick]
# Examples:
#   mpirun -n 16 python cylinder_vms_qs_3d.py Q2Q1
#   mpirun -n 16 python cylinder_vms_qs_3d.py Q1Q1 8 --c3 0.25
#   mpirun -n 16 python cylinder_vms_qs_3d.py Q2Q1 4 --c4 1 --dt 0.005
_parser = argparse.ArgumentParser(description="DFG 3D-3Z cylinder with quasi-static VMS")
_parser.add_argument("element", nargs="?", default=ELEMENT, help="Q2Q1 or Q1Q1")
_parser.add_argument("mesh_factor", nargs="?", type=int, default=None,
                     help="cells = 96 * MESH_FACTOR^3 (default: 4 for Q2Q1, 8 for Q1Q1)")
_parser.add_argument("--c1", type=float, default=C1, help="viscous constant of tau1")
_parser.add_argument("--c2", type=float, default=C2, help="convective constant of tau1")
_parser.add_argument("--c3", type=float, default=C3, help="tau2 = c3 h^2 / tau1")
_parser.add_argument("--c4", type=float, default=C4, help="dt part of tau1 (0 = quasi-static)")
_parser.add_argument("--dt", type=float, default=DT, help="time step")
_parser.add_argument("--nonlinear", choices=("semi_implicit", "picard"), default=NONLINEAR)
_parser.add_argument("--outlet", choices=("do_nothing", "pressure"), default=OUTLET)
_parser.add_argument("--solver", choices=("mumps", "gmres"), default=LINEAR_SOLVER)
_parser.add_argument("--quick", action="store_true", default=QUICK_TEST,
                     help="run to T = 1 s only")
_parser.add_argument("--visc-residual", choices=("auto", "on", "off"), default=VISC_RESIDUAL_MODE,
                     help="mu lap(u) in the VMS residual: auto = on for Q2Q1, off for Q1Q1")
_args = _parser.parse_args()

ELEMENT = _args.element.upper()
if ELEMENT not in ("Q1Q1", "Q2Q1"):
    raise ValueError(f"Unknown ELEMENT '{_args.element}' (use Q1Q1 or Q2Q1)")
C1, C2, C3, C4 = _args.c1, _args.c2, _args.c3, _args.c4
DT = _args.dt
if not DT > 0:
    raise ValueError("--dt must be positive")
NONLINEAR = _args.nonlinear
OUTLET = _args.outlet
LINEAR_SOLVER = _args.solver
QUICK_TEST = _args.quick

DEG_U = 1 if ELEMENT == "Q1Q1" else 2
DEG_P = 1

# Quadrature degree for all volume terms. tau is not a polynomial, so UFL's
# automatic estimate becomes very large; this fixes it.
QUAD_DEG = 2 * DEG_U + 2

# Include mu*lap(u) in the residual and mu*lap(v) in the adjoint test term.
# For Q1 it is (almost) zero inside each cell, so it is left out by default.
# For Q2 it is included (--visc-residual off removes it). Note: in ASGS this
# adds -tau1 mu^2 (lap u, lap v), which is negative; if C1 is too small for the
# cells (e.g. curved 27-node hexahedra) the method can lose stability. If form
# compilation fails, the code switches it off automatically and says so.
if _args.visc_residual == "auto":
    VISC_RESIDUAL = DEG_U >= 2
else:
    VISC_RESIDUAL = _args.visc_residual == "on"

# =============================================================================
# MESH SIZE (hex mesh)
# =============================================================================
# Cells = 96 * MESH_FACTOR^3. MESH_FACTOR 4 = FeatFlow level 1 (6144 cells),
# 8 = level 2 (49152 cells). 3 gives 2592 cells (quick runs).
# Q1/Q1 needs about one level finer than Q2/Q1 for similar accuracy; Q1/Q1 at
# 8 has roughly as many unknowns as Q2/Q1 at 4.
MESH_FACTOR = 8 if ELEMENT == "Q1Q1" else 4
if MESH_FACTOR_DEFAULT is not None:
    MESH_FACTOR = MESH_FACTOR_DEFAULT
if _args.mesh_factor is not None:
    MESH_FACTOR = _args.mesh_factor
if MESH_FACTOR < 1:
    raise ValueError("MESH_FACTOR must be a positive integer")

# Options that differ from the defaults go into the folder name and the label,
# e.g. results3DCylVMS_Q1Q1_m8_c3-0.25_job13110 and "Q1Q1 m8 c3=0.25".
# (The linear solver is left out: it does not change the solution.)
_changed = []
for _name in ("c1", "c2", "c3", "c4", "dt"):
    _value = getattr(_args, _name)
    if _value != _parser.get_default(_name):
        _changed.append((_name, f"{_value:g}"))
for _name in ("nonlinear", "outlet"):
    _value = getattr(_args, _name)
    if _value != _parser.get_default(_name):
        _changed.append((_name, _value))
if _args.visc_residual != _parser.get_default("visc_residual"):
    _changed.append((f"viscres-{_args.visc_residual}", ""))
if QUICK_TEST:
    _changed.append(("quick", ""))
RUN_LABEL = " ".join([RUN_NAME if RUN_NAME else f"{ELEMENT} m{MESH_FACTOR}"]
                     + [f"{k}={v}" if k in ("c1", "c2", "c3", "c4", "dt") else (v or k)
                        for k, v in _changed])

# =============================================================================
# OUTPUT FOLDER (one per configuration; under Slurm, one per job)
# =============================================================================
out_name = f"results_{RUN_NAME}" if RUN_NAME else f"results3DCylVMS_{ELEMENT}_m{MESH_FACTOR}"
for _name, _value in _changed:
    if _name in ("c1", "c2", "c3", "c4", "dt"):
        out_name += f"_{_name}-{_value}"
    else:
        out_name += f"_{_value or _name}"
if os.environ.get("SLURM_JOB_ID"):
    out_name += f"_job{os.environ['SLURM_JOB_ID']}"
out_dir = Path(__file__).resolve().parent / out_name
if comm.rank == 0:
    out_dir.mkdir(parents=True, exist_ok=True)
comm.barrier()

# ADIOS output (BP4 is a directory)
bp_path = out_dir / "results.bp"
if comm.rank == 0 and bp_path.exists():
    shutil.rmtree(bp_path)
comm.barrier()

# =============================================================================
# MESH GENERATION
# =============================================================================

# Geometry parameters
L = 2.5             # channel length (x)
H = 0.41            # channel height (y) and width (z)
c_x, c_y = 0.5, 0.2
r = 0.05
D = 2.0 * r
gdim = 3

# Mesh type
#   "hex": FeatFlow-style mesh. A structured 2D quad mesh (O-grid around the
#          cylinder, 1 block upstream, 3 columns downstream; 24 quads at the
#          coarsest level) extruded in z with 4 cell layers, then refined.
#          Cell counts match FeatFlow's levels:
#          LEVEL 1 -> 6144, 2 -> 49152, 3 -> 393216 hexahedra.
#   "extruded": unstructured quads on the x-y cross-section (Gmsh
#          Frontal-Delaunay for quads, full recombination, smooth size
#          fields), extruded in z into hexahedra. No block interfaces, so no
#          zigzag marks at the interfaces. Sizes: EXT_* below.
#   "tet": unstructured tetrahedral mesh with size fields (res_* below).
MESH_TYPE = "hex"
# (hex only: MESH_FACTOR is set above, next to ELEMENT)

# hex only: ratio of the outermost to the innermost radial cell size in the
# O-grid around the cylinder (1.0 = uniform, larger = finer at the cylinder)
SPOKE_GROWTH = 4.0

# extruded only: sizes (from the 2D cylinder mesh, adapted to 3D-3Z)
EXT_RES_CYL = r / 5            # on the cylinder
EXT_RES_NEAR = 0.075 * H       # reached 2H away from the cylinder
EXT_RES_WAKE = 0.02            # wake box
EXT_RES_FAR = 0.25 * H         # outside the wake box
EXT_WAKE_XMIN = c_x - 2 * r    # wake box starts just ahead of the cylinder
N_Z = 16                       # cell layers across the channel width (z)
Z_GROWTH = 1.0                 # middle/wall layer thickness ratio (1 = uniform,
                               # >1 = finer layers at the z walls)
# With these values: ~2,500-3,000 quads x 16 layers ~ 40-50k hexahedra
# (about FeatFlow level 2). For a quicker run: EXT_RES_WAKE = 0.03, N_Z = 8.

# tet only: mesh sizes
res_min = r / 4     # on the cylinder surface
res_wake = 0.03     # in the wake box behind the cylinder
res_far = 0.15 * H  # everywhere else

model_rank = 0

gmsh.initialize()
gmsh.option.setNumber("General.Terminal", 1 if comm.rank == model_rank else 0)

inlet_marker, outlet_marker, wall_marker, obstacle_marker = 2, 3, 4, 5
fluid_marker = 1


def tag_boundaries(vols):
    """Add physical groups for the fluid volume and boundary surfaces."""
    gmsh.model.addPhysicalGroup(gdim, [v[1] for v in vols], fluid_marker)
    gmsh.model.setPhysicalName(gdim, fluid_marker, "Fluid")

    inflow, outflow, walls, obstacle = [], [], [], []
    tol = 1e-6
    ctol = 1e-3
    for dim, tag in gmsh.model.getBoundary(vols, combined=True, oriented=False):
        xmin, ymin, zmin, xmax, ymax, zmax = gmsh.model.getBoundingBox(dim, abs(tag))
        if abs(xmin) < tol and abs(xmax) < tol:
            inflow.append(abs(tag))
        elif abs(xmin - L) < tol and abs(xmax - L) < tol:
            outflow.append(abs(tag))
        elif (xmin > c_x - r - ctol and xmax < c_x + r + ctol
              and ymin > c_y - r - ctol and ymax < c_y + r + ctol
              and zmax - zmin > tol):
            obstacle.append(abs(tag))   # curved cylinder surface
        else:
            walls.append(abs(tag))      # y = 0, y = H, z = 0, z = H

    for name, group in [("inlet", inflow), ("outlet", outflow),
                        ("walls", walls), ("obstacle", obstacle)]:
        if not group:
            raise RuntimeError(f"No surfaces classified as {name}")

    gmsh.model.addPhysicalGroup(2, inflow, inlet_marker)
    gmsh.model.setPhysicalName(2, inlet_marker, "Inlet")
    gmsh.model.addPhysicalGroup(2, outflow, outlet_marker)
    gmsh.model.setPhysicalName(2, outlet_marker, "Outlet")
    gmsh.model.addPhysicalGroup(2, walls, wall_marker)
    gmsh.model.setPhysicalName(2, wall_marker, "Walls")
    gmsh.model.addPhysicalGroup(2, obstacle, obstacle_marker)
    gmsh.model.setPhysicalName(2, obstacle_marker, "Obstacle")

    print(f"Inlet: {inflow}  Outlet: {outflow}  Walls: {walls}  Obstacle: {obstacle}")
    return obstacle


def build_hex_model():
    """FeatFlow-style extruded hexahedral mesh (structured, Q2 geometry)."""
    geo = gmsh.model.geo

    f = MESH_FACTOR               # cells = 96 * f^3
    n_c = 2 * f                   # cells per quarter of the O-grid (around)
    n_r = 2 * f                   # cells along the O-grid spokes (radial)
    n_l = 1 * f                   # cells in x, upstream block
    n_col = 1 * f                 # cells in x, each downstream column
    n_z = 4 * f                   # cells in z

    x0, x1 = c_x - 0.2, c_x + 0.2          # O-grid block [0.3, 0.7] x [0, H]
    x_cols = [1.15, 1.65, L]               # downstream column boundaries

    # --- O-grid around the cylinder ---
    s = r / np.sqrt(2.0)
    C = geo.addPoint(c_x, c_y, 0)
    pc = [geo.addPoint(c_x + s, c_y - s, 0), geo.addPoint(c_x + s, c_y + s, 0),
          geo.addPoint(c_x - s, c_y + s, 0), geo.addPoint(c_x - s, c_y - s, 0)]
    q = [geo.addPoint(x1, 0, 0), geo.addPoint(x1, H, 0),
         geo.addPoint(x0, H, 0), geo.addPoint(x0, 0, 0)]

    arcs = [geo.addCircleArc(pc[i], C, pc[(i + 1) % 4]) for i in range(4)]
    spokes = [geo.addLine(pc[i], q[i]) for i in range(4)]
    sides = [geo.addLine(q[i], q[(i + 1) % 4]) for i in range(4)]

    surfaces = []
    for i in range(4):
        j = (i + 1) % 4
        loop = geo.addCurveLoop([arcs[i], spokes[j], -sides[i], -spokes[i]])
        surfaces.append(geo.addPlaneSurface([loop]))

    # --- Upstream block [0, x0] x [0, H] ---
    a0 = geo.addPoint(0, 0, 0)
    a1 = geo.addPoint(0, H, 0)
    l_bot = geo.addLine(a0, q[3])
    l_top = geo.addLine(q[2], a1)
    l_in = geo.addLine(a1, a0)
    surfaces.append(geo.addPlaneSurface(
        [geo.addCurveLoop([l_bot, -sides[2], l_top, l_in])]))

    # --- Downstream columns ---
    col_x_lines, col_y_lines = [], []
    prev_b, prev_t, prev_side = q[0], q[1], sides[0]
    for xc in x_cols:
        pb = geo.addPoint(xc, 0, 0)
        pt = geo.addPoint(xc, H, 0)
        lb = geo.addLine(prev_b, pb)
        ls = geo.addLine(pb, pt)
        lt = geo.addLine(pt, prev_t)
        surfaces.append(geo.addPlaneSurface(
            [geo.addCurveLoop([lb, ls, lt, -prev_side])]))
        col_x_lines += [lb, lt]
        col_y_lines.append(ls)
        prev_b, prev_t, prev_side = pb, pt, ls

    # --- Structured (transfinite) distribution ---
    for c in arcs + sides + [l_in] + col_y_lines:
        geo.mesh.setTransfiniteCurve(c, n_c + 1)
    growth = SPOKE_GROWTH ** (1.0 / max(n_r - 1, 1))
    for c in spokes:
        geo.mesh.setTransfiniteCurve(c, n_r + 1, "Progression", growth)
    for c in [l_bot, l_top]:
        geo.mesh.setTransfiniteCurve(c, n_l + 1)
    for c in col_x_lines:
        geo.mesh.setTransfiniteCurve(c, n_col + 1)
    for srf in surfaces:
        geo.mesh.setTransfiniteSurface(srf)
        geo.mesh.setRecombine(2, srf)

    # --- Extrude in z with n_z hexahedral layers ---
    geo.extrude([(2, srf) for srf in surfaces], 0, 0, H,
                numElements=[n_z], recombine=True)
    geo.synchronize()

    vols = gmsh.model.getEntities(dim=gdim)
    tag_boundaries(vols)

    gmsh.model.mesh.generate(gdim)
    gmsh.model.mesh.setOrder(2)   # 27-node hexahedra: curved cylinder surface

    print(f"Hex mesh factor {MESH_FACTOR}: {96 * f**3} cells expected")


def z_layer_heights(n, growth):
    """Cumulative normalized layer heights for gmsh extrusion, graded
    symmetrically towards both z walls (growth = middle/wall thickness)."""
    if n <= 1 or abs(growth - 1.0) < 1e-12:
        return [(i + 1) / n for i in range(n)]
    half = (n - 1) / 2.0
    q = growth ** (1.0 / half)
    thick = np.array([q ** min(i, n - 1 - i) for i in range(n)], dtype=float)
    cum = np.cumsum(thick) / thick.sum()
    cum[-1] = 1.0
    return [float(c) for c in cum]


def build_extruded_model():
    """2D unstructured quad mesh of the cross-section, extruded in z."""
    occ = gmsh.model.occ
    rect = occ.addRectangle(0, 0, 0, L, H)
    disk = occ.addDisk(c_x, c_y, 0, r, r)
    occ.cut([(2, rect)], [(2, disk)])
    occ.synchronize()

    surfs = gmsh.model.getEntities(2)
    cyl_curves = []
    for dim, tag in gmsh.model.getBoundary(surfs, oriented=False):
        xmin, ymin, _, xmax, ymax, _ = gmsh.model.getBoundingBox(dim, abs(tag))
        if (xmin > c_x - r - 1e-3 and xmax < c_x + r + 1e-3
                and ymin > c_y - r - 1e-3 and ymax < c_y + r + 1e-3):
            cyl_curves.append(abs(tag))
    if not cyl_curves:
        raise RuntimeError("Cylinder curve not found in the 2D cross-section")

    # Refinement around the cylinder
    dist = gmsh.model.mesh.field.add("Distance")
    gmsh.model.mesh.field.setNumbers(dist, "CurvesList", cyl_curves)
    gmsh.model.mesh.field.setNumber(dist, "Sampling", 200)
    thr = gmsh.model.mesh.field.add("Threshold")
    gmsh.model.mesh.field.setNumber(thr, "InField", dist)
    gmsh.model.mesh.field.setNumber(thr, "SizeMin", EXT_RES_CYL)
    gmsh.model.mesh.field.setNumber(thr, "SizeMax", EXT_RES_NEAR)
    gmsh.model.mesh.field.setNumber(thr, "DistMin", r)
    gmsh.model.mesh.field.setNumber(thr, "DistMax", 2 * H)

    # Wake box
    box = gmsh.model.mesh.field.add("Box")
    gmsh.model.mesh.field.setNumber(box, "VIn", EXT_RES_WAKE)
    gmsh.model.mesh.field.setNumber(box, "VOut", EXT_RES_FAR)
    gmsh.model.mesh.field.setNumber(box, "XMin", EXT_WAKE_XMIN)
    gmsh.model.mesh.field.setNumber(box, "XMax", L)
    gmsh.model.mesh.field.setNumber(box, "YMin", 0.0)
    gmsh.model.mesh.field.setNumber(box, "YMax", H)
    gmsh.model.mesh.field.setNumber(box, "ZMin", -1.0)
    gmsh.model.mesh.field.setNumber(box, "ZMax", H + 1.0)

    fmin = gmsh.model.mesh.field.add("Min")
    gmsh.model.mesh.field.setNumbers(fmin, "FieldsList", [thr, box])
    gmsh.model.mesh.field.setAsBackgroundMesh(fmin)

    gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
    gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 0)
    gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 0)

    # All-quad cross-section
    gmsh.option.setNumber("Mesh.Algorithm", 8)
    gmsh.option.setNumber("Mesh.RecombinationAlgorithm", 2)
    gmsh.option.setNumber("Mesh.RecombineAll", 1)

    # Extrude the cross-section into hexahedral layers
    occ.extrude(surfs, 0, 0, H, numElements=[1] * N_Z,
                heights=z_layer_heights(N_Z, Z_GROWTH), recombine=True)
    occ.synchronize()

    vols = gmsh.model.getEntities(dim=gdim)
    tag_boundaries(vols)

    gmsh.model.mesh.generate(gdim)
    gmsh.model.mesh.setOrder(2)   # 27-node hexahedra: curved cylinder surface


def build_tet_model():
    """Unstructured tetrahedral mesh with distance/box size fields."""
    # Channel box minus a cylinder spanning the full height in z
    box = gmsh.model.occ.addBox(0, 0, 0, L, H, H)
    cyl = gmsh.model.occ.addCylinder(c_x, c_y, 0, 0, 0, H, r)
    gmsh.model.occ.cut([(gdim, box)], [(gdim, cyl)])
    gmsh.model.occ.synchronize()

    vols = gmsh.model.getEntities(dim=gdim)
    assert len(vols) == 1, f"Expected one fluid volume, found {len(vols)}"
    obstacle = tag_boundaries(vols)

    # Distance field around the cylinder surface
    distance_field = gmsh.model.mesh.field.add("Distance")
    gmsh.model.mesh.field.setNumbers(distance_field, "SurfacesList", obstacle)
    gmsh.model.mesh.field.setNumber(distance_field, "Sampling", 100)

    # Threshold: small h near obstacle, larger away from it
    threshold_field = gmsh.model.mesh.field.add("Threshold")
    gmsh.model.mesh.field.setNumber(threshold_field, "InField", distance_field)
    gmsh.model.mesh.field.setNumber(threshold_field, "SizeMin", res_min)
    gmsh.model.mesh.field.setNumber(threshold_field, "SizeMax", res_far)
    gmsh.model.mesh.field.setNumber(threshold_field, "DistMin", r)
    gmsh.model.mesh.field.setNumber(threshold_field, "DistMax", 2 * H)

    # Box: moderately refined wake behind the cylinder
    box_field = gmsh.model.mesh.field.add("Box")
    gmsh.model.mesh.field.setNumber(box_field, "VIn", res_wake)
    gmsh.model.mesh.field.setNumber(box_field, "VOut", res_far)
    gmsh.model.mesh.field.setNumber(box_field, "XMin", c_x - 2 * r)
    gmsh.model.mesh.field.setNumber(box_field, "XMax", c_x + 10 * D)
    gmsh.model.mesh.field.setNumber(box_field, "YMin", 0.0)
    gmsh.model.mesh.field.setNumber(box_field, "YMax", H)
    gmsh.model.mesh.field.setNumber(box_field, "ZMin", 0.0)
    gmsh.model.mesh.field.setNumber(box_field, "ZMax", H)
    gmsh.model.mesh.field.setNumber(box_field, "Thickness", 0.1)

    # Combine both fields
    min_field = gmsh.model.mesh.field.add("Min")
    gmsh.model.mesh.field.setNumbers(min_field, "FieldsList", [threshold_field, box_field])
    gmsh.model.mesh.field.setAsBackgroundMesh(min_field)

    gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
    gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 0)
    gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 0)

    # Second-order tetrahedral mesh (curved cylinder surface)
    gmsh.option.setNumber("Mesh.Algorithm", 6)
    gmsh.option.setNumber("Mesh.Algorithm3D", 1)
    gmsh.model.mesh.generate(gdim)
    gmsh.model.mesh.optimize("Netgen")
    gmsh.model.mesh.setOrder(2)


if comm.rank == model_rank:
    if MESH_TYPE == "hex":
        build_hex_model()
    elif MESH_TYPE == "extruded":
        build_extruded_model()
    elif MESH_TYPE == "tet":
        build_tet_model()
    else:
        raise ValueError(f"Unknown MESH_TYPE '{MESH_TYPE}'")

# Load mesh and boundary markers
mesh_data = gmshio.model_to_mesh(gmsh.model, comm, model_rank, gdim=gdim)
mesh = mesh_data.mesh
assert mesh_data.facet_tags is not None
ft = mesh_data.facet_tags
ft.name = "Facet markers"

gmsh.finalize()

tdim = mesh.topology.dim
fdim = tdim - 1
mesh.topology.create_connectivity(fdim, tdim)

if comm.rank == 0:
    print(f"Mesh ({MESH_TYPE}): {mesh.topology.index_map(tdim).size_global} cells "
          f"({mesh.topology.cell_type.name})")

# Write mesh to ADIOS
adios4dolfinx.write_mesh(str(bp_path), mesh, engine="BP4")


class _WritableTags:
    """Copy of a MeshTags with writable arrays, for adios4dolfinx.write_meshtags.

    dolfinx returns MeshTags.values as a read-only numpy array, and newer ADIOS2
    Python bindings (nanobind) reject read-only arrays in DefineVariable
    ("can't be defined with an object with type <class 'numpy.ndarray'>").
    The file written is the same, so adios4dolfinx.read_meshtags reads it as usual.
    """

    def __init__(self, tags):
        self.dim = tags.dim
        self.name = tags.name
        self.indices = np.array(tags.indices, copy=True)
        self.values = np.array(tags.values, copy=True)


# The facet tags are only extra information for later use (ROM); if writing
# them fails, report why and continue (the simulation does not need them).
try:
    adios4dolfinx.write_meshtags(str(bp_path), mesh, _WritableTags(ft),
                                 meshtag_name="facet_tags", engine="BP4")
except Exception as e:
    if comm.rank == 0:
        print(f"WARNING: facet tags not written to {bp_path.name} "
              f"({type(e).__name__}: {e}). Continuing; mesh and snapshots "
              f"are still written.", flush=True)

# =============================================================================
# PARAMETERS
# =============================================================================
T = 1.0 if QUICK_TEST else 8.0
dt = DT

tol = 1e-3
maxiter = 5
alpha = 1.0

mu = Constant(mesh, PETSc.ScalarType(1e-3))
rho = Constant(mesh, PETSc.ScalarType(1.0))

Um = 2.25           # maximum inflow velocity at t = 4
U_mean = 4.0 * Um / 9.0   # = 1.0

if NONLINEAR not in ("picard", "semi_implicit"):
    raise ValueError(f"Unknown NONLINEAR '{NONLINEAR}'")
if OUTLET not in ("do_nothing", "pressure"):
    raise ValueError(f"Unknown OUTLET '{OUTLET}'")
if LINEAR_SOLVER not in ("mumps", "gmres"):
    raise ValueError(f"Unknown LINEAR_SOLVER '{LINEAR_SOLVER}'")

maxiter_eff = 1 if NONLINEAR == "semi_implicit" else maxiter
extrapolate = EXTRAPOLATE or NONLINEAR == "semi_implicit"

# =============================================================================
# FUNCTION SPACES
# =============================================================================
Pu = element("Lagrange", mesh.basix_cell(), DEG_U, shape=(mesh.geometry.dim,))
Pp = element("Lagrange", mesh.basix_cell(), DEG_P)
W = functionspace(mesh, mixed_element([Pu, Pp]))
V, map_u = W.sub(0).collapse()
Q, map_p = W.sub(1).collapse()

n_dofs = W.dofmap.index_map.size_global * W.dofmap.index_map_bs
if comm.rank == 0:
    print(f"Elements: {ELEMENT} (velocity degree {DEG_U}, pressure degree {DEG_P}), "
          f"quadrature degree {QUAD_DEG}, MESH_FACTOR {MESH_FACTOR}")
    print(f"Output folder: {out_dir}")
    print(f"Outlet: {OUTLET}   Nonlinear: {NONLINEAR}   Linear solver: {LINEAR_SOLVER}")
    print(f"VMS constants: C1={C1:g} C2={C2:g} C3={C3:g} C4={C4:g}   dt={dt:g}")
    print(f"Run label: {RUN_LABEL}")
    print(f"Degrees of freedom: {n_dofs}   Final time: {T}")

# Run description for comparisons (comparar.py); updated at the end of the run.
run_info = {
    "label": RUN_LABEL,
    "element": ELEMENT,
    "mesh_factor": MESH_FACTOR,
    "mesh_type": MESH_TYPE,
    "cells": int(mesh.topology.index_map(mesh.topology.dim).size_global),
    "dofs": int(n_dofs),
    "C1": C1, "C2": C2, "C3": C3, "C4": C4,
    "dt": dt,
    "T": T,
    "nonlinear": NONLINEAR,
    "outlet": OUTLET,
    "linear_solver": LINEAR_SOLVER,
    "mpi_processes": comm.size,
    "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
    "status": "running",
}


def write_run_info():
    if comm.rank == 0:
        with open(out_dir / "config.json", "w") as f:
            json.dump(run_info, f, indent=2)


write_run_info()

# =============================================================================
# BCs
# =============================================================================
t = 0.0

class InletVelocity:
    def __init__(self, t0: float):
        self.t = t0

    def __call__(self, x):
        values = np.zeros((gdim, x.shape[1]), dtype=PETSc.ScalarType)
        values[0] = (
            16.0 * Um * np.sin(self.t * np.pi / 8.0)
            * x[1] * x[2] * (H - x[1]) * (H - x[2]) / H**4
        )
        return values

inlet_velocity = InletVelocity(t)

u_inlet = Function(V)
u_inlet.interpolate(inlet_velocity)
u_inlet.x.scatter_forward()

u_zero = Function(V)
u_zero.x.array[:] = 0.0
u_zero.x.scatter_forward()

dofs_in = locate_dofs_topological((W.sub(0), V), fdim, ft.find(inlet_marker))
bc_in = dirichletbc(u_inlet, dofs_in, W.sub(0))

dofs_walls = locate_dofs_topological((W.sub(0), V), fdim, ft.find(wall_marker))
bc_walls = dirichletbc(u_zero, dofs_walls, W.sub(0))

dofs_obs = locate_dofs_topological((W.sub(0), V), fdim, ft.find(obstacle_marker))
bc_obs = dirichletbc(u_zero, dofs_obs, W.sub(0))

if OUTLET == "pressure":
    p_outlet = Function(Q)
    p_outlet.x.array[:] = 0.0
    p_outlet.x.scatter_forward()
    dofs_out = locate_dofs_topological((W.sub(1), Q), fdim, ft.find(outlet_marker))
    bc_pout = dirichletbc(p_outlet, dofs_out, W.sub(1))
    # Inlet listed last so the inlet profile wins on the inlet/wall edges
    bcs = [bc_walls, bc_obs, bc_pout, bc_in]
else:
    # Do-nothing outlet: no condition on the outlet at all
    bcs = [bc_walls, bc_obs, bc_in]

# =============================================================================
# VARIATIONAL FORM: GALERKIN + QUASI-STATIC VMS
# =============================================================================
dx = ufl.Measure("dx", domain=mesh, metadata={"quadrature_degree": QUAD_DEG})

w = ufl.TrialFunction(W)
u, p = ufl.split(w)

w_test = ufl.TestFunction(W)
v, q = ufl.split(w_test)

w_old = Function(W)
w_oold = Function(W)
w_ooold = Function(W)
w_k = Function(W)
w_new = Function(W)

for f in (w_old, w_oold, w_ooold, w_k, w_new):
    f.x.array[:] = 0.0
    f.x.scatter_forward()

u_old, _ = ufl.split(w_old)
u_oold, _ = ufl.split(w_oold)
u_ooold, _ = ufl.split(w_ooold)
u_k, _ = ufl.split(w_k)
u_new, p_new = ufl.split(w_new)

# BDF2-opt (0.48 BDF3 + 0.52 BDF2), as in the Galerkin code
theta = [
    0.48 * 11 / 6 + 0.52 * 3 / 2,
    0.48 * -3     + 0.52 * -2,
    0.48 * 3 / 2  + 0.52 * 1 / 2,
    0.48 * -1 / 3
]


def ddt(u_now):
    """Discrete time derivative rho du/dt (BDF2-opt, known history)."""
    return (rho / dt) * (theta[0] * u_now + theta[1] * u_old
                         + theta[2] * u_oold + theta[3] * u_ooold)


def stabilization_parameters(u_adv):
    """tau1 (momentum) and tau2 (continuity), evaluated at quadrature points."""
    h = abs(ufl.JacobianDeterminant(mesh)) ** (1.0 / gdim)   # local cell size
    h_v = h / DEG_U**2           # length for the viscous term
    h_c = h / DEG_U              # length for the convective term
    normu = ufl.sqrt(ufl.dot(u_adv, u_adv))

    freq = C1 * mu / h_v**2 + C2 * rho * normu / h_c + C4 * rho / dt
    tau1 = ufl.conditional(ufl.lt(freq, 1e-4), 1.0e12, 1.0 / freq)
    tau2 = C3 * h_v**2 / tau1
    return tau1, tau2


tau1, tau2 = stabilization_parameters(u_k)


def galerkin_integrand(u_, p_, v_, q_, dudt_, pressure_by_parts):
    """Galerkin terms. pressure_by_parts=True: -p div v (do-nothing outlet);
    False: grad p . v (needs p = 0 on the outlet)."""
    if pressure_by_parts:
        pressure_term = -p_ * ufl.div(v_)
    else:
        pressure_term = ufl.inner(ufl.grad(p_), v_)
    return (
        ufl.inner(dudt_, v_)
        + mu * ufl.inner(ufl.grad(u_), ufl.grad(v_))
        + rho * ufl.inner(ufl.dot(ufl.grad(u_), u_k), v_)
        + pressure_term
        + ufl.div(u_) * q_
    )


def vms_integrand(u_, p_, v_, q_, dudt_, visc):
    """Quasi-static VMS terms: tau1 (R_m, -L*(v, q)) + tau2 (div u, div v)."""
    R_m = dudt_ + rho * ufl.dot(ufl.grad(u_), u_k) + ufl.grad(p_)
    Ls_m = rho * ufl.dot(ufl.grad(v_), u_k) + ufl.grad(q_)
    if visc:
        R_m = R_m - mu * ufl.div(ufl.grad(u_))
        Ls_m = Ls_m + mu * ufl.div(ufl.grad(v_))
    return tau1 * ufl.inner(R_m, Ls_m) + tau2 * ufl.div(u_) * ufl.div(v_)


def build_system_forms(visc):
    F = (galerkin_integrand(u, p, v, q, ddt(u), OUTLET == "do_nothing")
         + vms_integrand(u, p, v, q, ddt(u), visc)) * dx
    return form(ufl.lhs(F)), form(ufl.rhs(F))


if comm.rank == 0:
    print("Compiling forms (the first run can take a few minutes; later runs "
          "reuse the compiled code)...", flush=True)
t_compile = time.perf_counter()

try:
    a_form, L_form = build_system_forms(VISC_RESIDUAL)
except Exception as e:
    if not VISC_RESIDUAL:
        raise
    if comm.rank == 0:
        print(f"    Could not compile mu*lap(u) on these cells ({type(e).__name__}); "
              f"continuing with VISC_RESIDUAL = False.", flush=True)
    VISC_RESIDUAL = False
    a_form, L_form = build_system_forms(False)
if comm.rank == 0:
    print(f"    VMS viscous residual term: {'on' if VISC_RESIDUAL else 'off'}", flush=True)

err_form = form(ufl.inner(u_new - u_k, u_new - u_k) * dx)

A = create_matrix(a_form)
b = create_vector(extract_function_spaces(L_form))

# =============================================================================
# LINEAR SOLVER
# =============================================================================
# PETSc command-line options still override these settings.
ksp = PETSc.KSP().create(mesh.comm)
ksp.setOperators(A)
pc = ksp.getPC()
if LINEAR_SOLVER == "mumps":
    ksp.setType("preonly")
    pc.setType("lu")
    pc.setFactorSolverType("mumps")
else:
    ksp.setType("gmres")
    ksp.setGMRESRestart(GMRES_RESTART)
    ksp.setTolerances(rtol=GMRES_RTOL, max_it=GMRES_MAXIT)
    ksp.setInitialGuessNonzero(True)
    pc.setType("bjacobi")
    opts = PETSc.Options()
    opts["sub_pc_type"] = "ilu"
ksp.setFromOptions()

# MUMPS solver used when GMRES fails (created only if needed)
_ksp_lu = None


def lu_solver():
    global _ksp_lu
    if _ksp_lu is None:
        _ksp_lu = PETSc.KSP().create(mesh.comm)
        _ksp_lu.setOptionsPrefix("lu_")
        _ksp_lu.setOperators(A)
        _ksp_lu.setType("preonly")
        _ksp_lu.getPC().setType("lu")
        _ksp_lu.getPC().setFactorSolverType("mumps")
        _ksp_lu.setFromOptions()
    return _ksp_lu


switched_to_lu = False      # True once GMRES has failed MAX_FALLBACKS times in a row
consecutive_fallbacks = 0
total_fallbacks = 0

# =============================================================================
# PARAVIEW OUTPUT
# =============================================================================
deg_geo = mesh.geometry.cmap.degree

Vout = functionspace(mesh, element("Lagrange", mesh.basix_cell(), deg_geo, shape=(mesh.geometry.dim,)))
Qout = functionspace(mesh, element("Lagrange", mesh.basix_cell(), deg_geo))

u_vis = Function(V)     # velocity in the solver space
p_vis = Function(Q)     # pressure in the solver space

u_out = Function(Vout)
u_out.name = "velocity"

p_out = Function(Qout)
p_out.name = "pressure"

xdmf_path = out_dir / "results.xdmf"
xdmf = XDMFFile(mesh.comm, str(xdmf_path), "w")
xdmf.write_mesh(mesh)

# Fields/snapshots every 0.05 s (dt = 0.01: every 5 steps -> 161 snapshots).
# C_D, C_L and delta_p are computed every step.
save_every = max(1, round(0.05 / dt))

def extract_state():
    """Copy u, p from the mixed solution w_old into the collapsed spaces."""
    u_vis.x.array[:] = w_old.x.array[map_u]
    p_vis.x.array[:] = w_old.x.array[map_p]
    u_vis.x.scatter_forward()
    p_vis.x.scatter_forward()

def save_solution_snapshot(t_write: float):
    extract_state()

    # Interpolate to visualization spaces (degree = geometry degree) for ParaView
    u_out.interpolate(u_vis)
    u_out.x.scatter_forward()

    p_out.interpolate(p_vis)
    p_out.x.scatter_forward()

    # ParaView (XDMF/H5)
    xdmf.write_function(u_out, t_write)
    xdmf.write_function(p_out, t_write)

    # ROM/POD (ADIOS BP4): stored in the solver spaces (degrees DEG_U / DEG_P)
    adios4dolfinx.write_function(str(bp_path), u_vis, time=float(t_write), name="u", engine="BP4")
    adios4dolfinx.write_function(str(bp_path), p_vis, time=float(t_write), name="p", engine="BP4")

# =============================================================================
# DRAG/LIFT COEFFICIENTS (CD/CL) AND PRESSURE DIFFERENCE
# =============================================================================
coef = 2.0 / (rho * U_mean**2 * D * H)

# Surface integral over the cylinder
n = -ufl.FacetNormal(mesh)  # normal on the cylinder, pointing into the fluid
ds_obs = ufl.Measure("ds", domain=mesh, subdomain_data=ft, subdomain_id=obstacle_marker)

# Force on the cylinder: F = int_S (mu grad(u) n - p n) dS
traction = mu * ufl.dot(ufl.grad(u_vis), n) - p_vis * n
CD_f = form(coef * traction[0] * ds_obs)   # drag: x direction
CL_f = form(coef * traction[1] * ds_obs)   # lift: y direction

if comm.rank == 0:
    print(f"Forms ready ({time.perf_counter() - t_compile:.1f} s)", flush=True)

# Pressure probes in front of / behind the cylinder at mid-height
probe_points = np.array([[c_x - r, c_y, 0.205],
                         [c_x + r, c_y, 0.205]], dtype=np.float64)
bb_tree = geometry.bb_tree(mesh, tdim)
candidates = geometry.compute_collisions_points(bb_tree, probe_points)
colliding = geometry.compute_colliding_cells(mesh, candidates, probe_points)
probe_cells = []
for i in range(len(probe_points)):
    links = colliding.links(i)
    probe_cells.append(int(links[0]) if len(links) > 0 else -1)

def probe_pressure():
    """Evaluate p at the probe points; works in parallel."""
    local = np.full(len(probe_points), np.nan)
    for i, cell in enumerate(probe_cells):
        if cell >= 0:
            local[i] = p_vis.eval(probe_points[i:i + 1], [cell])[0]
    gathered = comm.allgather(local)
    values = []
    for i in range(len(probe_points)):
        found = [g[i] for g in gathered if np.isfinite(g[i])]
        values.append(found[0] if found else np.nan)
    return values

t_hist, CD_hist, CL_hist, dp_hist = [], [], [], []

def save_coefficients(t_write: float):
    """Store C_D, C_L and delta_p from the saved state w_old (rank 0 keeps the series)."""
    extract_state()

    CD = comm.allreduce(float(assemble_scalar(CD_f)), op=MPI.SUM)
    CL = comm.allreduce(float(assemble_scalar(CL_f)), op=MPI.SUM)
    p_front, p_back = probe_pressure()
    dp = p_front - p_back

    if comm.rank == 0:
        t_hist.append(float(t_write))
        CD_hist.append(float(CD))
        CL_hist.append(float(CL))
        dp_hist.append(float(dp))
        print(f"    CD={CD:.6f}  CL={CL:.6f}  dp={dp:.6f}")


def write_coefficients_file():
    """Write coefficients.txt (t, C_D, C_L, delta_p) with the series so far."""
    if comm.rank == 0 and len(t_hist) > 0:
        np.savetxt(out_dir / "coefficients.txt",
                   np.column_stack([t_hist, CD_hist, CL_hist, dp_hist]),
                   header="t  C_D  C_L  delta_p")

# =============================================================================
# TIME LOOP
# =============================================================================
t = 0.0
step = 0

save_solution_snapshot(t)
save_coefficients(t)

t_run = time.perf_counter()

# Count steps instead of adding dt (adding dt 800 times ends just below T and
# used to run one extra step to T + dt).
n_steps = int(round(T / dt))
BLOWUP_FACTOR = 20.0    # stop if |u| or |p| exceeds BLOWUP_FACTOR * Um
blew_up = False

while step < n_steps:
    step += 1
    t_new = step * dt
    t_step = time.perf_counter()

    # Inflow at the new time level (the solve computes the solution at t_new)
    inlet_velocity.t = t_new
    u_inlet.interpolate(inlet_velocity)
    u_inlet.x.scatter_forward()

    # Initial guess = velocity used in the convection and in tau
    if extrapolate and step > 1:
        w_k.x.array[:] = 2.0 * w_old.x.array - w_oold.x.array
    else:
        w_k.x.array[:] = w_old.x.array
    w_k.x.scatter_forward()

    it = 0
    err = np.inf
    lin_its = []
    while True:
        it += 1

        A.zeroEntries()
        assemble_matrix(A, a_form, bcs=bcs)
        A.assemble()

        with b.localForm() as loc:
            loc.set(0.0)
        assemble_vector(b, L_form)
        apply_lifting(b, [a_form], [bcs])
        b.ghostUpdate(addv=PETSc.InsertMode.ADD_VALUES, mode=PETSc.ScatterMode.REVERSE)
        set_bc(b, bcs)

        if LINEAR_SOLVER == "mumps":
            ksp.solve(b, w_new.x.petsc_vec)
            reason = ksp.getConvergedReason()
            if reason < 0 and comm.rank == 0:
                print(f"    WARNING: MUMPS failed at time={t_new:.4f} (reason {reason}).")
        elif switched_to_lu:
            lu_solver().solve(b, w_new.x.petsc_vec)
            lin_its.append("LU")
        else:
            w_new.x.array[:] = w_k.x.array    # initial guess for GMRES
            ksp.solve(b, w_new.x.petsc_vec)
            reason = ksp.getConvergedReason()
            if reason >= 0:
                lin_its.append(ksp.getIterationNumber())
                consecutive_fallbacks = 0
            else:
                # GMRES failed: redo this solve with MUMPS
                consecutive_fallbacks += 1
                total_fallbacks += 1
                lin_its.append(f"{ksp.getIterationNumber()}->LU")
                lu_solver().solve(b, w_new.x.petsc_vec)
                if consecutive_fallbacks >= MAX_FALLBACKS:
                    switched_to_lu = True
                    if comm.rank == 0:
                        print(f"    GMRES failed {MAX_FALLBACKS} times in a row: "
                              f"using MUMPS for the rest of the run.")
        w_new.x.scatter_forward()

        if not np.isfinite(w_new.x.array).all():
            if comm.rank == 0:
                print(f"    >>> NaN/Inf in w_new at time={t_new:.6f}, it={it}. Stop.")
            err = np.nan
            break

        err2 = comm.allreduce(float(assemble_scalar(err_form)), op=MPI.SUM)
        err = np.sqrt(err2) if np.isfinite(err2) else np.nan

        if not np.isfinite(err) or err <= tol or it >= maxiter_eff:
            break

        # Next Picard iterate (w_k keeps the velocity of the last solve on exit)
        w_k.x.array[:] = alpha * w_new.x.array + (1.0 - alpha) * w_k.x.array
        w_k.x.scatter_forward()

    if not np.isfinite(err):
        if comm.rank == 0:
            print(f"time={t_new:.4f}: solver diverged (NaN/Inf). Stopping.")
        blew_up = True
        break

    # Blow-up check: an unstable run can grow without ever producing NaN
    wmax = comm.allreduce(float(np.max(np.abs(w_new.x.array), initial=0.0)), op=MPI.MAX)
    if wmax > BLOWUP_FACTOR * Um:
        if comm.rank == 0:
            print(f"time={t_new:.4f}: max |u|,|p| = {wmax:.3g} > {BLOWUP_FACTOR:g} Um: "
                  f"the solution is blowing up. Stopping.", flush=True)
        blew_up = True
        break

    if comm.rank == 0:
        msg = f"time={t_new:.4f}: it={it}, err={err:.3e}"
        if LINEAR_SOLVER == "gmres":
            msg += f", gmres_its={lin_its}"
        if NONLINEAR == "picard" and err > tol:
            msg += "  (Picard reached maxiter)"
        msg += f"  [{time.perf_counter() - t_step:.2f} s]"
        print(msg, flush=True)

    w_ooold.x.array[:] = w_oold.x.array
    w_oold.x.array[:] = w_old.x.array
    w_old.x.array[:] = w_new.x.array
    for f in (w_ooold, w_oold, w_old):
        f.x.scatter_forward()

    t = t_new

    save_coefficients(t)
    if step % save_every == 0 or step == n_steps:
        save_solution_snapshot(t)
        write_coefficients_file()   # partial series, in case the run stops early

xdmf.close()

run_info["status"] = ("diverged" if blew_up else
                      "completed" if step == n_steps else "stopped")
run_info["t_final"] = float(t)
run_info["steps"] = int(step)
run_info["time_loop_s"] = round(time.perf_counter() - t_run, 1)
run_info["visc_residual"] = bool(VISC_RESIDUAL)
write_run_info()

if comm.rank == 0:
    print(f"\nTime loop: {time.perf_counter() - t_run:.1f} s for {step} steps")
    if LINEAR_SOLVER == "gmres":
        print(f"GMRES fell back to MUMPS in {total_fallbacks} solves"
              + (" (switched to MUMPS for good)" if switched_to_lu else ""))

# =============================================================================
# SAVE PLOTS + PRINT MAX VALUES
# =============================================================================

if comm.rank == 0:
    if len(t_hist) > 0:
        t_arr = np.asarray(t_hist, dtype=float)
        CD_arr = np.asarray(CD_hist, dtype=float)
        CL_arr = np.asarray(CL_hist, dtype=float)
        dp_arr = np.asarray(dp_hist, dtype=float)

        write_coefficients_file()

        # Optional FeatFlow reference (BenchValues: Time, Drag, Lift, ZForce)
        ref_path = Path(__file__).resolve().parent / "featflow_benchvalues.txt"
        ref = None
        if ref_path.exists():
            try:
                ref = np.loadtxt(ref_path, skiprows=1, usecols=(0, 1, 2))
            except Exception as e:
                print(f"Could not read {ref_path.name}: {e}")

        config = f"VMS {RUN_LABEL}"
        for data, col, label, fname in [(CD_arr, 1, "C_D", "CD_vs_t.png"),
                                        (CL_arr, 2, "C_L", "CL_vs_t.png")]:
            plt.figure()
            plt.plot(t_arr, data, label=config)
            if ref is not None:
                plt.plot(ref[:, 0], ref[:, col], "--", label="FeatFlow (finest level)")
                plt.legend()
            plt.xlabel("t")
            plt.ylabel(label)
            plt.title(f"{label} vs time (DFG 3D-3Z)")
            plt.grid(True)
            plt.tight_layout()
            plt.savefig(out_dir / fname, dpi=200)
            plt.close()

        plt.figure()
        plt.plot(t_arr, dp_arr)
        plt.xlabel("t")
        plt.ylabel("delta p")
        plt.title(f"delta p vs time (DFG 3D-3Z, {config})")
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(out_dir / "dp_vs_t.png", dpi=200)
        plt.close()

        print("\nSaved plots and coefficients.txt in", out_dir)

        def extremes(tt, cd, cl):
            i_d, i_lp, i_lm = int(np.argmax(cd)), int(np.argmax(cl)), int(np.argmin(cl))
            return [(cd[i_d], tt[i_d]), (cl[i_lp], tt[i_lp]), (cl[i_lm], tt[i_lm])]

        names = ["max C_D", "max C_L", "min C_L"]
        mine = extremes(t_arr, CD_arr, CL_arr)
        if ref is None:
            print()
            for name, (val, tv) in zip(names, mine):
                print(f"{name} = {val:.6e} at t = {tv:.4f}")
            print("FeatFlow, finest level: max C_D = 3.2978, max C_L = 0.0028, "
                  "min C_L = -0.010999")
        else:
            theirs = extremes(ref[:, 0], ref[:, 1], ref[:, 2])
            print(f"\n{'':8s} {'this run':>22s} {'FeatFlow':>22s} {'error':>8s}")
            for name, (v, tv), (vr, tr) in zip(names, mine, theirs):
                print(f"{name:8s} {v:12.5e} (t={tv:5.2f}) {vr:12.5e} (t={tr:5.2f}) "
                      f"{100.0 * (v - vr) / abs(vr):+7.1f}%")
            mask = t_arr <= ref[-1, 0]
            for col, label, data in [(1, "C_D", CD_arr), (2, "C_L", CL_arr)]:
                r_i = np.interp(t_arr[mask], ref[:, 0], ref[:, col])
                rel = np.linalg.norm(data[mask] - r_i) / np.linalg.norm(r_i)
                print(f"relative L2 error of {label} over [0, {t_arr[mask][-1]:.2f}]: "
                      f"{100.0 * rel:.2f}%")
        print(f"\ndelta p at t = {t_arr[-1]:.3f}: {dp_arr[-1]:.6e}")

    print("\nParaView output:")
    print(f"  - Open: {xdmf_path}")
    print("  - (ParaView loads the .h5 automatically)")
    print("\nROM/POD output (ADIOS BP4):")
    print(f"  - Use: {bp_path}  (this is a folder)")
    print(f"  - basis_3d.py settings: DEG_U = {DEG_U}, DEG_P = {DEG_P}")