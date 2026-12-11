# PRUEBA colinaD_mallaFina
# Colina D: malla fina (87,906 celdas, dx 0.17H, 14 celdas en la envergadura), dt = 0.004.
# Copia de hill3_ercoftac_vms.py con estos valores fijos (ver RUN SETTINGS).
# Necesita la carpeta ercoftac_case69/ al lado. Correr con: sbatch colinaD_mallaFina.sh
"""
RUSHIL hill H3 (ERCOFTAC Classic Collection case 69 / AC 5-05) with VMS.

Flow of a rough-wall atmospheric boundary layer over the steepest RUSHIL hill
(H3), set up to match the EPA wind-tunnel experiment (Khurshudyan et al. 1981)
and the ERCOFTAC best-practice advice for this case.

Experiment (ERCOFTAC case 69)
    hill        H = 117 mm, half-length a = 3H (hill "H3", flow separates in the lee)
                Khurshudyan parametric shape (same formula as rushil_h8_hill_3d.py)
    inflow      log law, u* = 0.178 m/s, z0 = 0.157 mm, free stream U0 = 4 m/s
                (boundary layer about 1 m deep), Re_H = U0 H / nu ~ 3e4
    data        smoothed profiles (Trombetti et al. 1991) of U, flow angle phi,
                u', w' (rms) and -uw from z0 to 0.8 m above the local surface,
                at 16 stations x/a = -2 ... 15 (epah301s.dat ... epah316s.dat),
                and the no-hill reference profile (epanhils.dat).
                Put these files in a folder "ercoftac_case69" next to this
                script (or next to the script itself). Without them the code
                still runs, with textbook inflow turbulence and no comparison.

Setup here
    domain      x in [-20H, 55H] (the last station is x = 15a = 45H), spanwise
                width 3H ("refined") or 6H (other meshes), top at 13.7H (height
                where the tunnel's free stream was set). ERCOFTAC: >= 20H
                upstream, >= 20H past the separation region, top >= 10H.
    mesh        structured, terrain-following hexahedra (Q1), finest at the hill
                and near the ground, built in code (no Gmsh needed)
    ground+hill rough-wall law: tangential stress tau_w = rho C_f |u_t| u_t with
                C_f = (kappa / ln(z_ref / z0))^2, no penetration imposed weakly
    inlet       log-law mean profile (= the measured no-hill profile up to
                0.8 m) + synthetic turbulence (Synthetic Eddy Method, Jarrin et
                al. 2006) with the measured no-hill u', w' and -uw (v' is not
                measured: v' = 0.76 u', the neutral-ABL ratio 1.9/2.5), faded to
                0 between 0.8 m and the BL top (1 m). Eddy size kappa*z, limited
                to what the mesh can carry. SYNTHETIC_TURBULENCE = False gives a
                steady log-law inlet.
    top         u_x = U0, u_y = 0, vertical flow allowed (lets the BL grow)
    sides       slip (u_y = 0)
    outlet      do-nothing with backflow stabilization
    VMS         quasi-static ASGS (as in the cylinder code), Q1/Q1, BDF2,
                semi-implicit (one linear solve per step, u_k = 2u^n - u^(n-1)).
                tau uses the element metric tensor G = J^-T J^-1, so it works on
                the stretched cells near the wall; on a cube of side h it is
                exactly the cylinder code's tau (C1 mu/h^2 + C2 rho|u|/h)^-1.
    solver      GMRES preconditioned by an LU factorization (MUMPS) that is
                reused for REFACTOR_EVERY steps (the matrix changes slowly), so
                the expensive factorization is done only now and then.

Outputs (folder hill3_<mesh>_T<T>/, e.g. hill3_coarse_T10/)
    profiles/profile_xa_+0.50.txt ...  time-averaged U, W and resolved stresses
        at each station (spanwise averaged), plus the log law and the speed-up
    compare/compare_xa_+0.50.txt ...   simulation next to the experiment at the
        experiment's heights (U, phi, u', w', -uw)
    surface.txt     mean tangential velocity just above the ground (separation)
    summary.txt     summit speed-up, separation/reattachment and the error in U
                    at each station, simulation vs experiment
    fields.xdmf     u, p every FIELDS_EVERY seconds (ParaView); mean.xdmf at the end
    inlet_check.txt  stresses produced at the inlet vs the target (SEM check)
    profiles.png, stresses.png, surface.png   (if matplotlib is installed;
                    experiment as dots)

Run (settings at the top of RUN SETTINGS, or on the command line):
    mpirun -n 4 python3 hill3_ercoftac_vms.py            refined mesh, 10 s
    python3 hill3_ercoftac_vms.py --T 0.2 --avg 0.1      short test (timing)
    python3 hill3_ercoftac_vms.py --mesh coarse          the first, coarse mesh
    mpirun -n 16 python3 hill3_ercoftac_vms.py --mesh medium   (cluster node)
Profiles, summary and plots are rewritten every STATS_EVERY seconds of averaging,
so a long run can be checked (or stopped) part way through.
"""

import argparse
import os
import time
from pathlib import Path

import numpy as np
import ufl
from mpi4py import MPI
from petsc4py import PETSc
from basix.ufl import element, mixed_element
from dolfinx import geometry
from dolfinx.fem import (
    Constant,
    Function,
    functionspace,
    form,
    locate_dofs_topological,
    dirichletbc,
    extract_function_spaces,
)
from dolfinx.fem.petsc import (
    assemble_matrix,
    assemble_vector,
    apply_lifting,
    set_bc,
    create_matrix,
    create_vector,
)
from dolfinx.io import XDMFFile
from dolfinx.mesh import CellType, create_box, locate_entities_boundary, meshtags

comm = MPI.COMM_WORLD


def say(*args):
    if comm.rank == 0:
        print(*args, flush=True)


# =============================================================================
# RUN SETTINGS (edit here, or override on the command line)
# =============================================================================
MESH = "fina"         # "coarse" (quick check), "refined" (laptop/desktop, run
                      # with mpirun -n 4), "fina" (one cluster node, 16 cores),
                      # "medium", "fine" (cluster; ERCOFTAC-level resolution)
RUN_NAME = "colinaD_mallaFina"  # e.g. "colinaD_mallaFina": results go to res_<RUN_NAME>[_job<ID>]
T_END = 10.0          # final time (s). The flow crosses the domain in ~2.5 s.
T_AVG = 2.0           # averaging starts here (s), after the start-up transient
DT = None             # time step (s); None = the mesh's default
STATS_EVERY = 1.0     # rewrite profiles/summary/plots every this many s of averaging
FIELDS_EVERY = 0.5    # write u, p to fields.xdmf every this many s
SYNTHETIC_TURBULENCE = True   # turbulent inflow (SEM); False: steady log law

_parser = argparse.ArgumentParser(description="RUSHIL H3 hill (ERCOFTAC case 69) with VMS")
_parser.add_argument("--mesh", choices=("coarse", "refined", "fina", "medium", "fine"),
                     default=MESH)
_parser.add_argument("--T", type=float, default=T_END, help="final time (s)")
_parser.add_argument("--avg", type=float, default=T_AVG, help="start of the averaging (s)")
_parser.add_argument("--dt", type=float, default=DT, help="time step (s)")
_parser.add_argument("--no-sem", action="store_true", help="steady log-law inlet")
_args = _parser.parse_args()
MESH, T_END, T_AVG, DT = _args.mesh, _args.T, _args.avg, _args.dt
if _args.no_sem:
    SYNTHETIC_TURBULENCE = False

# =============================================================================
# EXPERIMENT (ERCOFTAC case 69, RUSHIL, hill H3)
# =============================================================================
H = 0.117             # hill height (m)
A = 3.0 * H           # half-length (m): H3 hill
U0 = 4.0              # free-stream velocity (m/s)
U_STAR = 0.178        # friction velocity (m/s)
KAPPA = 0.4
Z0 = 0.157e-3         # roughness length (m)
RHO = 1.225           # air density (kg/m^3)
MU = 1.837e-5         # air dynamic viscosity (Pa s) -> nu = 1.5e-5 m^2/s

# =============================================================================
# DOMAIN
# =============================================================================
X_MIN, X_MAX = -20.0 * H, 55.0 * H
SPAN = 6.0 * H
Z_TOP = 13.7 * H

# =============================================================================
# MESH AND TIME
# =============================================================================
# Spacing: DX_MIN in CORE (hill + recirculation), growing by factor RX per cell
# up to DX_MAX; vertically DZ1 at the ground growing by RZ up to DZ_MAX.
CORE = (-1.5 * A, 3.0 * A)
# With synthetic turbulence the cells between the inlet and the hill are kept at
# DX_UP or smaller, so the incoming eddies are not damped by a coarse mesh.
#   coarse:      6,424 cells,    34,040 unknowns   span 6H, 4 cells across (1.5H)
#   refined:    35,960 cells,   164,736 unknowns   span 3H, 10 cells across (0.3H),
#               dx 0.25H at the hill, first cell 3.5 mm (laptop/desktop)
#   fina:       87,906 cells,   388,800 unknowns   span 3H, 14 cells across (0.21H),
#               dx 0.17H at the hill, first cell 2.7 mm (one cluster node)
#   medium:     61,716 cells,   276,640 unknowns   span 6H (one cluster node)
#   fine:      516,750 cells, 2,176,944 unknowns   (cluster; ERCOFTAC: smallest cells
#              ~0.1H x 0.01H at the summit, growth < 1.1)
# The experiment is a 2D ridge (uniform across the span); the "refined" mesh uses
# a narrower span (3H) so the cells across it can be 5x smaller for the same cost.
PRESETS = {
    "coarse": dict(DX_MIN=0.4 * H, DX_MAX=3.0 * H, RX=1.15, DX_UP=1.2 * H,
                   DZ1=0.05 * H, DZ_MAX=1.5 * H, RZ=1.20, NY=4, DT=0.01),
    "refined": dict(DX_MIN=0.25 * H, DX_MAX=2.0 * H, RX=1.12, DX_UP=0.6 * H,
                    DZ1=0.03 * H, DZ_MAX=1.0 * H, RZ=1.15, NY=10, DT=0.005,
                    SPAN=3.0 * H),
    "fina": dict(DX_MIN=0.17 * H, DX_MAX=1.5 * H, RX=1.10, DX_UP=0.45 * H,
                 DZ1=0.022 * H, DZ_MAX=0.8 * H, RZ=1.12, NY=14, DT=0.004,
                 SPAN=3.0 * H),
    "medium": dict(DX_MIN=0.2 * H, DX_MAX=2.0 * H, RX=1.10, DX_UP=0.5 * H,
                   DZ1=0.025 * H, DZ_MAX=1.0 * H, RZ=1.12, NY=12, DT=0.005),
    "fine": dict(DX_MIN=0.1 * H, DX_MAX=1.0 * H, RX=1.08, DX_UP=0.25 * H,
                 DZ1=0.01 * H, DZ_MAX=0.5 * H, RZ=1.08, NY=30, DT=0.004),
}
_P = PRESETS[MESH]
DX_MIN, DX_MAX, RX, DX_UP = _P["DX_MIN"], _P["DX_MAX"], _P["RX"], _P["DX_UP"]
DZ1, DZ_MAX, RZ, NY = _P["DZ1"], _P["DZ_MAX"], _P["RZ"], _P["NY"]
SPAN = _P.get("SPAN", SPAN)
if DT is None:
    DT = _P["DT"]
if not (DT > 0 and T_END > 0):
    raise ValueError("--dt and --T must be positive")
N_STEPS = int(round(T_END / DT))
SAVE_EVERY = max(1, int(round(FIELDS_EVERY / DT)))

# =============================================================================
# VMS AND WALL LAW
# =============================================================================
C1, C2, C3, C4 = 4.0, 2.0, 1.0, 0.0   # same constants as the cylinder code
QUAD_DEG = 4

# Wall law: the wall-node velocity is taken as the log-law velocity at z_ref =
# half the first cell height (set below, after the mesh spacing is known).
C_PEN = 10.0          # no-penetration penalty beta = C_PEN rho U0

# Synthetic inflow turbulence (neutral rough-wall boundary layer)
BL_DEPTH = 1.0                       # boundary-layer depth (m), ERCOFTAC: ~1 m
STD_U, STD_V, STD_W = 2.5, 1.9, 1.25  # sigma_i / u* near the ground
EDDY_DENSITY = 2.0                   # eddies per sigma^3 (>= 1)
SEM_SEED = 2026                      # same on every MPI process

# Stations (x/a) for the profiles = the experiment's stations (file epah3NNs.dat)
EXP_STATIONS = [(1, -2.0), (2, -1.25), (3, -1.0), (4, -0.75), (5, -0.5), (6, -0.25),
                (7, 0.0), (8, 0.25), (9, 0.5), (10, 0.75), (11, 1.0), (12, 1.25),
                (13, 2.0), (14, 3.0), (15, 5.0), (16, 15.0)]
STATIONS_XA = [xa for _, xa in EXP_STATIONS]
Y_PROBES = np.linspace(-0.3 * SPAN, 0.3 * SPAN, 5)   # spanwise average

SCRIPT_DIR = Path(__file__).resolve().parent
OUT = SCRIPT_DIR / (f"res_{RUN_NAME}" if RUN_NAME else f"hill3_{MESH}_T{T_END:g}")
if os.environ.get("SLURM_JOB_ID"):
    OUT = OUT.with_name(OUT.name + f"_job{os.environ['SLURM_JOB_ID']}")
DATA_DIRS = [SCRIPT_DIR / "ercoftac_case69", SCRIPT_DIR]


def data_file(name):
    """Path of an ERCOFTAC data file, or None if it is not there."""
    for folder in DATA_DIRS:
        if (folder / name).is_file():
            return folder / name
    return None


def load_data(name):
    """Columns: ln z, z (m above the surface), U, phi (deg), u', w' (rms), -uw, ..."""
    path = data_file(name)
    return None if path is None else np.loadtxt(path, comments="#")


FLAT = load_data("epanhils.dat")      # no-hill reference profile


# =============================================================================
# HILL SHAPE AND GRADED NODE DISTRIBUTIONS
# =============================================================================
def hill_table(n=4001):
    """Khurshudyan parametric hill: x(xi), z(xi) for xi in [-a, a]."""
    nh = H / A
    m = nh + np.sqrt(nh**2 + 1.0)
    xi = np.linspace(-A, A, n)
    den = xi**2 + m**2 * (A**2 - xi**2)
    x = 0.5 * xi * (1.0 + A**2 / den)
    z = 0.5 * m * np.sqrt(np.maximum(A**2 - xi**2, 0.0)) * (1.0 - A**2 / den)
    return x, z


XH, ZH = hill_table()
assert np.all(np.diff(XH) > 0), "hill profile x(xi) must be increasing"


def z_hill(x):
    return np.interp(x, XH, ZH, left=0.0, right=0.0)


def graded(x0, x1, core0, core1, d_min, ratio, d_max, d_left=None, n_fine=20001):
    """Nodes on [x0, x1]: spacing d_min in [core0, core1], growing linearly with
    the distance (geometric growth by `ratio` per cell) up to d_max; left of
    core0 the spacing is at most d_left (if given)."""
    s = np.linspace(x0, x1, n_fine)
    dist = np.maximum(np.maximum(core0 - s, s - core1), 0.0)
    spacing = np.minimum(d_max, d_min + (ratio - 1.0) * dist)
    if d_left is not None:
        spacing = np.where(s < core0, np.minimum(spacing, d_left), spacing)
    inv = 1.0 / spacing
    F = np.concatenate([[0.0], np.cumsum(0.5 * (inv[1:] + inv[:-1]) * np.diff(s))])
    n = max(1, int(np.ceil(F[-1])))
    return np.interp(np.linspace(0.0, F[-1], n + 1), F, s)


X_NODES = graded(X_MIN, X_MAX, CORE[0], CORE[1], DX_MIN, RX, DX_MAX,
                 d_left=DX_UP if SYNTHETIC_TURBULENCE else None)
Z_NODES = graded(0.0, Z_TOP, 0.0, 0.0, DZ1, RZ, DZ_MAX)
ZG_NODES = z_hill(X_NODES)

Z_REF = 0.5 * (Z_NODES[1] - Z_NODES[0])   # must be > Z0
C_F = (KAPPA / np.log(Z_REF / Z0)) ** 2


def z_ground(x):
    """Discrete ground height (piecewise linear between mesh nodes)."""
    return np.interp(x, X_NODES, ZG_NODES)


def u_log(zp):
    """Inflow: log law at height zp above the ground (wall node = z_ref), capped at U0."""
    zp = np.maximum(zp, 0.0)
    return np.minimum((U_STAR / KAPPA) * np.log((zp + Z_REF) / Z0), U0)


def u_log_experiment(zp):
    """Flat-terrain reference profile of the experiment, u*/kappa ln(z/z0), capped."""
    return np.minimum((U_STAR / KAPPA) * np.log(np.maximum(zp, Z0) / Z0), U0)


def target_stresses(zp):
    """Target Reynolds stresses (uu, vv, ww, uw) of the incoming boundary layer.

    From the measured no-hill profile (epanhils.dat) if it is available: u', w',
    -uw interpolated in ln z, v' = (STD_V/STD_U) u', faded linearly to 0 between
    0.8 m (top of the data) and BL_DEPTH. Otherwise textbook neutral-ABL values
    decaying linearly to 0 at BL_DEPTH.
    """
    zp = np.asarray(zp, dtype=float)
    if FLAT is None:
        f = np.clip(1.0 - zp / BL_DEPTH, 0.0, 1.0)
        us2 = U_STAR**2
        return (STD_U**2 * us2 * f, STD_V**2 * us2 * f, STD_W**2 * us2 * f, -us2 * f)
    zf = FLAT[:, 1]
    lz = np.log(np.clip(zp, zf[0], zf[-1]))
    su = np.interp(lz, np.log(zf), FLAT[:, 4])
    sw = np.interp(lz, np.log(zf), FLAT[:, 5])
    muw = np.interp(lz, np.log(zf), FLAT[:, 6])
    fade = np.clip((BL_DEPTH - zp) / (BL_DEPTH - zf[-1]), 0.0, 1.0)
    return (su**2 * fade, (STD_V / STD_U * su) ** 2 * fade, sw**2 * fade, -muw * fade)


class SyntheticEddies:
    """Synthetic Eddy Method (Jarrin et al. 2006) on the inlet plane x = X_MIN.

    Eddies with tent-shaped velocity signatures (size sigma = kappa z, limited
    to [s_min, s_max]) are carried through a box around the inlet with the mean
    velocity at their height. Their sum has zero mean, unit variance and no
    correlation; the Lund (Cholesky) transform then gives the target stresses
    uu, vv, ww, uw. Eddy heights are drawn with density ~ 1/sigma^3, so there
    are about EDDY_DENSITY eddies per sigma^3 everywhere. Every MPI process uses
    the same random numbers, so all of them see the same eddies.
    """

    def __init__(self, s_min, s_max):
        self.rng = np.random.default_rng(SEM_SEED)
        self.s_min, self.s_max = s_min, s_max
        self.x0, self.x1 = X_MIN - s_max, X_MIN + s_max
        self.y0, self.y1 = -0.5 * SPAN - s_max, 0.5 * SPAN + s_max
        z = np.linspace(-s_min, BL_DEPTH + s_max, 4001)
        dens = 1.0 / self.sigma(z) ** 3
        cdf = np.concatenate([[0.0], np.cumsum(0.5 * (dens[1:] + dens[:-1]) * np.diff(z))])
        self.z_grid, self.cdf = z, cdf / cdf[-1]
        self.n = int(np.ceil(EDDY_DENSITY * (self.x1 - self.x0) * (self.y1 - self.y0) * cdf[-1]))
        self.amp = 1.0 / np.sqrt(EDDY_DENSITY)
        self.x = self.rng.uniform(self.x0, self.x1, self.n)
        self.y = np.empty(self.n)
        self.z = np.empty(self.n)
        self.s = np.empty(self.n)
        self.uc = np.empty(self.n)
        self.eps = np.empty((self.n, 3))
        self._new(np.arange(self.n))

    def sigma(self, z):
        return np.clip(KAPPA * np.maximum(z, 0.0), self.s_min, self.s_max)

    def _new(self, idx):
        """New random y, z, size, signs and convection velocity for eddies idx."""
        k = len(idx)
        self.y[idx] = self.rng.uniform(self.y0, self.y1, k)
        self.z[idx] = np.interp(self.rng.uniform(0.0, 1.0, k), self.cdf, self.z_grid)
        self.s[idx] = self.sigma(self.z[idx])
        self.uc[idx] = u_log(np.maximum(self.z[idx], 0.0))
        self.eps[idx] = self.rng.choice([-1.0, 1.0], size=(k, 3))

    def advance(self, dt):
        self.x += self.uc * dt
        out = np.where(self.x > self.x1)[0]
        if len(out) > 0:
            self.x[out] = self.x0 + (self.x[out] - self.x1)
            self._new(out)

    def fluctuations(self, pts, chunk=256):
        """Velocity fluctuations (N, 3) at points pts (N, 3) on the inlet."""
        def tent(r):
            return np.sqrt(1.5) * np.maximum(1.0 - np.abs(r), 0.0)

        e = np.zeros((len(pts), 3))
        for k0 in range(0, self.n, chunk):
            sl = slice(k0, k0 + chunk)
            s = self.s[sl][None, :]
            g = (tent((pts[:, 0:1] - self.x[sl][None, :]) / s)
                 * tent((pts[:, 1:2] - self.y[sl][None, :]) / s)
                 * tent((pts[:, 2:3] - self.z[sl][None, :]) / s))
            e += self.amp * (g @ self.eps[sl])
        uu, vv, ww, uw = target_stresses(pts[:, 2])
        a11 = np.sqrt(uu)
        a31 = np.where(a11 > 0.0, uw / np.maximum(a11, 1e-12), 0.0)
        a33 = np.sqrt(np.maximum(ww - a31**2, 0.0))
        a22 = np.sqrt(vv)
        return np.column_stack([a11 * e[:, 0], a22 * e[:, 1], a31 * e[:, 0] + a33 * e[:, 2]])


# =============================================================================
# MESH: unit box -> graded, terrain-following hexahedra
# =============================================================================
nx, nz = len(X_NODES) - 1, len(Z_NODES) - 1
mesh = create_box(
    comm,
    [np.array([0.0, -0.5 * SPAN, 0.0]), np.array([1.0, 0.5 * SPAN, 1.0])],
    [nx, NY, nz],
    CellType.hexahedron,
)
tdim, fdim = 3, 2
mesh.topology.create_connectivity(fdim, tdim)

# Boundary tags (on the reference box, before moving the nodes)
INLET, OUTLET, WALL, TOP, SIDES = 1, 2, 3, 4, 5
facet_sets = [
    (INLET, lambda x: np.isclose(x[0], 0.0)),
    (OUTLET, lambda x: np.isclose(x[0], 1.0)),
    (WALL, lambda x: np.isclose(x[2], 0.0)),
    (TOP, lambda x: np.isclose(x[2], 1.0)),
    (SIDES, lambda x: np.isclose(np.abs(x[1]), 0.5 * SPAN)),
]
indices, values = [], []
for marker, where in facet_sets:
    facets = locate_entities_boundary(mesh, fdim, where)
    indices.append(facets)
    values.append(np.full(len(facets), marker, dtype=np.int32))
indices = np.concatenate(indices)
values = np.concatenate(values)
order = np.argsort(indices)
ft = meshtags(mesh, fdim, indices[order], values[order])

# Move the nodes: x graded, z terrain-following and graded
X = mesh.geometry.x
x_phys = np.interp(X[:, 0], np.linspace(0.0, 1.0, nx + 1), X_NODES)
zeta = np.interp(X[:, 2], np.linspace(0.0, 1.0, nz + 1), Z_NODES)
zg = z_ground(x_phys)
X[:, 0] = x_phys
X[:, 2] = zg + zeta * (Z_TOP - zg) / Z_TOP

n_cells = mesh.topology.index_map(tdim).size_global

# =============================================================================
# FUNCTION SPACES AND BOUNDARY CONDITIONS
# =============================================================================
Pu = element("Lagrange", mesh.basix_cell(), 1, shape=(3,))
Pp = element("Lagrange", mesh.basix_cell(), 1)
W = functionspace(mesh, mixed_element([Pu, Pp]))
V, map_u = W.sub(0).collapse()
Q, map_p = W.sub(1).collapse()
n_dofs = W.dofmap.index_map.size_global * W.dofmap.index_map_bs


def inflow_field(x):
    return np.vstack([u_log(x[2] - z_ground(x[0])), np.zeros(x.shape[1]), np.zeros(x.shape[1])])


u_in = Function(V)
u_in.interpolate(inflow_field)
bc_in = dirichletbc(u_in, locate_dofs_topological((W.sub(0), V), fdim, ft.find(INLET)), W.sub(0))

# Inlet nodes (block indices of V) and their coordinates, for the synthetic eddies
inlet_nodes = locate_dofs_topological(V, fdim, ft.find(INLET))
inlet_xyz = V.tabulate_dof_coordinates()[inlet_nodes]
inlet_mean = u_in.x.array.reshape(-1, 3)[inlet_nodes].copy()
inlet_owned = inlet_nodes < V.dofmap.index_map.size_local
inlet_sum = np.zeros((len(inlet_nodes), 4))    # time sums of u'u', v'v', w'w', u'w'
inlet_time = 0.0
eddies = None
if SYNTHETIC_TURBULENCE:
    s_min = 2.0 * max(SPAN / NY, X_NODES[1] - X_NODES[0])   # about 2 cells
    eddies = SyntheticEddies(s_min=s_min, s_max=max(0.2 * BL_DEPTH, s_min))


def update_inlet(dt):
    """Move the eddies and set u_in = mean + fluctuation on the inlet nodes."""
    global inlet_time
    if eddies is None:
        return
    eddies.advance(dt)
    fl = eddies.fluctuations(inlet_xyz)
    vals = u_in.x.array.reshape(-1, 3)
    vals[inlet_nodes] = inlet_mean + fl
    u_in.x.scatter_forward()
    # running sums for the inlet check: u'u', v'v', w'w', u'w'
    inlet_sum[:, 0] += dt * fl[:, 0] ** 2
    inlet_sum[:, 1] += dt * fl[:, 1] ** 2
    inlet_sum[:, 2] += dt * fl[:, 2] ** 2
    inlet_sum[:, 3] += dt * fl[:, 0] * fl[:, 2]
    inlet_time += dt

Wx, Wy = W.sub(0).sub(0), W.sub(0).sub(1)
Vx, _ = Wx.collapse()
Vy, _ = Wy.collapse()
ux_top = Function(Vx)
ux_top.x.array[:] = U0
uy_zero = Function(Vy)
uy_zero.x.array[:] = 0.0
bc_top_x = dirichletbc(ux_top, locate_dofs_topological((Wx, Vx), fdim, ft.find(TOP)), Wx)
bc_top_y = dirichletbc(uy_zero, locate_dofs_topological((Wy, Vy), fdim, ft.find(TOP)), Wy)
bc_sides = dirichletbc(uy_zero, locate_dofs_topological((Wy, Vy), fdim, ft.find(SIDES)), Wy)
bcs = [bc_sides, bc_top_x, bc_top_y, bc_in]   # inlet last (wins on shared edges)

# =============================================================================
# VARIATIONAL FORM (quasi-static ASGS, semi-implicit, BDF2)
# =============================================================================
u, p = ufl.TrialFunctions(W)
v, q = ufl.TestFunctions(W)

u_n = Function(V)      # u^n
u_nm1 = Function(V)    # u^(n-1)
u_k = Function(V)      # convection / tau velocity
w_new = Function(W)

th0 = Constant(mesh, PETSc.ScalarType(1.0))
th1 = Constant(mesh, PETSc.ScalarType(-1.0))
th2 = Constant(mesh, PETSc.ScalarType(0.0))
dt_c = Constant(mesh, PETSc.ScalarType(DT))
rho = Constant(mesh, PETSc.ScalarType(RHO))
mu = Constant(mesh, PETSc.ScalarType(MU))

dx = ufl.Measure("dx", domain=mesh, metadata={"quadrature_degree": QUAD_DEG})
ds = ufl.Measure("ds", domain=mesh, subdomain_data=ft, metadata={"quadrature_degree": QUAD_DEG})
n = ufl.FacetNormal(mesh)

dudt = (rho / dt_c) * (th0 * u + th1 * u_n + th2 * u_nm1)
conv = rho * ufl.dot(ufl.grad(u), u_k)

# tau from the metric tensor G = J^-T J^-1 (reference cell [0,1]^3: a cube of
# side h gives G = I/h^2, tr G = 3/h^2, u.G.u = |u|^2/h^2)
K = ufl.JacobianInverse(mesh)
G = ufl.dot(K.T, K)
trG = ufl.tr(G)
freq = (C1 * mu * trG / 3.0
        + C2 * rho * ufl.sqrt(ufl.dot(u_k, ufl.dot(G, u_k)) + 1e-12)
        + C4 * rho / dt_c)
tau1 = 1.0 / freq
tau2 = C3 * (3.0 / trG) / tau1

F = (
    ufl.inner(dudt, v)
    + ufl.inner(conv, v)
    + 0.5 * rho * ufl.div(u_k) * ufl.inner(u, v)      # skew-symmetric convection
    + mu * ufl.inner(ufl.grad(u), ufl.grad(v))
    - p * ufl.div(v)
    + q * ufl.div(u)
) * dx

R_m = dudt + conv + ufl.grad(p)                       # Q1: lap(u) = 0 inside cells
L_adj = rho * ufl.dot(ufl.grad(v), u_k) + ufl.grad(q)
F += (tau1 * ufl.inner(R_m, L_adj) + tau2 * ufl.div(u) * ufl.div(v)) * dx

# Rough wall (ground + hill): no penetration imposed weakly + log-law wall stress
un, vn = ufl.dot(u, n), ufl.dot(v, n)
u_t, v_t = u - un * n, v - vn * n
uk_t = u_k - ufl.dot(u_k, n) * n
beta = C_PEN * RHO * U0
F += (
    p * vn - q * un                                    # pressure acts on the wall
    + beta * un * vn                                   # u.n = 0 (penalty)
    + rho * C_F * ufl.sqrt(ufl.dot(uk_t, uk_t) + 1e-8) * ufl.inner(u_t, v_t)
) * ds(WALL)

# Outlet: backflow stabilization (only acts where u.n < 0)
F += -0.5 * rho * ufl.min_value(ufl.dot(u_k, n), 0.0) * ufl.inner(u, v) * ds(OUTLET)

say("Compiling forms...")
t0 = time.perf_counter()
a_form = form(ufl.lhs(F))
L_form = form(ufl.rhs(F))
say(f"Forms ready ({time.perf_counter() - t0:.1f} s)")

A_mat = create_matrix(a_form)
b_vec = create_vector(extract_function_spaces(L_form))

# Linear solver: GMRES preconditioned by an LU factorization (MUMPS) of the
# matrix of an earlier step (P_mat). The matrix changes slowly from step to
# step, so GMRES needs only a few iterations and the factorization, the
# expensive part, is redone only every REFACTOR_EVERY steps, or sooner when
# GMRES needs more than MAX_ITS iterations or fails.
REFACTOR_EVERY = 20
MAX_ITS = 30          # refactorize after a solve that needed more iterations

P_mat = create_matrix(a_form)
ksp = PETSc.KSP().create(comm)
ksp.setOperators(A_mat, P_mat)
ksp.setType("gmres")
ksp.setGMRESRestart(60)
ksp.setTolerances(rtol=1e-6, atol=1e-12, max_it=60)   # relative to the residual of
                                                       # the previous step's solution
ksp.setInitialGuessNonzero(True)       # start from the previous solution
ksp.getPC().setType("lu")
ksp.getPC().setFactorSolverType("mumps")
ksp.setFromOptions()


def refresh_preconditioner():
    """Assemble the current matrix into P_mat; the next solve refactorizes it.
    (Assembling, rather than copying A_mat, keeps the parallel layout of the
    two matrices identical; it costs one extra assembly every few steps.)"""
    P_mat.zeroEntries()
    assemble_matrix(P_mat, a_form, bcs=bcs)
    P_mat.assemble()

# =============================================================================
# POINT EVALUATION (parallel)
# =============================================================================
bb = geometry.bb_tree(mesh, tdim)


def probe(funcs, pts):
    """Evaluate vector functions on V at points (N, 3); result on every rank."""
    pts = np.ascontiguousarray(pts, dtype=np.float64)
    cand = geometry.compute_collisions_points(bb, pts)
    coll = geometry.compute_colliding_cells(mesh, cand, pts)
    ids, cells = [], []
    for i in range(len(pts)):
        links = coll.links(i)
        if len(links) > 0:
            ids.append(i)
            cells.append(links[0])
    results = []
    for f in funcs:
        local = np.full((len(pts), 3), np.nan)
        if ids:
            local[ids] = f.eval(pts[ids], np.asarray(cells, dtype=np.int32))
        merged = np.full_like(local, np.nan)
        for g in comm.allgather(local):
            take = np.isnan(merged[:, 0]) & ~np.isnan(g[:, 0])
            merged[take] = g[take]
        results.append(merged)
    return results


# =============================================================================
# OUTPUT HELPERS
# =============================================================================
if comm.rank == 0:
    (OUT / "profiles").mkdir(parents=True, exist_ok=True)
comm.barrier()

u_out = Function(V, name="velocity")
p_out = Function(Q, name="pressure")
u_mean = Function(V, name="mean_velocity")
m2_mean = Function(V, name="second_moments")   # components: <ux ux>, <uz uz>, <ux uz>
u_sum = np.zeros_like(u_n.x.array)
m2_sum = np.zeros_like(u_n.x.array)
t_sum = 0.0


def update_means():
    if t_sum > 0:
        u_mean.x.array[:] = u_sum / t_sum
        m2_mean.x.array[:] = m2_sum / t_sum


def write_inlet_check():
    """Inlet stresses produced by the eddies vs the target, by height (rank 0)."""
    if eddies is None or inlet_time <= 0.0:
        return
    z_loc = inlet_xyz[inlet_owned, 2]
    s_loc = inlet_sum[inlet_owned] / inlet_time
    gathered = comm.gather((z_loc, s_loc), root=0)
    if comm.rank != 0:
        return
    z_all = np.concatenate([g[0] for g in gathered])
    s_all = np.concatenate([g[1] for g in gathered])
    zr = np.round(z_all, 6)
    zs = np.unique(zr)
    means = np.array([s_all[zr == zz].mean(axis=0) for zz in zs])
    uu, vv, ww, uw = target_stresses(zs)
    np.savetxt(OUT / "inlet_check.txt",
               np.column_stack([zs, means[:, 0], uu, means[:, 1], vv, means[:, 2], ww,
                                means[:, 3], uw]),
               header=(f"inlet stresses from the synthetic eddies over {inlet_time:.3f} s "
                       "(spanwise averaged) vs target\n"
                       "z[m]  uu  uu_target  vv  vv_target  ww  ww_target  uw  uw_target"))


def sample_profile(xs, zg_s, zp):
    """Spanwise-averaged mean U, W and stresses uu, ww, uw at heights zp above the
    ground at x = xs (arrays of len(zp); NaN where no point was found)."""
    pts = np.vstack([np.column_stack([np.full_like(zp, xs), np.full_like(zp, y), zg_s + zp])
                     for y in Y_PROBES])
    mu_, m2_ = probe([u_mean, m2_mean], pts)
    shape = (len(Y_PROBES), len(zp))
    U = mu_[:, 0].reshape(shape)
    Wz = mu_[:, 2].reshape(shape)
    uu = (m2_[:, 0] - mu_[:, 0] ** 2).reshape(shape)
    ww = (m2_[:, 1] - mu_[:, 2] ** 2).reshape(shape)
    uw = (m2_[:, 2] - mu_[:, 0] * mu_[:, 2]).reshape(shape)
    return tuple(np.nanmean(arr, axis=0) for arr in (U, Wz, uu, ww, uw))


def write_statistics():
    """Profiles, comparison with the experiment, surface velocity, summary."""
    update_means()
    write_inlet_check()
    if comm.rank == 0:
        (OUT / "compare").mkdir(parents=True, exist_ok=True)
    comm.barrier()
    lines = [f"Averaging time: {t_sum:.3f} s (from t = {T_AVG} s)"]
    errors = []
    z_low = 0.5 * (Z_NODES[1] - Z_NODES[0])     # lowest height compared (in first cell)
    summit = None

    for n_file, xa in EXP_STATIONS:
        xs = xa * A
        zg_s = float(z_ground(xs))
        top = Z_TOP - zg_s - 0.01

        # --- own heights ---
        zp = np.unique(np.concatenate([np.geomspace(0.002, 0.1, 20), np.linspace(0.1, top, 30)]))
        zp = zp[zp <= top]
        U, Wz, uu, ww, uw = sample_profile(xs, zg_s, zp)
        ulog = u_log_experiment(zp)
        if comm.rank == 0:
            np.savetxt(
                OUT / "profiles" / f"profile_xa_{xa:+.2f}.txt",
                np.column_stack([zp, zg_s + zp, U, Wz, U / U0, uu / U0**2, ww / U0**2,
                                 uw / U0**2, ulog, U / ulog - 1.0]),
                header=(f"x/a = {xa:+.2f}  x = {xs:.4f} m  ground z = {zg_s:.4f} m  "
                        f"(averaged over {len(Y_PROBES)} spanwise positions, t_avg = {t_sum:.3f} s)\n"
                        "z_above_ground[m]  z[m]  U[m/s]  W[m/s]  U/U0  uu/U0^2  ww/U0^2  "
                        "uw/U0^2  U_loglaw[m/s]  speedup=U/U_loglaw-1"),
            )

        # --- at the experiment's heights ---
        exp = load_data(f"epah3{n_file:02d}s.dat")
        if exp is None:
            continue
        keep = (exp[:, 1] >= z_low) & (exp[:, 1] <= top)
        e = exp[keep]
        Ue, We_, uue, wwe, uwe = sample_profile(xs, zg_s, e[:, 1])
        phi = np.degrees(np.arctan2(We_, Ue))
        if comm.rank == 0:
            np.savetxt(
                OUT / "compare" / f"compare_xa_{xa:+.2f}.txt",
                np.column_stack([e[:, 1], e[:, 2], Ue, e[:, 3], phi,
                                 e[:, 4], np.sqrt(np.maximum(uue, 0.0)),
                                 e[:, 5], np.sqrt(np.maximum(wwe, 0.0)),
                                 e[:, 6], -uwe]),
                header=(f"x/a = {xa:+.2f}: experiment (epah3{n_file:02d}s.dat) vs simulation, "
                        f"t_avg = {t_sum:.3f} s\n"
                        "z_above_surface[m]  U_exp  U_sim  phi_exp[deg]  phi_sim[deg]  "
                        "u'_exp  u'_sim  w'_exp  w'_sim  -uw_exp  -uw_sim"),
            )
        dU = (Ue - e[:, 2]) / U0
        ok = np.isfinite(dU)
        if ok.any():
            errors.append((xa, float(np.sqrt(np.mean(dU[ok] ** 2))), float(np.max(np.abs(dU[ok])))))
        if xa == 0.0 and FLAT is not None:
            uflat = np.interp(np.log(e[:, 1]), np.log(FLAT[:, 1]), FLAT[:, 2])
            summit = (e[:, 1], Ue / uflat - 1.0, e[:, 2] / uflat - 1.0)

    # --- mean tangential velocity just above the ground (y-averaged) ---
    xs = np.linspace(-2.0 * A, 6.0 * A, 401)
    zg_x = z_ground(xs)
    pts = np.vstack([np.column_stack([xs, np.full_like(xs, y), zg_x + z_low]) for y in Y_PROBES])
    (mu_,) = probe([u_mean], pts)
    U = np.nanmean(mu_[:, 0].reshape(len(Y_PROBES), -1), axis=0)
    Wz = np.nanmean(mu_[:, 2].reshape(len(Y_PROBES), -1), axis=0)
    slope = np.gradient(zg_x, xs)
    ut = (U + Wz * slope) / np.sqrt(1.0 + slope**2)

    sep = reatt = None
    lee = np.where(xs > 0.0)[0]
    neg = lee[ut[lee] < 0.0]
    if len(neg) > 0:
        sep = xs[neg[0]]
        after = np.where((xs > sep) & (ut > 0.0))[0]
        reatt = xs[after[0]] if len(after) > 0 else None

    if comm.rank != 0:
        return
    np.savetxt(OUT / "surface.txt", np.column_stack([xs, xs / A, zg_x, ut]),
               header=f"mean tangential velocity at {z_low * 1000:.1f} mm above the ground\n"
                      "x[m]  x/a  z_ground[m]  u_t[m/s]")

    if summit is not None:
        zs, s_sim, s_exp = summit
        i, j = int(np.nanargmax(s_sim)), int(np.nanargmax(s_exp))
        lines.append(f"Summit speed-up (vs the measured no-hill profile, z >= {z_low * 1000:.1f} mm): "
                     f"simulation max {s_sim[i]:.3f} at {zs[i] * 1000:.1f} mm, "
                     f"experiment max {s_exp[j]:.3f} at {zs[j] * 1000:.1f} mm")
    if sep is None:
        lines.append("Simulation: no separation on the lee side (mean u_t > 0).")
    else:
        lines.append(f"Simulation: separation at x/a = {sep / A:.2f}, reattachment "
                     + ("beyond x/a = 6" if reatt is None else f"at x/a = {reatt / A:.2f}"))
    rev = []
    for n_file, xa in EXP_STATIONS:
        exp = load_data(f"epah3{n_file:02d}s.dat")
        if exp is not None and np.min(exp[exp[:, 1] < 0.1, 2]) < -0.05:
            rev.append(xa)
    if rev:
        lines.append(f"Experiment: reversed flow near the surface at x/a = "
                     f"{', '.join(f'{v:g}' for v in rev)}")
    if errors:
        lines.append("Mean velocity vs experiment, (U_sim - U_exp)/U0 over each profile:")
        lines.append("   x/a     rms     max")
        for xa, rms, mx in errors:
            lines.append(f"  {xa:+6.2f}  {rms:6.3f}  {mx:6.3f}")
    else:
        lines.append("ERCOFTAC data files not found: no comparison "
                     f"(looked in {', '.join(str(d) for d in DATA_DIRS)}).")
    (OUT / "summary.txt").write_text("\n".join(lines) + "\n")
    for line in lines:
        print("  " + line, flush=True)


def make_plots():
    if comm.rank != 0:
        return
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed: no plots (the .txt files have everything).")
        return
    ncol = 8
    nrow = int(np.ceil(len(STATIONS_XA) / ncol))

    def grid(title_y):
        fig, axes = plt.subplots(nrow, ncol, figsize=(2.0 * ncol, 3.6 * nrow), sharey=True)
        axes = np.atleast_1d(axes).ravel()
        for ax in axes[len(STATIONS_XA):]:
            ax.axis("off")
        for ax in axes[::ncol]:
            ax.set_ylabel(title_y)
        return fig, axes

    # mean velocity
    fig, axes = grid("height above surface / H")
    for ax, xa in zip(axes, STATIONS_XA):
        d = np.loadtxt(OUT / "profiles" / f"profile_xa_{xa:+.2f}.txt")
        ax.plot(d[:, 4], d[:, 0] / H, label="VMS")
        c = OUT / "compare" / f"compare_xa_{xa:+.2f}.txt"
        if c.is_file():
            e = np.loadtxt(c)
            ax.plot(e[:, 1] / U0, e[:, 0] / H, "k.", ms=3, label="experiment")
        ax.axvline(0.0, color="gray", lw=0.5)
        ax.set_title(f"x/a = {xa:g}", fontsize=9)
        ax.set_xlabel("U/U0")
        ax.set_ylim(0, 0.8 / H)
        ax.grid(True, alpha=0.3)
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "profiles.png", dpi=150)
    plt.close(fig)

    # turbulence: u' and -uw
    fig, axes = grid("height above surface / H")
    for ax, xa in zip(axes, STATIONS_XA):
        c = OUT / "compare" / f"compare_xa_{xa:+.2f}.txt"
        if not c.is_file():
            continue
        e = np.loadtxt(c)
        ax.plot(e[:, 6] / U0, e[:, 0] / H, "C0-", label="u'/U0 VMS")
        ax.plot(e[:, 5] / U0, e[:, 0] / H, "C0.", ms=3, label="u'/U0 exp")
        ax.plot(10 * e[:, 10] / U0**2, e[:, 0] / H, "C3-", label="-10 uw/U0^2 VMS")
        ax.plot(10 * e[:, 9] / U0**2, e[:, 0] / H, "C3.", ms=3, label="-10 uw/U0^2 exp")
        ax.set_title(f"x/a = {xa:g}", fontsize=9)
        ax.set_ylim(0, 0.8 / H)
        ax.grid(True, alpha=0.3)
    axes[0].legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(OUT / "stresses.png", dpi=150)
    plt.close(fig)

    d = np.loadtxt(OUT / "surface.txt")
    fig, ax = plt.subplots(figsize=(8, 3))
    ax.plot(d[:, 1], d[:, 3])
    ax.axhline(0.0, color="k", lw=0.8)
    ax.set_xlabel("x/a")
    ax.set_ylabel("mean u_t near ground (m/s)")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "surface.png", dpi=150)
    plt.close(fig)


# =============================================================================
# INITIAL CONDITION AND REPORT
# =============================================================================
u_n.interpolate(inflow_field)
u_nm1.x.array[:] = u_n.x.array
u_k.x.array[:] = u_n.x.array

say("RUSHIL H3 hill (ERCOFTAC case 69), quasi-static ASGS VMS, Q1/Q1"
    + (f"  [{RUN_NAME}]" if RUN_NAME else ""))
say(f"  mesh preset: {MESH}   output: {OUT}")
say(f"  mesh {nx} x {NY} x {nz} = {n_cells} hexahedra, {n_dofs} dofs, {comm.size} MPI processes")
say(f"  dx_min = {DX_MIN / H:.2f}H, dz1 = {DZ1 * 1000:.2f} mm, dt = {DT}, T = {T_END} "
    f"({N_STEPS} steps), averaging from {T_AVG} s, statistics every {STATS_EVERY} s")
say(f"  CFL at the hill ~ {1.3 * U0 * DT / DX_MIN:.2f};  wall law: z_ref = {Z_REF * 1000:.2f} mm, "
    f"C_f = {C_F:.4f}")
say(f"  Re_H = {U0 * H * RHO / MU:.0f}")
say("  ERCOFTAC data: " + ("found" if FLAT is not None else
                          "not found (textbook inflow turbulence, no comparison)"))
if eddies is not None:
    say(f"  synthetic turbulence: {eddies.n} eddies, size {eddies.s_min * 100:.1f}"
        f"-{eddies.s_max * 100:.1f} cm, inlet cells dx = {(X_NODES[1] - X_NODES[0]) / H:.2f}H")
else:
    say("  steady log-law inlet (no synthetic turbulence)")

xdmf = XDMFFile(comm, str(OUT / "fields.xdmf"), "w")
xdmf.write_mesh(mesh)

# =============================================================================
# TIME LOOP
# =============================================================================
t = 0.0
step = 0
next_stats = STATS_EVERY
since_lu = 0          # steps since the last factorization
last_its = 0
n_lu = 0
t_loop = time.perf_counter()
while step < N_STEPS:
    step += 1
    t = step * DT
    t_step = time.perf_counter()

    update_inlet(DT)                    # turbulent inflow at the new time

    if step == 1:                       # BDF1 start
        th0.value, th1.value, th2.value = 1.0, -1.0, 0.0
        u_k.x.array[:] = u_n.x.array
    else:                               # BDF2, extrapolated convection velocity
        th0.value, th1.value, th2.value = 1.5, -2.0, 0.5
        u_k.x.array[:] = 2.0 * u_n.x.array - u_nm1.x.array
    u_k.x.scatter_forward()

    A_mat.zeroEntries()
    assemble_matrix(A_mat, a_form, bcs=bcs)
    A_mat.assemble()
    with b_vec.localForm() as loc:
        loc.set(0.0)
    assemble_vector(b_vec, L_form)
    apply_lifting(b_vec, [a_form], [bcs])
    b_vec.ghostUpdate(addv=PETSc.InsertMode.ADD_VALUES, mode=PETSc.ScatterMode.REVERSE)
    set_bc(b_vec, bcs)

    refresh = step == 1 or since_lu >= REFACTOR_EVERY or last_its > MAX_ITS
    if refresh:
        refresh_preconditioner()
        since_lu = 0
        n_lu += 1
    since_lu += 1
    w_prev = w_new.x.array.copy()
    ksp.solve(b_vec, w_new.x.petsc_vec)
    its, reason = ksp.getIterationNumber(), ksp.getConvergedReason()
    if reason < 0 and not refresh:
        # GMRES failed with the old factorization: refactorize and solve again
        w_new.x.array[:] = w_prev
        refresh_preconditioner()
        since_lu = 1
        n_lu += 1
        refresh = True
        ksp.solve(b_vec, w_new.x.petsc_vec)
        its, reason = ksp.getIterationNumber(), ksp.getConvergedReason()
    if reason < 0:
        say(f"  WARNING: linear solver did not converge at t = {t:.4f} (reason {reason})")
    last_its = its
    w_new.x.scatter_forward()
    if not np.isfinite(w_new.x.array).all():
        say(f"t = {t:.4f}: NaN/Inf in the solution. Stopping.")
        break

    u_nm1.x.array[:] = u_n.x.array
    u_n.x.array[:] = w_new.x.array[map_u]
    u_n.x.scatter_forward()
    u_nm1.x.scatter_forward()

    # time statistics
    if t > T_AVG + 1e-12:
        arr = u_n.x.array
        u_sum += DT * arr
        m2_sum[0::3] += DT * arr[0::3] ** 2
        m2_sum[1::3] += DT * arr[2::3] ** 2
        m2_sum[2::3] += DT * arr[0::3] * arr[2::3]
        t_sum += DT

    umax = comm.allreduce(float(np.abs(u_n.x.array).max(initial=0.0)), op=MPI.MAX)
    elapsed = time.perf_counter() - t_loop
    eta = elapsed / step * max(N_STEPS - step, 0)
    say(f"t = {t:.4f}  step {step}/{N_STEPS}  max|u| = {umax:.3f}  gmres {its}{' +LU' if refresh else ''}  "
        f"[{time.perf_counter() - t_step:.2f} s, about {int(eta // 3600)}h{int(eta % 3600 // 60):02d}m left]")

    # intermediate statistics (all processes take part)
    if t_sum >= next_stats - 1e-9 and step < N_STEPS:
        say(f"  -- statistics after {t_sum:.2f} s of averaging --")
        write_statistics()
        make_plots()
        next_stats += STATS_EVERY

    if step % SAVE_EVERY == 0 or step == N_STEPS:
        u_out.x.array[:] = u_n.x.array
        p_out.x.array[:] = w_new.x.array[map_p]
        xdmf.write_function(u_out, t)
        xdmf.write_function(p_out, t)

xdmf.close()
say(f"\nTime loop: {time.perf_counter() - t_loop:.1f} s for {step} steps "
    f"({n_lu} LU factorizations)")

# =============================================================================
# STATISTICS, PROFILES, PLOTS
# =============================================================================
if t_sum > 0:
    write_statistics()
    with XDMFFile(comm, str(OUT / "mean.xdmf"), "w") as f:
        f.write_mesh(mesh)
        f.write_function(u_mean, 0.0)
    make_plots()
    say(f"\nProfiles in {OUT / 'profiles'}, summary in {OUT / 'summary.txt'}")
else:
    say("No averaging time (T_END <= T_AVG): no profiles written.")
