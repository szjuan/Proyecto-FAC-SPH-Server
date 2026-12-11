"""
Quick check that the DOLFINx environment works on the cluster.

Runs in seconds, plus a one-time form compilation on the first run.
Checks the same pieces the cylinder code uses:

    1. Imports, versions, MPI processes and nodes
    2. Gmsh -> DOLFINx mesh (27-node hexahedra, as in the cylinder code)
    3. Poisson problem (Q2) solved with MUMPS, compared with the exact solution
    4. The same problem solved with GMRES + block Jacobi/ILU
    5. Mixed Q1/Q1 VMS-type form: compile and assemble
    6. XDMF output (ParaView)
    7. ADIOS4DOLFINx: write mesh + function, read them back
    8. matplotlib: save a PNG

Run:  mpirun -n 4 python test_dolfinx_hpc.py
Output files go to HPC_TEST_OUTPUT_DIR, or to hpc_test_output/ next to this script.
"""

import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
from mpi4py import MPI
from petsc4py import PETSc

comm = MPI.COMM_WORLD
rank = comm.rank

out_dir = Path(os.environ.get("HPC_TEST_OUTPUT_DIR", Path(__file__).resolve().parent / "hpc_test_output"))
if rank == 0:
    out_dir.mkdir(parents=True, exist_ok=True)
comm.barrier()

results = []          # (name, passed, info, seconds)
state = {}            # objects shared between tests (mesh, solution, ...)


def log(msg=""):
    if rank == 0:
        print(msg, flush=True)


def run_test(name, func):
    """Run one test on all ranks; it passes only if it passes on every rank."""
    log(f"--- {name}")
    t0 = time.perf_counter()
    try:
        info = func()
        ok = True
    except Exception as e:      # report the error instead of stopping
        info = f"{type(e).__name__}: {e}"
        ok = False
    seconds = time.perf_counter() - t0
    ok_all = comm.allreduce(1 if ok else 0, op=MPI.MIN) == 1
    errors = comm.gather(None if ok else info, root=0)
    if rank == 0:
        if not ok_all:
            info = next(e for e in errors if e is not None)
        status = "PASS" if ok_all else "FAIL"
        print(f"[{status}] {name} ({seconds:.1f} s)" + (f": {info}" if info else ""), flush=True)
    results.append((name, ok_all, info, seconds))
    return ok_all


# =============================================================================
# 1. Imports, versions, MPI
# =============================================================================
def test_environment():
    import dolfinx
    import ufl
    import basix
    import ffcx
    import gmsh
    import adios4dolfinx
    import matplotlib

    hosts = comm.gather(MPI.Get_processor_name(), root=0)
    scalar = np.dtype(PETSc.ScalarType).name
    try:
        has_mumps = PETSc.Sys.hasExternalPackage("mumps")
    except Exception:
        has_mumps = "unknown"

    if rank == 0:
        petsc_v = ".".join(str(i) for i in PETSc.Sys.getVersion())
        mpi_lib = MPI.Get_library_version().strip().splitlines()[0]
        print(f"    Python        {sys.version.split()[0]}")
        print(f"    DOLFINx       {dolfinx.__version__}")
        print(f"    UFL / Basix / FFCx  {ufl.__version__} / {basix.__version__} / {ffcx.__version__}")
        print(f"    PETSc         {petsc_v}  (scalar type {scalar}, MUMPS: {has_mumps})")
        print(f"    MPI library   {mpi_lib}")
        print(f"    Gmsh          {gmsh.__version__}")
        print(f"    adios4dolfinx {getattr(adios4dolfinx, '__version__', '?')}")
        print(f"    matplotlib    {matplotlib.__version__}   numpy {np.__version__}")
        counts = {h: hosts.count(h) for h in sorted(set(hosts))}
        for h, c in counts.items():
            print(f"    node {h}: {c} MPI process(es)")

    if scalar != "float64":
        raise RuntimeError(f"PETSc scalar type is {scalar}; the cylinder code needs real (float64)")
    if has_mumps is False:
        raise RuntimeError("PETSc was built without MUMPS")
    return f"{comm.size} MPI processes"


# =============================================================================
# 2. Gmsh mesh -> DOLFINx
# =============================================================================
N = 8   # cells per direction -> N^3 = 512 hexahedra


def test_gmsh_mesh():
    import gmsh
    from dolfinx.io import gmsh as gmshio

    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    if rank == 0:
        geo = gmsh.model.geo
        pts = [geo.addPoint(0, 0, 0), geo.addPoint(1, 0, 0),
               geo.addPoint(1, 1, 0), geo.addPoint(0, 1, 0)]
        lines = [geo.addLine(pts[i], pts[(i + 1) % 4]) for i in range(4)]
        srf = geo.addPlaneSurface([geo.addCurveLoop(lines)])
        for c in lines:
            geo.mesh.setTransfiniteCurve(c, N + 1)
        geo.mesh.setTransfiniteSurface(srf)
        geo.mesh.setRecombine(2, srf)
        geo.extrude([(2, srf)], 0, 0, 1, numElements=[N], recombine=True)
        geo.synchronize()

        vols = gmsh.model.getEntities(3)
        gmsh.model.addPhysicalGroup(3, [v[1] for v in vols], 1)
        bnd = gmsh.model.getBoundary(vols, combined=True, oriented=False)
        gmsh.model.addPhysicalGroup(2, [abs(b[1]) for b in bnd], 2)
        gmsh.model.mesh.generate(3)
        gmsh.model.mesh.setOrder(2)          # 27-node hexahedra, as in the cylinder code

    mesh_data = gmshio.model_to_mesh(gmsh.model, comm, 0, gdim=3)
    gmsh.finalize()

    mesh = mesh_data.mesh
    ft = mesh_data.facet_tags
    mesh.topology.create_connectivity(2, 3)
    n_cells = mesh.topology.index_map(3).size_global
    cell_type = mesh.topology.cell_type.name
    degree = mesh.geometry.cmap.degree

    if n_cells != N**3 or cell_type != "hexahedron" or degree != 2:
        raise RuntimeError(f"expected {N**3} degree-2 hexahedra, got {n_cells} {cell_type} "
                           f"(degree {degree})")
    state["mesh"], state["ft"] = mesh, ft
    return f"{n_cells} {cell_type} cells, geometry degree {degree}"


# =============================================================================
# 3-4. Poisson problem with an exact quadratic solution (Q2 reproduces it)
#      -lap(u) = -12,  u = 1 + x^2 + 2 y^2 + 3 z^2 on the boundary
# =============================================================================
def setup_poisson():
    import ufl
    from basix.ufl import element
    from dolfinx.fem import (Constant, Function, functionspace, form, dirichletbc,
                             locate_dofs_topological, extract_function_spaces)
    from dolfinx.fem.petsc import (assemble_matrix, assemble_vector, apply_lifting,
                                   set_bc, create_matrix, create_vector)

    mesh, ft = state["mesh"], state["ft"]
    V = functionspace(mesh, element("Lagrange", mesh.basix_cell(), 2))

    u_ex = Function(V)
    u_ex.interpolate(lambda x: 1.0 + x[0]**2 + 2.0 * x[1]**2 + 3.0 * x[2]**2)
    u_ex.x.scatter_forward()

    bdofs = locate_dofs_topological(V, 2, ft.find(2))
    bc = dirichletbc(u_ex, bdofs)

    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    a_form = form(ufl.inner(ufl.grad(u), ufl.grad(v)) * ufl.dx)
    L_form = form(Constant(mesh, PETSc.ScalarType(-12.0)) * v * ufl.dx)

    A = create_matrix(a_form)
    assemble_matrix(A, a_form, bcs=[bc])
    A.assemble()

    b = create_vector(extract_function_spaces(L_form))
    with b.localForm() as loc:
        loc.set(0.0)
    assemble_vector(b, L_form)
    apply_lifting(b, [a_form], [[bc]])
    b.ghostUpdate(addv=PETSc.InsertMode.ADD_VALUES, mode=PETSc.ScatterMode.REVERSE)
    set_bc(b, [bc])

    state.update(V=V, u_ex=u_ex, A=A, b=b)


def max_error(uh):
    local = np.max(np.abs(uh.x.array - state["u_ex"].x.array), initial=0.0)
    return comm.allreduce(local, op=MPI.MAX)


def test_mumps():
    from dolfinx.fem import Function
    setup_poisson()
    uh = Function(state["V"])

    ksp = PETSc.KSP().create(comm)
    ksp.setOptionsPrefix("test_mumps_")
    ksp.setOperators(state["A"])
    ksp.setType("preonly")
    ksp.getPC().setType("lu")
    ksp.getPC().setFactorSolverType("mumps")
    ksp.setFromOptions()
    ksp.solve(state["b"], uh.x.petsc_vec)
    uh.x.scatter_forward()

    err = max_error(uh)
    n_dofs = state["V"].dofmap.index_map.size_global
    if not np.isfinite(err) or err > 1e-8:
        raise RuntimeError(f"max error {err:.2e} (expected < 1e-8)")
    uh.name = "u"
    state["uh"] = uh
    return f"{n_dofs} dofs, max error {err:.1e}"


def test_gmres():
    from dolfinx.fem import Function
    uh = Function(state["V"])

    opts = PETSc.Options()
    opts["test_gmres_sub_pc_type"] = "ilu"
    ksp = PETSc.KSP().create(comm)
    ksp.setOptionsPrefix("test_gmres_")
    ksp.setOperators(state["A"])
    ksp.setType("gmres")
    ksp.setGMRESRestart(100)
    ksp.setTolerances(rtol=1e-12, max_it=2000)
    ksp.getPC().setType("bjacobi")
    ksp.setFromOptions()
    ksp.solve(state["b"], uh.x.petsc_vec)
    uh.x.scatter_forward()

    reason, its = ksp.getConvergedReason(), ksp.getIterationNumber()
    err = max_error(uh)
    if reason < 0:
        raise RuntimeError(f"GMRES did not converge (reason {reason}, {its} iterations)")
    if not np.isfinite(err) or err > 1e-6:
        raise RuntimeError(f"max error {err:.2e} (expected < 1e-6)")
    return f"{its} iterations, max error {err:.1e}"


# =============================================================================
# 5. Mixed Q1/Q1 form with the UFL features of the VMS cylinder code
# =============================================================================
def test_mixed_vms_form():
    import ufl
    from basix.ufl import element, mixed_element
    from dolfinx.fem import (Constant, Function, functionspace, form,
                             extract_function_spaces)
    from dolfinx.fem.petsc import assemble_matrix, assemble_vector, create_matrix, create_vector

    mesh = state["mesh"]
    gdim = 3
    Pu = element("Lagrange", mesh.basix_cell(), 1, shape=(gdim,))
    Pp = element("Lagrange", mesh.basix_cell(), 1)
    W = functionspace(mesh, mixed_element([Pu, Pp]))
    V1, map_u = W.sub(0).collapse()

    # Advection velocity: a swirl, copied into the mixed function like the cylinder code does
    g = Function(V1)
    g.interpolate(lambda x: np.vstack([-(x[1] - 0.5), x[0] - 0.5, 0.1 * np.ones(x.shape[1])]))
    w_k = Function(W)
    w_k.x.array[map_u] = g.x.array
    w_k.x.scatter_forward()
    w_old = Function(W)

    u, p = ufl.split(ufl.TrialFunction(W))
    v, q = ufl.split(ufl.TestFunction(W))
    u_k, _ = ufl.split(w_k)
    u_old, _ = ufl.split(w_old)

    mu = Constant(mesh, PETSc.ScalarType(1e-3))
    dt = 0.01
    dx = ufl.Measure("dx", domain=mesh, metadata={"quadrature_degree": 4})

    h = abs(ufl.JacobianDeterminant(mesh)) ** (1.0 / gdim)
    normu = ufl.sqrt(ufl.dot(u_k, u_k))
    freq = 4.0 * mu / h**2 + 2.0 * normu / h
    tau1 = ufl.conditional(ufl.lt(freq, 1e-4), 1.0e12, 1.0 / freq)
    tau2 = h**2 / tau1

    dudt = (u - u_old) / dt
    R_m = dudt + ufl.dot(ufl.grad(u), u_k) + ufl.grad(p)
    Ls_m = ufl.dot(ufl.grad(v), u_k) + ufl.grad(q)
    F = (ufl.inner(dudt, v) + mu * ufl.inner(ufl.grad(u), ufl.grad(v))
         + ufl.inner(ufl.dot(ufl.grad(u), u_k), v) - p * ufl.div(v) + ufl.div(u) * q
         + tau1 * ufl.inner(R_m, Ls_m) + tau2 * ufl.div(u) * ufl.div(v)) * dx

    a_form = form(ufl.lhs(F))
    L_form = form(ufl.rhs(F))
    A = create_matrix(a_form)
    assemble_matrix(A, a_form)
    A.assemble()
    b = create_vector(extract_function_spaces(L_form))
    with b.localForm() as loc:
        loc.set(0.0)
    assemble_vector(b, L_form)

    norm = A.norm()
    n_dofs = W.dofmap.index_map.size_global * W.dofmap.index_map_bs
    if not np.isfinite(norm) or norm <= 0.0:
        raise RuntimeError(f"matrix norm {norm}")
    return f"{n_dofs} dofs, matrix norm {norm:.3e}"


# =============================================================================
# 6. XDMF output
# =============================================================================
def test_xdmf():
    from dolfinx.io import XDMFFile
    path = out_dir / "test.xdmf"
    with XDMFFile(comm, str(path), "w") as xdmf:
        xdmf.write_mesh(state["mesh"])
        xdmf.write_function(state["uh"], 0.0)
    return f"wrote {path.name}"


# =============================================================================
# 7. ADIOS4DOLFINx round trip
# =============================================================================
def test_adios():
    import adios4dolfinx
    import ufl
    from basix.ufl import element
    from dolfinx.fem import Function, functionspace, form, assemble_scalar

    path = out_dir / "test.bp"
    if rank == 0 and path.exists():
        shutil.rmtree(path)
    comm.barrier()

    mesh, uh = state["mesh"], state["uh"]
    adios4dolfinx.write_mesh(str(path), mesh, engine="BP4")
    adios4dolfinx.write_function(str(path), uh, time=0.0, name="u", engine="BP4")

    mesh_in = adios4dolfinx.read_mesh(str(path), comm, engine="BP4")
    V_in = functionspace(mesh_in, element("Lagrange", mesh_in.basix_cell(), 2))
    u_in = Function(V_in)
    adios4dolfinx.read_function(str(path), u_in, engine="BP4", time=0.0, name="u")

    n_out = comm.allreduce(assemble_scalar(form(uh * uh * ufl.dx)), op=MPI.SUM)
    n_in = comm.allreduce(assemble_scalar(form(u_in * u_in * ufl.dx)), op=MPI.SUM)
    rel = abs(n_in - n_out) / abs(n_out)
    if rel > 1e-10:
        raise RuntimeError(f"function read back differs: relative difference {rel:.2e}")
    return f"wrote and read {path.name}, relative difference {rel:.1e}"


# =============================================================================
# 8. matplotlib
# =============================================================================
def test_matplotlib():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    if rank == 0:
        x = np.linspace(0.0, 1.0, 50)
        plt.figure(figsize=(4, 3))
        plt.plot(x, 1.0 + x**2, label="u(x, 0, 0)")
        plt.xlabel("x")
        plt.ylabel("u")
        plt.legend()
        plt.tight_layout()
        plt.savefig(out_dir / "test_plot.png", dpi=100)
        plt.close()
    return "saved test_plot.png"


# =============================================================================
# RUN
# =============================================================================
t_start = time.perf_counter()
log("DOLFINx environment test")
log("(the first run compiles the forms; later runs reuse them and are faster)\n")

# Later tests need the mesh (test 2) and the Poisson solution (test 3)
ok1 = run_test("1. Environment and MPI", test_environment)
ok2 = ok1 and run_test("2. Gmsh mesh -> DOLFINx", test_gmsh_mesh)
ok3 = ok2 and run_test("3. Poisson Q2 with MUMPS", test_mumps)
if ok3:
    run_test("4. Poisson Q2 with GMRES + block Jacobi/ILU", test_gmres)
if ok2:
    run_test("5. Mixed Q1/Q1 VMS form", test_mixed_vms_form)
if ok3:
    run_test("6. XDMF output", test_xdmf)
    run_test("7. ADIOS4DOLFINx write + read", test_adios)
run_test("8. matplotlib", test_matplotlib)

n_pass = sum(1 for r in results if r[1])
n_total = 8
log(f"\n{n_pass}/{n_total} tests passed in {time.perf_counter() - t_start:.1f} s")
if n_pass == n_total:
    log("ALL TESTS PASSED: the environment is ready for the cylinder code.")
else:
    skipped = n_total - len(results)
    if skipped:
        log(f"{skipped} test(s) skipped because an earlier test failed.")
    log("SOME TESTS FAILED: see the [FAIL] lines above.")
    sys.exit(1)
