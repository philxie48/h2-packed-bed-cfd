"""Write OpenFOAM cases (openfoam.com versions, v1912 or later): steady laminar simpleFoam, snappyHexMesh.

Two cases
  sphere_case  one sphere in a wide channel, a quarter of it (two symmetry planes): drag against the standard curve
  bed_case     a packed bed, open at both ends:

      inlet |  up  | layer 1 | layer 2 | down | outlet        gas flows along +z; side planes are symmetry planes

  The layers are copies of one periodic packing, so the planes z = L/2 and z = 3L/2 cut the pellets at
  the same place. The pressure drop between them is the pressure gradient of the bed, over a slab that
  has exactly the requested porosity, without the entrance and exit losses.

Everything is written in SI units. simpleFoam uses the kinematic pressure p/rho.
Every pellet is its own wall patch (p0000, p0001, ...).
"""
import json
import os
from dataclasses import asdict

import numpy as np

from .correlations import ergun, sphere_drag
from .packing import bed

HEADER = """FoamFile
{{
    version     2.0;
    format      ascii;
    class       {cls};
    object      {obj};
}}

"""

WALLS = '"p[0-9]+"'


def _write(case, rel, body, cls="dictionary"):
    path = os.path.join(case, *rel.split("/"))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="\n", encoding="ascii") as f:      # Linux line ends, also from Windows
        f.write(HEADER.format(cls=cls, obj=rel.split("/")[-1]) + body.strip("\n") + "\n")


def _vec(v):
    return "(" + " ".join(f"{float(q):.9g}" for q in v) + ")"


def _block_mesh(lo, hi, cells):
    (x0, y0, z0), (x1, y1, z1) = lo, hi
    pts = [(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0),
           (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)]
    vertices = "\n".join("    " + _vec(p) for p in pts)
    return f"""
scale 1;

vertices
(
{vertices}
);

blocks
(
    hex (0 1 2 3 4 5 6 7) ({cells[0]} {cells[1]} {cells[2]}) simpleGrading (1 1 1)
);

edges ();

boundary
(
    inlet
    {{
        type patch;
        faces ((0 3 2 1));
    }}
    outlet
    {{
        type patch;
        faces ((4 5 6 7));
    }}
    sides
    {{
        type symmetry;
        faces ((0 4 7 3) (1 2 6 5) (0 1 5 4) (3 7 6 2));
    }}
);

mergePatchPairs ();
"""


def _snappy(centres, diameters, level, inside, regions=""):
    """regions: extra (geometry, refinementRegions) text for volume refinement."""
    extra_geom, extra_ref = regions or ("", "")
    geom = "\n".join(f"    p{i:04d} {{ type searchableSphere; centre {_vec(c)}; radius {d / 2:.9g}; }}"
                     for i, (c, d) in enumerate(zip(centres, diameters)))
    surf = "\n".join(f"        p{i:04d} {{ level ({level} {level}); patchInfo {{ type wall; }} }}"
                     for i in range(len(diameters)))
    return f"""
castellatedMesh true;
snap            true;
addLayers       false;

geometry
{{
{geom}
{extra_geom}
}}

castellatedMeshControls
{{
    maxLocalCells               10000000;
    maxGlobalCells              30000000;
    minRefinementCells          10;
    maxLoadUnbalance            0.10;
    nCellsBetweenLevels         3;
    resolveFeatureAngle         30;
    allowFreeStandingZoneFaces  false;

    features ();

    refinementSurfaces
    {{
{surf}
    }}

    refinementRegions
    {{
{extra_ref}
    }}

    locationInMesh {_vec(inside)};
}}

snapControls
{{
    nSmoothPatch            3;
    tolerance               2.0;
    nSolveIter              50;
    nRelaxIter              5;
    nFeatureSnapIter        10;
    implicitFeatureSnap     true;
    explicitFeatureSnap     false;
    multiRegionFeatureSnap  false;
}}

addLayersControls
{{
    relativeSizes               true;
    layers                      {{}}
    expansionRatio              1.2;
    finalLayerThickness         0.5;
    minThickness                0.1;
    nGrow                       0;
    featureAngle                60;
    nRelaxIter                  5;
    nSmoothSurfaceNormals       1;
    nSmoothNormals              3;
    nSmoothThickness            10;
    maxFaceThicknessRatio       0.5;
    maxThicknessToMedialRatio   0.3;
    minMedianAxisAngle          90;
    nBufferCellsNoExtrude       0;
    nLayerIter                  50;
}}

meshQualityControls
{{
    maxNonOrtho             65;
    maxBoundarySkewness     20;
    maxInternalSkewness     4;
    maxConcave              80;
    minVol                  1e-20;
    minTetQuality           1e-30;
    minArea                 -1;
    minTwist                0.02;
    minDeterminant          0.001;
    minFaceWeight           0.05;
    minVolRatio             0.01;
    minTriangleTwist        -1;
    nSmoothScale            4;
    errorReduction          0.75;
    relaxed {{ maxNonOrtho 75; }}
}}

mergeTolerance 1e-6;
"""


SCHEMES = """
ddtSchemes      { default steadyState; }

gradSchemes
{
    default     Gauss linear;
    grad(U)     cellLimited Gauss linear 1;
}

divSchemes
{
    default     none;
    div(phi,U)  bounded Gauss linearUpwind grad(U);
    div((nuEff*dev2(T(grad(U))))) Gauss linear;
}

laplacianSchemes        { default Gauss linear limited corrected 0.5; }
interpolationSchemes    { default linear; }
snGradSchemes           { default limited corrected 0.5; }
"""

SOLUTION = """
solvers
{
    p
    {
        solver          GAMG;
        smoother        GaussSeidel;
        tolerance       1e-10;
        relTol          0.05;
    }
    U
    {
        solver          smoothSolver;
        smoother        symGaussSeidel;
        tolerance       1e-10;
        relTol          0.1;
    }
}

SIMPLE
{
    consistent                  yes;
    nNonOrthogonalCorrectors    1;
    residualControl
    {
        p   1e-5;
        U   1e-6;
    }
}

relaxationFactors
{
    equations { U 0.9; }
}
"""

ALLRUN = """#!/bin/bash
# Mesh and solve. Usage: ./Allrun [number of processes]      (source the OpenFOAM environment first)
cd "${0%/*}" || exit 1
set -e -o pipefail
command -v simpleFoam > /dev/null || { echo "OpenFOAM is not loaded"; exit 1; }
N=${1:-4}
run() { echo "  $*"; "$@" > "log.$STEP" 2>&1 || { echo "FAILED, see $PWD/log.$STEP"; exit 1; }; }

rm -rf processor* 0 postProcessing log.* constant/polyMesh [1-9]*
sed -i "s/^numberOfSubdomains.*/numberOfSubdomains $N;/" system/decomposeParDict

STEP=blockMesh      run blockMesh
if [ "$N" -gt 1 ]; then
    STEP=decomposeMesh  run decomposePar
    STEP=snappyHexMesh  run mpirun -np "$N" snappyHexMesh -overwrite -parallel
    STEP=reconstructMesh run reconstructParMesh -constant
    rm -rf processor*
else
    STEP=snappyHexMesh  run snappyHexMesh -overwrite
fi
STEP=checkMesh      run checkMesh
cp -r 0.orig 0
if [ "$N" -gt 1 ]; then
    STEP=decomposePar   run decomposePar
    STEP=simpleFoam     run mpirun -np "$N" simpleFoam -parallel
    STEP=reconstructPar run reconstructPar -latestTime
    rm -rf processor*
else
    STEP=simpleFoam     run simpleFoam
fi
grep -E "cells:|Mesh OK|Failed" log.checkMesh || true
grep -E "SIMPLE solution converged" log.simpleFoam || echo "  NOT converged within endTime"
"""


def _functions(planes, rho):
    out = [f"""
    forces
    {{
        type            forces;
        libs            (forces);
        patches         ({WALLS});
        rho             rhoInf;
        rhoInf          {rho:.9g};
        CofR            (0 0 0);
        writeControl    timeStep;
        writeInterval   20;
    }}

    outflow
    {{
        type            surfaceFieldValue;
        libs            (fieldFunctionObjects);
        regionType      patch;
        name            outlet;
        operation       sum;
        fields          (phi);
        writeFields     false;
        log             false;
        writeControl    timeStep;
        writeInterval   20;
    }}"""]
    for k, z in enumerate(planes):
        out.append(f"""
    plane{k}
    {{
        type            surfaceFieldValue;
        libs            (fieldFunctionObjects);
        regionType      sampledSurface;
        name            plane{k};
        sampledSurfaceDict
        {{
            type        cuttingPlane;
            planeType   pointAndNormal;
            pointAndNormalDict {{ point (0 0 {z:.9g}); normal (0 0 1); }}
            interpolate true;
        }}
        operation       areaAverage;
        fields          (p);
        writeFields     false;
        log             false;
        writeControl    timeStep;
        writeInterval   20;
    }}""")
    return "\n".join(out)


def _common(case, state, planes, end_time):
    """Files that are the same for both cases."""
    _write(case, "system/fvSchemes", SCHEMES)
    _write(case, "system/fvSolution", SOLUTION)
    _write(case, "system/decomposeParDict", "numberOfSubdomains 4;\nmethod scotch;")
    _write(case, "system/controlDict", f"""
application     simpleFoam;
startFrom       startTime;
startTime       0;
stopAt          endTime;
endTime         {end_time};
deltaT          1;
writeControl    timeStep;
writeInterval   {end_time};
purgeWrite      1;
writeFormat     binary;
writePrecision  8;
timeFormat      general;
runTimeModifiable true;

functions
{{{_functions(planes, state.rho)}
}}
""")
    _write(case, "constant/transportProperties", f"transportModel Newtonian;\nnu {state.nu:.9g};")
    _write(case, "constant/turbulenceProperties", "simulationType laminar;")
    _write(case, "0.orig/U", f"""
dimensions      [0 1 -1 0 0 0 0];
internalField   uniform (0 0 {state.u:.9g});
boundaryField
{{
    inlet       {{ type fixedValue; value uniform (0 0 {state.u:.9g}); }}
    outlet      {{ type zeroGradient; }}
    sides       {{ type symmetry; }}
    {WALLS}     {{ type noSlip; }}
}}
""", "volVectorField")
    _write(case, "0.orig/p", f"""
dimensions      [0 2 -2 0 0 0 0];
internalField   uniform 0;
boundaryField
{{
    inlet       {{ type zeroGradient; }}
    outlet      {{ type fixedValue; value uniform 0; }}
    sides       {{ type symmetry; }}
    {WALLS}     {{ type zeroGradient; }}
}}
""", "volScalarField")
    path = os.path.join(case, "Allrun")
    with open(path, "w", newline="\n", encoding="ascii") as f:
        f.write(ALLRUN)
    os.chmod(path, 0o755)


def _info(case, kind, state, **kw):
    gas = dict(asdict(state), mu=state.mu, rho=state.rho, nu=state.nu, Re=state.Re, Kn=state.Kn)
    with open(os.path.join(case, "case.json"), "w", newline="\n") as f:
        json.dump(dict(kind=kind, state=gas, **kw), f, indent=1)


def sphere_case(case, state, level=5, end_time=2000):
    """One sphere of diameter state.d at the origin; a quarter of it is meshed, so drag = 4 x the result.

    Domain 10 d wide (half width), 10 d upstream, 20 d downstream. Base cells d/2, so the cells on the
    sphere are d / 2^(level + 1).
    """
    d = state.d
    _write(case, "system/blockMeshDict", _block_mesh((0, 0, -10 * d), (10 * d, 10 * d, 20 * d), (20, 20, 60)))
    geom = f"""
    near {{ type searchableSphere; centre (0 0 0); radius {0.75 * d:.9g}; }}
    mid  {{ type searchableSphere; centre (0 0 0); radius {1.5 * d:.9g}; }}
    wake {{ type searchableCylinder; point1 (0 0 0); point2 (0 0 {6 * d:.9g}); radius {1.2 * d:.9g}; }}
    far  {{ type searchableSphere; centre (0 0 0); radius {4 * d:.9g}; }}"""
    ref = "\n".join(f"        {n} {{ mode inside; levels ((1e15 {max(1, level - k)})); }}"
                    for n, k in (("near", 1), ("mid", 2), ("wake", 2), ("far", 3)))
    _write(case, "system/snappyHexMeshDict",
           _snappy([(0, 0, 0)], [d], level, (5.013 * d, 5.017 * d, -8.011 * d), (geom, ref)))
    _common(case, state, (), end_time)
    _info(case, "sphere", state, level=level, cells_per_d=2 ** (level + 1), symmetry_factor=4,
          drag_standard=sphere_drag(state.u, d, state.mu, state.rho))


def bed_case(case, packing, state, cells_per_d=12, level=1, layers=2, up=2.0, down=4.0, end_time=3000):
    """A bed of `layers` copies of a periodic packing. up, down: empty lengths in pellet diameters.

    cells_per_d: background cells per mean pellet diameter; `level` halvings more on the pellets.
    """
    if layers < 2:
        raise ValueError("need at least 2 layers: the pressure drop is taken over one full period")
    d, L = state.d, packing.L
    n = int(round(L * cells_per_d))                         # whole cells per period: every layer gets the same mesh
    h = L / n
    nu, nd = int(np.ceil(up / h)), int(np.ceil(down / h))
    lo, hi = (0.0, 0.0, -nu * h), (L, L, layers * L + nd * h)
    c, dia = bed(packing, layers)
    _write(case, "system/blockMeshDict",
           _block_mesh(np.multiply(lo, d), np.multiply(hi, d), (n, n, nu + layers * n + nd)))
    inside = (0.5013 * L, 0.5017 * L, -(up - 0.5) * 1.0007)
    _write(case, "system/snappyHexMeshDict", _snappy(c * d, dia * d, level, np.multiply(inside, d)))
    # a fifth of a cell off the grid planes: a cutting plane along cell faces is ill-defined
    planes = [(0.5 * L + 0.2 * h + k * L) * d for k in range(layers)]
    _common(case, state, planes, end_time)
    eps = packing.porosity
    _info(case, "bed", state, porosity=eps, L=L, layers=layers, n_patches=len(dia), pellets_per_period=packing.n,
          seed=packing.info.get("seed"), cells_per_d=n / L, level=level, planes=planes,
          dpdz_ergun=ergun(state.u, d, eps, state.mu, state.rho))
    packing.save(os.path.join(case, "packing.npz"))
