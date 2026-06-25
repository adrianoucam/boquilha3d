import pymeshfix
import trimesh

mesh = trimesh.load("tenor_72_0110__oval_chamber_venturi_smooth__10p0pctpstl__gen2__hybrid_oval_horseshoe_chamber__15p0pctpstl.stl")

v = mesh.vertices
f = mesh.faces

meshfix = pymeshfix.MeshFix(v, f)

meshfix.repair()

fixed = trimesh.Trimesh(
    vertices=v,
    faces=f
)


# mesh = trimesh.load("boquilha.stl")

vox = mesh.voxelized(0.10)

mesh2 = vox.marching_cubes




fixed.export("boquilha_repaired.stl")

mesh2 = vox.marching_cubes

mesh2.export("boquilha_watertight.stl")