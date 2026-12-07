"""Direct volume rendering in the viewport (F07): a field drawn as a glowing cloud.

pygfx ray-casts volumes but only finds the largest or smallest value along the ray, or
a surface. A cloud needs the classical emission–absorption sum, front to back:

    C ← C + (1 − A)·a·c        A ← A + (1 − A)·a

with the colour ``c`` and the opacity ``a`` of each sample read from the transfer
function. That is one more ray-casting function added to pygfx's own shader, which
keeps its ray set-up, its sampling and its colour mapping. If a later pygfx no longer
has the place the function is added at, the cloud falls back to the brightest value
along each ray rather than failing.

**Atoms and the cloud.** A fragment has one depth, and the ray caster cannot read how
far the atoms are, so it cannot stop a ray at an atom. The cloud is therefore drawn
after the structure and over it, without a depth test: every atom is seen through
all of the cloud on its ray, including the part behind it. Any single depth does
worse: atoms sit on the faces of the cell and reach out of it, so a depth at the
box or inside the cloud makes the cloud vanish in front of exactly the atoms whose
density it shows.

The opacity in the transfer function is the opacity of one voxel-length step; the
shader takes steps of another length and converts, ``a' = 1 − (1 − a)^step``, so the
picture does not depend on how finely the ray is sampled.
"""

from __future__ import annotations

import logging

import numpy as np
import pygfx as gfx
from pygfx.renderers.wgpu import register_wgpu_render_function
from pygfx.renderers.wgpu.shaders.volumeshader import VolumeRayShader

from lumacryst.visual.scene import VolumeCloud

log = logging.getLogger(__name__)

_ANCHOR = "$$ if mode == 'mip'"
_CLOUD = """$$ if mode == 'cloud'
    // emission-absorption, front to back (LumaCryst F07)
    fn raycast(
        sizef: vec3<f32>, nsteps: i32, start_coord: vec3<f32>, step_coord: vec3<f32>
    ) -> RenderOutput {
        let nstepsf = f32(nsteps);
        // the length of one step in voxels: opacities in the table are per voxel
        let step_voxels = length(step_coord * sizef);
        var acc = vec4<f32>(0.0);
        let the_coord = start_coord;
        for (var iter=0.0; iter<nstepsf; iter=iter+1.0) {
            let coord = start_coord + (iter + 0.5) * step_coord;
            // an explicit level: sampling with implicit derivatives inside a loop is
            // what Direct3D's compiler refuses (it must unroll such a loop, and cannot)
            let value = textureSampleLevel(t_img, s_vol, coord.xyz, 0.0);
            let color = sampled_value_to_color(value);
            // no early exit either: a saturated ray adds nothing anyway (w goes to zero)
            let a = 1.0 - pow(max(1.0 - clamp(color.a, 0.0, 0.999), 0.001), step_voxels);
            $$ if colorspace == 'srgb'
                let physical_color = srgb2physical(color.rgb);
            $$ else
                let physical_color = color.rgb;
            $$ endif
            let w = (1.0 - acc.a) * a;
            acc = vec4<f32>(acc.rgb + w * physical_color, acc.a + w);
        }
        if (acc.a < 0.002) { discard; }

        let data_pos = the_coord * sizef - vec3<f32>(0.5, 0.5, 0.5);
        let world_pos = u_wobject.world_transform * vec4<f32>(data_pos, 1.0);
        let ndc_pos = u_stdinfo.projection_transform * u_stdinfo.cam_transform * world_pos;

        var out: RenderOutput;
        // straight (not premultiplied) colour, as the blending of the pass expects
        out.color = vec4<f32>(acc.rgb / max(acc.a, 1e-4), acc.a * u_material.opacity);
        out.coord = the_coord;
        out.depth = ndc_pos.z / ndc_pos.w;
        return out;
    }

$$ elif mode == 'mip'"""


class VolumeCloudMaterial(gfx.VolumeRayMaterial):
    """Emission–absorption ray casting of an RGBA grid; alpha is the opacity per voxel."""

    render_mode = "cloud"


@register_wgpu_render_function(gfx.Volume, VolumeCloudMaterial)
class VolumeCloudShader(VolumeRayShader):
    def get_bindings(self, wobject, shared, scene):
        bindings = super().get_bindings(wobject, shared, scene)
        self["mode"] = "cloud" if _ANCHOR in super().get_code() else "mip"
        return bindings

    def get_code(self):
        code = super().get_code()
        if _ANCHOR not in code:
            log.warning("this pygfx has a different volume shader: showing the largest "
                        "value along each ray instead of a cloud")  # fmt: skip
            return code
        return code.replace(_ANCHOR, _CLOUD, 1)


def cloud_objects(cloud: VolumeCloud) -> list[gfx.Volume]:
    """One Volume for each copy of the cell, sharing one texture.

    The texture holds the colour and opacity of every grid point, looked up in the
    transfer function here rather than in the shader: sampling a one-dimensional
    colour map returned black on software adapters, and half floats, unlike 32-bit
    ones, can be interpolated on every adapter."""
    index = np.clip(cloud.values * 255.0 + 0.5, 0, 255).astype(np.uint8)
    rgba = cloud.table[index.transpose(2, 1, 0)]  # pygfx wants [z][y][x]
    grid = gfx.Texture(np.ascontiguousarray(rgba, dtype=np.float16), dim=3)
    material = VolumeCloudMaterial(clim=(0.0, 1.0), interpolation="linear")
    material.alpha_mode = "blend"
    material.depth_write = False
    material.depth_test = False  # see the module's note on atoms and the cloud
    geometry = gfx.Geometry(grid=grid)
    n = np.array(cloud.values.shape, float)
    steps = cloud.cell / (n - 1)[:, None]  # rows: one voxel along each grid axis
    out = []
    for shift in cloud.shifts:
        obj = gfx.Volume(geometry, material)
        m = np.eye(4)
        m[:3, :3] = steps.T
        m[:3, 3] = cloud.origin + shift
        obj.local.matrix = m
        obj.render_order = 5  # after the atoms, so they show through it
        out.append(obj)
    return out
