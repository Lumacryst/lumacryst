"""Ray-cast impostor spheres and cylinders for pygfx (E02).

Each atom or bond is drawn as a box (36 vertices) that encloses it. The fragment
shader casts the view ray against the exact sphere or capped cylinder, writes
the true depth and shades the hit point. Results are pixel-perfect at any zoom,
intersections between atoms are exact, and one draw call handles a whole batch.
"""

from __future__ import annotations

from typing import ClassVar

import numpy as np
import pygfx as gfx
import wgpu
from pygfx.renderers.wgpu import BaseShader, Binding, register_wgpu_render_function
from pygfx.utils import unpack_bitfield

# ----------------------------------------------------------------------------------
# Materials and objects
# ----------------------------------------------------------------------------------


class ImpostorMaterial(gfx.Material):
    """Shading parameters shared by atoms and bonds (view-space key + fill light)."""

    uniform_type: ClassVar[dict] = dict(
        gfx.Material.uniform_type,
        ambient="f4",
        diffuse="f4",
        specular="f4",
        shininess="f4",
        edge_darkening="f4",
        bands="f4",
        outline="f4",
        frontal="f4",
        outline_color="3xf4",
    )

    def __init__(
        self,
        *,
        ambient: float = 0.28,
        diffuse: float = 0.78,
        specular: float = 0.35,
        shininess: float = 48.0,
        edge_darkening: float = 0.35,
        bands: int = 0,
        outline: float = 0.0,
        outline_color: tuple[float, float, float] = (0.1, 0.1, 0.12),
        frontal: float = 0.0,
        **kwargs,
    ):
        kwargs.setdefault("alpha_mode", "solid")
        super().__init__(**kwargs)
        self.set_shading(ambient, diffuse, specular, shininess, edge_darkening, bands,
                         outline, outline_color, frontal)  # fmt: skip

    def set_shading(self, ambient, diffuse, specular, shininess, edge_darkening,
                    bands=0, outline=0.0, outline_color=(0.1, 0.1, 0.12),
                    frontal=0.0):  # fmt: skip
        d = self.uniform_buffer.data
        d["ambient"], d["diffuse"], d["specular"] = ambient, diffuse, specular
        d["shininess"], d["edge_darkening"] = shininess, edge_darkening
        d["bands"], d["outline"] = float(bands), float(outline)
        d["frontal"] = self.frontal = float(frontal)
        d["outline_color"] = tuple(float(c) for c in outline_color)
        self.uniform_buffer.update_full()

    def apply(self, shading) -> None:
        """Take every setting from a :class:`~lumacryst.visual.scene.Shading`."""
        self.set_shading(shading.ambient, shading.diffuse, shading.specular,
                         shading.shininess, shading.edge_darkening, shading.bands,
                         shading.outline, shading.outline_color,
                         shading.frontal)  # fmt: skip

    def _wgpu_get_pick_info(self, pick_value):
        values = unpack_bitfield(pick_value, wobject_id=20, index=32)
        return {"instance_index": values["index"]}


class VeilMaterial(ImpostorMaterial):
    """Faded atoms and bonds, in two passes: ``depth`` writes only where the nearest of
    them is, then ``colour`` blends that one layer over what is behind.

    Plain transparency adds up: behind ten layers of host atoms at 30 % an impurity is
    gone. One layer looks the same however thick the crystal is, needs no sorting, and
    costs a second draw call. A click goes through it to the solid atoms."""

    def __init__(self, veil: str, **kwargs):
        first = veil == "depth"
        super().__init__(alpha_mode="blend", depth_write=first, depth_compare="<=",
                         pick_write=False, **kwargs)  # fmt: skip
        self.veil = veil


class AtomSpheres(gfx.WorldObject):
    """Spheres from ``positions`` (N,3), ``radii`` (N,), ``colors`` (N,4 sRGBA)."""

    def __init__(self, centers, radii, colors, material: ImpostorMaterial | None = None):
        geometry = gfx.Geometry(
            positions=np.ascontiguousarray(centers, np.float32),
            radii=np.ascontiguousarray(radii, np.float32).reshape(-1),
            colors=np.ascontiguousarray(colors, np.float32),
        )
        super().__init__(geometry, material or ImpostorMaterial())


class BondCylinders(gfx.WorldObject):
    """Capped cylinders from ``p0`` to ``p1``, two-coloured (split at the middle)."""

    def __init__(self, p0, p1, radii, colors0, colors1, material: ImpostorMaterial | None = None):
        geometry = gfx.Geometry(
            positions=np.ascontiguousarray(p0, np.float32),
            ends=np.ascontiguousarray(p1, np.float32),
            radii=np.ascontiguousarray(radii, np.float32).reshape(-1),
            colors=np.ascontiguousarray(colors0, np.float32),
            colors2=np.ascontiguousarray(colors1, np.float32),
        )
        super().__init__(geometry, material or ImpostorMaterial())


# ----------------------------------------------------------------------------------
# WGSL
# ----------------------------------------------------------------------------------

_COMMON_WGSL = """
{$ include 'pygfx.std.wgsl' $}

// How far behind its own surface (Å) the depth pass of the veil is written.
const VEIL: f32 = 0.02;

struct VertexInput {
    @builtin(vertex_index) index : u32,
};

// Unit cube, 12 triangles, counter-clockwise seen from outside.
const CUBE_CORNERS = array<vec3<f32>, 8>(
    vec3<f32>(-1.0, -1.0, -1.0), vec3<f32>( 1.0, -1.0, -1.0),
    vec3<f32>( 1.0,  1.0, -1.0), vec3<f32>(-1.0,  1.0, -1.0),
    vec3<f32>(-1.0, -1.0,  1.0), vec3<f32>( 1.0, -1.0,  1.0),
    vec3<f32>( 1.0,  1.0,  1.0), vec3<f32>(-1.0,  1.0,  1.0),
);
const CUBE_INDICES = array<u32, 36>(
    0u, 3u, 2u,  0u, 2u, 1u,   // -z
    4u, 5u, 6u,  4u, 6u, 7u,   // +z
    0u, 1u, 5u,  0u, 5u, 4u,   // -y
    3u, 7u, 6u,  3u, 6u, 2u,   // +y
    0u, 4u, 7u,  0u, 7u, 3u,   // -x
    1u, 2u, 6u,  1u, 6u, 5u,   // +x
);

fn cube_corner(vertex_in_instance: u32) -> vec3<f32> {
    return CUBE_CORNERS[CUBE_INDICES[vertex_in_instance]];
}

// Ray through this fragment, starting on the (front face of the) bounding box.
fn view_ray_dir(world_pos: vec3<f32>) -> vec3<f32> {
    if (is_orthographic()) {
        return normalize((u_stdinfo.cam_transform_inv * vec4<f32>(0.0, 0.0, -1.0, 0.0)).xyz);
    }
    let cam_pos = (u_stdinfo.cam_transform_inv * vec4<f32>(0.0, 0.0, 0.0, 1.0)).xyz;
    return normalize(world_pos - cam_pos);
}

fn hit_depth(hit: vec3<f32>) -> f32 {
    let clip = u_stdinfo.projection_transform * u_stdinfo.cam_transform * vec4<f32>(hit, 1.0);
    return clip.z / clip.w;
}

// Two view-space lights (key + fill), Blinn-Phong, plus edge darkening for depth cueing.
fn shade(base_srgb: vec3<f32>, world_normal: vec3<f32>) -> vec3<f32> {
    let n = normalize((u_stdinfo.cam_transform * vec4<f32>(world_normal, 0.0)).xyz);
    let v = vec3<f32>(0.0, 0.0, 1.0);
    // the key light swings round towards the camera as ``frontal`` goes to 1
    let key = normalize(mix(vec3<f32>(-0.45, 0.6, 0.66), vec3<f32>(-0.22, 0.2, 1.0),
                            u_material.frontal));
    let fill = normalize(vec3<f32>(0.55, -0.25, 0.8));
    let base = srgb2physical(base_srgb);
    let diff = u_material.diffuse * (max(dot(n, key), 0.0) + 0.3 * max(dot(n, fill), 0.0));
    let h = normalize(key + v);
    let spec = u_material.specular * pow(max(dot(n, h), 0.0), u_material.shininess);
    let facing = max(dot(n, v), 0.0);
    if (u_material.outline > 0.0 && facing < u_material.outline) {
        return srgb2physical(u_material.outline_color);  // silhouette rim (G13)
    }
    var shaded = diff;
    if (u_material.bands >= 1.0) {  // flat steps instead of a smooth gradient
        shaded = ceil(diff / u_material.diffuse * u_material.bands)
                 / u_material.bands * u_material.diffuse;
    }
    let spec_term = select(spec, 0.0, u_material.bands >= 1.0);
    let edge = pow(1.0 - facing, 2.5);
    let lit = base * (u_material.ambient + shaded) + vec3<f32>(spec_term);
    return lit * (1.0 - u_material.edge_darkening * edge);
}
"""

_SPHERE_WGSL = (
    _COMMON_WGSL
    + """
@vertex
fn vs_main(in: VertexInput) -> Varyings {
    let inst = in.index / 36u;
    let corner = cube_corner(in.index % 36u);
    let center_m = load_s_positions(i32(inst));
    let center = (u_wobject.world_transform * vec4<f32>(center_m, 1.0)).xyz;
    let r = load_s_radii(i32(inst));
    let world_pos = center + corner * r;

    var varyings: Varyings;
    varyings.position = vec4<f32>(
        u_stdinfo.projection_transform * u_stdinfo.cam_transform * vec4<f32>(world_pos, 1.0));
    varyings.world_pos = vec3<f32>(world_pos);
    varyings.center = vec3<f32>(center);
    varyings.radius = f32(r);
    varyings.color = vec4<f32>(load_s_colors(i32(inst)));
    varyings.pick_idx = u32(inst);
    return varyings;
}

@fragment
fn fs_main(varyings: Varyings) -> FragmentOutput {
    let ro = varyings.world_pos;
    let rd = view_ray_dir(ro);
    let oc = ro - varyings.center;
    let b = dot(oc, rd);
    let c = dot(oc, oc) - varyings.radius * varyings.radius;
    let h = b * b - c;
    if (h < 0.0) { discard; }
    let t = -b - sqrt(h);
    if (t < 0.0) { discard; }
    let hit = ro + t * rd;
    let normal = (hit - varyings.center) / varyings.radius;

    var out: FragmentOutput;
    $$ if veil == "depth"
    out.color = vec4<f32>(0.0);
    out.depth = hit_depth(hit + rd * VEIL);
    $$ elif veil == "colour"
    out.color = vec4<f32>(shade(varyings.color.rgb, normal), varyings.color.a);
    out.depth = hit_depth(hit);
    $$ else
    out.color = vec4<f32>(shade(varyings.color.rgb, normal), 1.0);
    out.depth = hit_depth(hit);
    $$ endif
    $$ if write_pick
    out.pick = pick_pack(u32(u_wobject.global_id), 20) + pick_pack(varyings.pick_idx, 32);
    $$ endif
    return out;
}
"""
)

_CYLINDER_WGSL = (
    _COMMON_WGSL
    + """
@vertex
fn vs_main(in: VertexInput) -> Varyings {
    let inst = in.index / 36u;
    let corner = cube_corner(in.index % 36u);
    let a = (u_wobject.world_transform * vec4<f32>(load_s_positions(i32(inst)), 1.0)).xyz;
    let b = (u_wobject.world_transform * vec4<f32>(load_s_ends(i32(inst)), 1.0)).xyz;
    let r = load_s_radii(i32(inst));

    // Oriented box around the cylinder: u along the axis, v and w across it.
    let axis = b - a;
    let len = max(length(axis), 1e-6);
    let u = axis / len;
    var ref_dir = vec3<f32>(0.0, 0.0, 1.0);
    if (abs(u.z) > 0.9) { ref_dir = vec3<f32>(1.0, 0.0, 0.0); }
    let v = normalize(cross(u, ref_dir));
    let w = cross(u, v);
    let mid = 0.5 * (a + b);
    let world_pos = mid + u * (corner.x * 0.5 * len) + v * (corner.y * r) + w * (corner.z * r);

    var varyings: Varyings;
    varyings.position = vec4<f32>(
        u_stdinfo.projection_transform * u_stdinfo.cam_transform * vec4<f32>(world_pos, 1.0));
    varyings.world_pos = vec3<f32>(world_pos);
    varyings.pa = vec3<f32>(a);
    varyings.pb = vec3<f32>(b);
    varyings.radius = f32(r);
    varyings.color = vec4<f32>(load_s_colors(i32(inst)));
    varyings.color2 = vec4<f32>(load_s_colors2(i32(inst)));
    varyings.pick_idx = u32(inst);
    return varyings;
}

@fragment
fn fs_main(varyings: Varyings) -> FragmentOutput {
    // Capped cylinder intersection (after Inigo Quilez, MIT-licensed formulation).
    let ro = varyings.world_pos;
    let rd = view_ray_dir(ro);
    let ba = varyings.pb - varyings.pa;
    let oc = ro - varyings.pa;
    let baba = dot(ba, ba);
    let bard = dot(ba, rd);
    let baoc = dot(ba, oc);
    let k2 = baba - bard * bard;
    let k1 = baba * dot(oc, rd) - baoc * bard;
    let k0 = baba * dot(oc, oc) - baoc * baoc - varyings.radius * varyings.radius * baba;
    var h = k1 * k1 - k2 * k0;
    if (h < 0.0) { discard; }
    h = sqrt(h);
    var t = (-k1 - h) / k2;
    var y = baoc + t * bard;
    var normal = vec3<f32>(0.0);
    var hit_ok = false;
    if (y > 0.0 && y < baba) {
        normal = (oc + t * rd - ba * y / baba) / varyings.radius;
        hit_ok = true;
    } else {
        var cap = 0.0;
        if (y >= baba) { cap = baba; }
        t = (cap - baoc) / bard;
        if (abs(k1 + k2 * t) < h) {
            normal = ba * sign(y) / sqrt(baba);
            y = cap;
            hit_ok = true;
        }
    }
    if (!hit_ok || t < 0.0) { discard; }
    let hit = ro + t * rd;

    var base = varyings.color.rgb;
    if (y > 0.5 * baba) { base = varyings.color2.rgb; }

    var out: FragmentOutput;
    $$ if veil == "depth"
    out.color = vec4<f32>(0.0);
    out.depth = hit_depth(hit + rd * VEIL);
    $$ elif veil == "colour"
    out.color = vec4<f32>(shade(base, normal), varyings.color.a);
    out.depth = hit_depth(hit);
    $$ else
    out.color = vec4<f32>(shade(base, normal), 1.0);
    out.depth = hit_depth(hit);
    $$ endif
    $$ if write_pick
    out.pick = pick_pack(u32(u_wobject.global_id), 20) + pick_pack(varyings.pick_idx, 32);
    $$ endif
    return out;
}
"""
)


# ----------------------------------------------------------------------------------
# Shader registration
# ----------------------------------------------------------------------------------


class _ImpostorShader(BaseShader):
    type = "render"
    attributes: tuple[str, ...] = ()
    code = ""

    def __init__(self, wobject):
        super().__init__(wobject)
        self["veil"] = getattr(wobject.material, "veil", "")

    def get_bindings(self, wobject, shared, scene=None):
        geometry = wobject.geometry
        rbuffer = "buffer/read_only_storage"
        bindings = [
            Binding("u_stdinfo", "buffer/uniform", shared.uniform_buffer),
            Binding("u_wobject", "buffer/uniform", wobject.uniform_buffer),
            Binding("u_material", "buffer/uniform", wobject.material.uniform_buffer),
        ]
        for name in self.attributes:
            bindings.append(Binding(f"s_{name}", rbuffer, getattr(geometry, name), "VERTEX"))
        bindings = dict(enumerate(bindings))
        self.define_bindings(0, bindings)
        return {0: bindings}

    def get_pipeline_info(self, wobject, shared):
        return {
            "primitive_topology": wgpu.PrimitiveTopology.triangle_list,
            "cull_mode": wgpu.CullMode.back,
        }

    def get_render_info(self, wobject, shared):
        n = wobject.geometry.positions.nitems
        return {"indices": (n * 36, 1)}

    def get_code(self):
        return self.code


@register_wgpu_render_function(AtomSpheres, ImpostorMaterial)
class SphereImpostorShader(_ImpostorShader):
    attributes = ("positions", "radii", "colors")
    code = _SPHERE_WGSL


@register_wgpu_render_function(BondCylinders, ImpostorMaterial)
class CylinderImpostorShader(_ImpostorShader):
    attributes = ("positions", "ends", "radii", "colors", "colors2")
    code = _CYLINDER_WGSL
