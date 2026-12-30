"""Interactive HTML export: one self-contained page with a rotatable model (G18).

For supplementary information. A reader opens the file and turns the structure
around; no server, no install, no network.

**Self-contained means self-contained.** The obvious way to do this is a script tag
pointing at a viewer library on a CDN, and that file stops working the day the CDN
moves, the journal's sandbox blocks it, or the reader is offline — which, for a
supplementary file whose whole job is to still open in ten years, is a poor trade.
So the viewer is written here, in about two hundred lines of WebGL, and the whole
page is one file with nothing outside it.

The spheres are **ray-cast impostors**, the same trick the desktop renderer uses: a
camera-facing quad per atom whose fragment shader computes the sphere surface and
the depth. They stay round at any zoom and cost one quad each, so a few tens of
thousands of atoms still turn smoothly in a browser. Bonds are prisms, which are
cheap and indistinguishable from cylinders at the size a bond is drawn.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

#: Atoms past which the page is refused: the file is JSON, so it grows with the
#: structure, and a supplementary file of a hundred megabytes helps nobody.
MAX_ATOMS = 50_000
#: Sides on a bond prism. Six is round enough at bond thickness.
BOND_SIDES = 6


class WebExportError(ValueError):
    """The page cannot be written."""


@dataclass
class WebReport:
    """What went into the page."""

    atoms: int = 0
    bonds: int = 0
    bytes_written: int = 0
    title: str = ""
    notes: list[str] = field(default_factory=list)

    def text(self) -> str:
        size = self.bytes_written / 1e6
        return "\n".join(
            [
                f"{self.atoms} atoms and {self.bonds} bonds in one file of {size:.2f} MB",
                "it opens in any browser, with nothing loaded from the network",
                *self.notes,
            ]
        )


def _scene_data(scene) -> dict:
    """The parts of a RenderScene a browser needs, as plain lists."""
    centers, radii, colors = [], [], []
    for batch in scene.spheres:
        if getattr(batch, "role", "atom") not in ("atom", "reference"):
            continue
        centers.append(np.asarray(batch.centers, float))
        radii.append(np.asarray(batch.radii, float))
        colors.append(np.asarray(batch.colors, float))
    if centers:
        centers = np.concatenate(centers)
        radii = np.concatenate(radii)
        colors = np.concatenate(colors)
    else:
        centers = np.zeros((0, 3))
        radii = np.zeros(0)
        colors = np.zeros((0, 4))

    p0, p1, bond_colors, bond_radii = [], [], [], []
    for batch in scene.cylinders:
        a = np.asarray(batch.p0, float)
        b = np.asarray(batch.p1, float)
        mid = (a + b) / 2.0
        # a two-coloured bond is two prisms, each its own colour, as on the desktop
        p0.extend([a, mid])
        p1.extend([mid, b])
        bond_colors.extend([np.asarray(batch.colors0, float), np.asarray(batch.colors1, float)])
        bond_radii.extend([np.asarray(batch.radii, float)] * 2)

    lines = []
    for batch in scene.lines:
        points = np.asarray(batch.points, float)
        color = [float(c) for c in batch.color[:3]]
        lines.append({"points": points.reshape(-1, 3).round(4).tolist(), "color": color})

    return {
        "atoms": {
            "centers": np.round(centers, 4).tolist(),
            "radii": np.round(radii, 4).tolist(),
            "colors": np.round(colors[:, :3], 4).tolist(),
            "alpha": np.round(colors[:, 3], 3).tolist(),
        },
        "bonds": {
            "p0": np.round(np.concatenate(p0), 4).tolist() if p0 else [],
            "p1": np.round(np.concatenate(p1), 4).tolist() if p1 else [],
            "colors": np.round(np.concatenate(bond_colors)[:, :3], 4).tolist()
            if bond_colors
            else [],
            "radii": np.round(np.concatenate(bond_radii), 4).tolist() if bond_radii else [],
        },
        "lines": lines,
    }


def page(scene, title: str = "Structure", caption: str = "") -> tuple[str, int, int]:
    """The page as text, with the number of atoms and bonds in it."""
    data = _scene_data(scene)
    n_atoms = len(data["atoms"]["centers"])
    n_bonds = len(data["bonds"]["p0"])
    if n_atoms > MAX_ATOMS:
        raise WebExportError(
            f"{n_atoms} atoms would make a page too large to be useful (the limit is "
            f"{MAX_ATOMS}); draw fewer cells, or export a picture instead"
        )
    if n_atoms == 0:
        raise WebExportError("there is nothing to put in the page")

    centers = np.asarray(data["atoms"]["centers"], float)
    centre = centers.mean(axis=0)
    radius = float(np.linalg.norm(centers - centre, axis=1).max()) + 2.0
    background = [float(c) for c in (getattr(scene, "background", (1, 1, 1)) or (1, 1, 1))[:3]]

    text = _TEMPLATE.replace("__TITLE__", _escape(title))
    text = text.replace("__CAPTION__", _escape(caption))
    text = text.replace("__DATA__", json.dumps(data, separators=(",", ":")))
    text = text.replace("__CENTRE__", json.dumps([round(float(x), 4) for x in centre]))
    text = text.replace("__RADIUS__", json.dumps(round(radius, 4)))
    text = text.replace("__BACKGROUND__", json.dumps(background))
    text = text.replace("__SIDES__", str(BOND_SIDES))
    return text, n_atoms, n_bonds


def write(path: str | Path, scene, title: str = "Structure", caption: str = "") -> WebReport:
    """Write ``scene`` as one self-contained interactive page (G18)."""
    path = Path(path)
    text, n_atoms, n_bonds = page(scene, title, caption)
    path.write_text(text, encoding="utf-8")
    report = WebReport(
        atoms=n_atoms,
        bonds=n_bonds,
        bytes_written=path.stat().st_size,
        title=title,
    )
    if any(getattr(b, "faded", False) for b in scene.spheres):
        report.notes.append("faded atoms are solid on the page: hide them first to see inside")
    if report.bytes_written > 20e6:
        report.notes.append(
            "this is a large file for supplementary information: fewer repeated "
            "cells would make it smaller"
        )
    return report


def _escape(text: str) -> str:
    return (
        str(text)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


# A raw string: the page's JavaScript contains backslash escapes of its own
# (a newline inside a GLSL source string), and Python must not eat them --
# which it did, and `node --check` on the generated page caught it.
_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<style>
  html, body { margin: 0; height: 100%; font: 14px/1.4 system-ui, sans-serif; }
  #view { display: block; width: 100%; height: 100%; touch-action: none; }
  #bar { position: fixed; left: 0; right: 0; bottom: 0; padding: 8px 12px;
         background: rgba(0,0,0,0.55); color: #fff; }
  #bar b { font-weight: 600; }
  #hint { opacity: 0.75; font-size: 12px; }
  #oops { position: fixed; inset: 0; display: none; place-items: center; padding: 2em;
          text-align: center; }
</style>
</head>
<body>
<canvas id="view"></canvas>
<div id="oops">This page needs WebGL, which this browser has turned off.</div>
<div id="bar"><b>__TITLE__</b> <span id="caption">__CAPTION__</span>
  <div id="hint">drag to turn · scroll to zoom · shift-drag to pan · made with LumaCryst</div>
</div>
<script>
const DATA = __DATA__;
const CENTRE = __CENTRE__, RADIUS = __RADIUS__, BG = __BACKGROUND__, SIDES = __SIDES__;

const canvas = document.getElementById('view');
const gl = canvas.getContext('webgl', {antialias: true, alpha: false});
if (!gl) { document.getElementById('oops').style.display = 'grid'; }

function compile(type, src) {
  const s = gl.createShader(type);
  gl.shaderSource(s, src); gl.compileShader(s);
  if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw gl.getShaderInfoLog(s);
  return s;
}
function program(vs, fs) {
  const p = gl.createProgram();
  gl.attachShader(p, compile(gl.VERTEX_SHADER, vs));
  gl.attachShader(p, compile(gl.FRAGMENT_SHADER, fs));
  gl.linkProgram(p);
  if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw gl.getProgramInfoLog(p);
  return p;
}

/* Atoms: one camera-facing quad each, the sphere worked out in the fragment
   shader, so they stay round however far you zoom in. */
const SPHERE_VS = `
precision highp float;
attribute vec2 corner; attribute vec3 centre; attribute float radius; attribute vec3 colour;
uniform mat4 view, proj;
varying vec3 vColour; varying vec2 vCorner; varying vec3 vEye; varying float vRadius;
void main() {
  vColour = colour; vCorner = corner; vRadius = radius;
  vec4 eye = view * vec4(centre, 1.0);
  vEye = eye.xyz;
  eye.xy += corner * radius;
  gl_Position = proj * eye;
}`;
/* Two versions: with EXT_frag_depth each pixel gets the sphere's own depth, so an
   atom and a bond intersect exactly. Without it (a few older mobile GPUs) the quad's
   depth is used, which is right at the centre of each atom and a little shallow at
   its edges -- visible only where two atoms touch almost exactly. */
const SPHERE_FS_HEAD = `
precision highp float;
varying vec3 vColour; varying vec2 vCorner; varying vec3 vEye; varying float vRadius;
uniform mat4 proj;
void main() {
  float r2 = dot(vCorner, vCorner);
  if (r2 > 1.0) discard;                     // outside the sphere's disc
  float z = sqrt(1.0 - r2);
  vec3 normal = vec3(vCorner, z);
`;
const SPHERE_FS_DEPTH = `
  vec3 pos = vEye + vec3(0.0, 0.0, vRadius * z);
  vec4 clip = proj * vec4(pos, 1.0);
  gl_FragDepthEXT = 0.5 * (clip.z / clip.w) + 0.5;
`;
const SPHERE_FS_TAIL = `
  vec3 light = normalize(vec3(0.3, 0.5, 1.0));
  float diffuse = max(dot(normal, light), 0.0);
  float spec = pow(max(dot(reflect(-light, normal), vec3(0,0,1)), 0.0), 32.0);
  gl_FragColor = vec4(vColour * (0.25 + 0.75 * diffuse) + spec * 0.35, 1.0);
}`;

/* Bonds: short prisms. Cheap, and indistinguishable from cylinders this thin. */
const MESH_VS = `
precision highp float;
attribute vec3 position; attribute vec3 normal; attribute vec3 colour;
uniform mat4 view, proj;
varying vec3 vColour; varying vec3 vNormal;
void main() {
  vColour = colour;
  vNormal = mat3(view) * normal;
  gl_Position = proj * view * vec4(position, 1.0);
}`;
const MESH_FS = `
precision highp float;
varying vec3 vColour; varying vec3 vNormal;
void main() {
  vec3 n = normalize(vNormal);
  vec3 light = normalize(vec3(0.3, 0.5, 1.0));
  float d = max(dot(n, light), 0.0);
  gl_FragColor = vec4(vColour * (0.3 + 0.7 * d), 1.0);
}`;
const LINE_VS = `
precision highp float;
attribute vec3 position; uniform mat4 view, proj; uniform vec3 colour;
varying vec3 vColour;
void main() { vColour = colour; gl_Position = proj * view * vec4(position, 1.0); }`;
const LINE_FS = `
precision highp float; varying vec3 vColour;
void main() { gl_FragColor = vec4(vColour, 1.0); }`;

function buffer(data, size) {
  const b = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, b);
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(data), gl.STATIC_DRAW);
  b.size = size; b.count = data.length / size;
  return b;
}

/* --- atoms as quads (four corners each, two triangles) ----------------- */
const corners = [], centres = [], radii = [], colours = [];
const A = DATA.atoms;
for (let i = 0; i < A.centers.length; i++) {
  const c = A.centers[i], r = A.radii[i], col = A.colors[i];
  const quad = [[-1,-1],[1,-1],[1,1],[-1,-1],[1,1],[-1,1]];
  for (const q of quad) {
    corners.push(q[0], q[1]);
    centres.push(c[0], c[1], c[2]);
    radii.push(r);
    colours.push(col[0], col[1], col[2]);
  }
}
const atomCorner = buffer(corners, 2), atomCentre = buffer(centres, 3);
const atomRadius = buffer(radii, 1), atomColour = buffer(colours, 3);
const atomCount = corners.length / 2;

/* --- bonds as prisms ---------------------------------------------------- */
const bondPos = [], bondNorm = [], bondCol = [];
const B = DATA.bonds;
for (let i = 0; i < B.p0.length; i++) {
  const a = B.p0[i], b = B.p1[i], r = B.radii[i], col = B.colors[i];
  const ax = [b[0]-a[0], b[1]-a[1], b[2]-a[2]];
  const len = Math.hypot(ax[0], ax[1], ax[2]) || 1e-9;
  const u = [ax[0]/len, ax[1]/len, ax[2]/len];
  let t = Math.abs(u[0]) < 0.9 ? [1,0,0] : [0,1,0];
  let e1 = [u[1]*t[2]-u[2]*t[1], u[2]*t[0]-u[0]*t[2], u[0]*t[1]-u[1]*t[0]];
  const n1 = Math.hypot(e1[0],e1[1],e1[2]) || 1e-9;
  e1 = [e1[0]/n1, e1[1]/n1, e1[2]/n1];
  const e2 = [u[1]*e1[2]-u[2]*e1[1], u[2]*e1[0]-u[0]*e1[2], u[0]*e1[1]-u[1]*e1[0]];
  for (let k = 0; k < SIDES; k++) {
    const t0 = 2*Math.PI*k/SIDES, t1 = 2*Math.PI*(k+1)/SIDES;
    const d0 = [Math.cos(t0)*e1[0]+Math.sin(t0)*e2[0], Math.cos(t0)*e1[1]+Math.sin(t0)*e2[1],
                Math.cos(t0)*e1[2]+Math.sin(t0)*e2[2]];
    const d1 = [Math.cos(t1)*e1[0]+Math.sin(t1)*e2[0], Math.cos(t1)*e1[1]+Math.sin(t1)*e2[1],
                Math.cos(t1)*e1[2]+Math.sin(t1)*e2[2]];
    const p = (base, d) => [base[0]+r*d[0], base[1]+r*d[1], base[2]+r*d[2]];
    const quad = [[a,d0],[b,d0],[b,d1],[a,d0],[b,d1],[a,d1]];
    for (const [base, d] of quad) {
      const v = p(base, d);
      bondPos.push(v[0], v[1], v[2]);
      bondNorm.push(d[0], d[1], d[2]);
      bondCol.push(col[0], col[1], col[2]);
    }
  }
}
const bondP = bondPos.length ? buffer(bondPos, 3) : null;
const bondN = bondPos.length ? buffer(bondNorm, 3) : null;
const bondC = bondPos.length ? buffer(bondCol, 3) : null;

/* --- cell edges and other lines ---------------------------------------- */
const lineSets = DATA.lines.map(l => ({buf: buffer(l.points.flat(), 3), colour: l.color,
                                       count: l.points.length}));

const fragDepth = gl ? gl.getExtension('EXT_frag_depth') : null;
const SPHERE_FS =
  (fragDepth ? '#extension GL_EXT_frag_depth : enable\n' : '') +
  SPHERE_FS_HEAD + (fragDepth ? SPHERE_FS_DEPTH : '') + SPHERE_FS_TAIL;
const sphereProg = program(SPHERE_VS, SPHERE_FS);
const meshProg = program(MESH_VS, MESH_FS);
const lineProg = program(LINE_VS, LINE_FS);

let yaw = 0.6, pitch = 0.3, distance = RADIUS * 3.0, pan = [0, 0];
function matrices() {
  const aspect = canvas.width / canvas.height;
  const f = 1.0 / Math.tan(0.5 * 0.9);
  const near = Math.max(0.1, distance - RADIUS * 3), far = distance + RADIUS * 3;
  const proj = [f/aspect,0,0,0, 0,f,0,0, 0,0,(far+near)/(near-far),-1,
                0,0,2*far*near/(near-far),0];
  const cy = Math.cos(yaw), sy = Math.sin(yaw), cp = Math.cos(pitch), sp = Math.sin(pitch);
  const rot = [cy,sp*sy,-cp*sy,0, 0,cp,sp,0, sy,-sp*cy,cp*cy,0, 0,0,0,1];
  const t = [1,0,0,0, 0,1,0,0, 0,0,1,0, -CENTRE[0],-CENTRE[1],-CENTRE[2],1];
  const m = multiply(rot, t);
  m[12] += pan[0]; m[13] += pan[1]; m[14] -= distance;
  return {proj, view: m};
}
function multiply(a, b) {
  const o = new Array(16).fill(0);
  for (let i = 0; i < 4; i++) for (let j = 0; j < 4; j++)
    for (let k = 0; k < 4; k++) o[i*4+j] += b[i*4+k] * a[k*4+j];
  return o;
}
function attach(prog, name, buf) {
  const loc = gl.getAttribLocation(prog, name);
  if (loc < 0 || !buf) return;
  gl.bindBuffer(gl.ARRAY_BUFFER, buf);
  gl.enableVertexAttribArray(loc);
  gl.vertexAttribPointer(loc, buf.size, gl.FLOAT, false, 0, 0);
}
function draw() {
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  canvas.width = canvas.clientWidth * dpr; canvas.height = canvas.clientHeight * dpr;
  gl.viewport(0, 0, canvas.width, canvas.height);
  gl.clearColor(BG[0], BG[1], BG[2], 1); gl.enable(gl.DEPTH_TEST);
  gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
  const {proj, view} = matrices();

  if (bondP) {
    gl.useProgram(meshProg);
    gl.uniformMatrix4fv(gl.getUniformLocation(meshProg,'proj'), false, new Float32Array(proj));
    gl.uniformMatrix4fv(gl.getUniformLocation(meshProg,'view'), false, new Float32Array(view));
    attach(meshProg,'position',bondP); attach(meshProg,'normal',bondN);
    attach(meshProg,'colour',bondC);
    gl.drawArrays(gl.TRIANGLES, 0, bondP.count);
  }
  gl.useProgram(sphereProg);
  gl.uniformMatrix4fv(gl.getUniformLocation(sphereProg,'proj'), false, new Float32Array(proj));
  gl.uniformMatrix4fv(gl.getUniformLocation(sphereProg,'view'), false, new Float32Array(view));
  attach(sphereProg,'corner',atomCorner); attach(sphereProg,'centre',atomCentre);
  attach(sphereProg,'radius',atomRadius); attach(sphereProg,'colour',atomColour);
  gl.drawArrays(gl.TRIANGLES, 0, atomCount);

  gl.useProgram(lineProg);
  gl.uniformMatrix4fv(gl.getUniformLocation(lineProg,'proj'), false, new Float32Array(proj));
  gl.uniformMatrix4fv(gl.getUniformLocation(lineProg,'view'), false, new Float32Array(view));
  for (const set of lineSets) {
    gl.uniform3fv(gl.getUniformLocation(lineProg,'colour'), new Float32Array(set.colour));
    attach(lineProg,'position',set.buf);
    gl.drawArrays(gl.LINES, 0, set.count);
  }
}
let dragging = false, last = [0,0], shifted = false;
canvas.addEventListener('pointerdown', e => {
  dragging = true; shifted = e.shiftKey; last = [e.clientX, e.clientY];
  canvas.setPointerCapture(e.pointerId);
});
canvas.addEventListener('pointerup', e => { dragging = false; });
canvas.addEventListener('pointermove', e => {
  if (!dragging) return;
  const dx = e.clientX - last[0], dy = e.clientY - last[1];
  last = [e.clientX, e.clientY];
  if (shifted) { pan[0] += dx * distance * 0.002; pan[1] -= dy * distance * 0.002; }
  else { yaw += dx * 0.01; pitch = Math.max(-1.55, Math.min(1.55, pitch + dy * 0.01)); }
  draw();
});
canvas.addEventListener('wheel', e => {
  e.preventDefault();
  distance *= Math.exp(e.deltaY * 0.001);
  distance = Math.max(RADIUS * 0.3, Math.min(RADIUS * 20, distance));
  draw();
}, {passive: false});
window.addEventListener('resize', draw);
if (gl) draw();
</script>
</body>
</html>
"""
