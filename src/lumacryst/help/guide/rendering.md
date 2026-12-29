# Publication rendering

There are three ways to a picture, from quickest to finest.

## 1. The view itself

**Home → Export Image** saves what you see, at high resolution. The *Look* group of
the Render tab improves the view before you save it:

| Tool | Effect |
|---|---|
| **Render → Materials** | Matte, glossy, metallic, glass or translucent finishes |
| **Render → Lighting** | Studio, soft, dramatic, daylight and rim lighting |
| **Render → Line Art** | Flat shading with outlines, for printing in one colour |
| **Render → Occlusion & Shadows** | Darkens crevices and adds soft shadows (needs a working GPU driver) |

## 2. The path tracer

**Render → Path Trace** re-renders the view with physically based light: soft
shadows, real reflections, glass. It frames exactly what the view frames.

- Choose a quality (preview, good, publication), a material and a lighting preset,
  and a transparent background if you want one.
- **Render → Cover Art** adds depth of field, a floor that catches the shadow,
  gradient backgrounds and environment lighting.
- **Render → Live Path Trace** path traces the view while you work; the picture
  sharpens whenever the view is still.

The path tracer needs the `pathtrace` extra (it is in the installers). It runs on
the processor everywhere and is much faster on an NVIDIA graphics card. It is not
available on Intel Macs. A 1200 × 900 picture at publication quality takes a couple
of minutes on a laptop.

From a terminal:
`lumacryst render in.cif -o fig.png --pathtrace --quality publication`.

## 3. Figures of several panels

**Render → Figure Composer** lays the open tabs out as one figure: (a), (b), (c)
labels, a real journal column width in millimetres, the same camera and the same
scale in every panel, PNG, PDF, SVG, TIFF or EPS out.

## Making every figure the same way

**Render → Presets and Recipes**: a *preset* sets a look in one click (screen,
journal figure, greyscale print, dark slide, poster, matte solid). *Matte solid* is
for grain boundaries and alloys: touching atoms without highlights, crisp rims and
dark gaps between them. A *recipe* saves the whole
look, and the camera if you wish, as a small file to apply to any other structure.
**Render → Batch Render** draws many files in the current style.

## Tips for a paper figure

1. Switch to orthographic projection (**View → Orthographic**).
2. Look down a crystal axis (**View → Along a**, **View → Along [uvw]**).
3. Check the colours for colour-blind readers in **View → Colour**.
4. Add **View → Legend** and **View → Scale Bar** if the figure must explain itself.
5. Export as a vector drawing if the journal's artists will relabel it, or path
   trace it for a cover.

## Showcase

Left alone for 20 seconds, LumaCryst shows off the structure in the current tab: it
turns slowly, and a caption at the bottom names what is in it (the cell and its
density, the space group if it is known, the local structure after
**Analyze → Identify**, the minority elements), lighting up the atoms each caption
is about and dimming the rest. Move the mouse or press a key and it stops, with the
view put back exactly where it was; the key or click that stops it does nothing else.
The structure, its look and the selection are never changed.

It only starts while LumaCryst is the window in front and nothing is going on: no
dialog open, no trajectory playing, no live path trace.
**Render → Showcase When Idle** turns it off (remembered), and
**Render → Showcase Now** starts it at once, for a talk or a stand. The wait is the setting `showcase.idle_seconds` in the
settings file (at least 5 seconds).

