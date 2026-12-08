"""A lithium atom travelling down a carbon nanotube, as a trajectory to play.

    python 08_particle_through_nanotube.py [output-folder]

The far end of the path is the same structure with the atom moved by one cell length
along the tube, so the frames carry it through the whole cell and the run loops.
Open the result in the window and press Play on the timeline.

In the window: Build -> Nanotube, add the atom, select it, then
Electronic -> Interpolate a Path -> "Move the selected atoms" -> "Play the path".
"""

from _common import output_folder
from ase import Atom
from ase.build import nanotube
from ase.io import write

from lumacryst.builders.path import interpolate, moved_copy

out = output_folder()

# a (10, 0) tube, six cells long, in a box with vacuum round it
tube = nanotube(10, 0, length=6, bond=1.42, vacuum=8.0)
length = tube.cell[2, 2]
centre = tube.cell.sum(axis=0) / 2

# a lithium atom on the axis, at the start of the tube
start = tube.copy()
start.append(Atom("Li", (centre[0], centre[1], 0.0)))
lithium = len(start) - 1

# the same structure with the atom one cell length further along
end = moved_copy(start, [lithium], (0.0, 0.0, length))

# straight-line frames; mic=False, because by the shortest path a whole cell
# length is no move at all
frames, _ = interpolate(start, end, images=28, method="linear", mic=False)
write(out / "Li_through_nanotube.extxyz", frames, format="extxyz")

step = length / (len(frames) - 1)
print(f"tube: {len(tube)} C atoms, {length:.2f} A long")
print(f"{len(frames)} frames, the atom moves {step:.2f} A a frame")
wall = min(frame.get_distances(lithium, range(lithium), mic=True).min() for frame in frames)
print(f"closest the atom comes to the wall: {wall:.2f} A")
print("wrote:", out / "Li_through_nanotube.extxyz")
