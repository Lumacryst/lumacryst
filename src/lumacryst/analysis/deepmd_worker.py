"""The far side of :mod:`lumacryst.analysis.deepmd_calculator`: run by the Python that has
DeePMD-kit, which need not have LumaCryst or ASE. Standard library, NumPy and deepmd only.

Each message is one line of JSON, then the arrays it names as raw little-endian float64.
"""

import json
import os
import sys


def main(model):
    out = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)  # what libraries print must not land between the numbers
    source = sys.stdin.buffer

    def say(head, *arrays):
        head["shapes"] = [list(a.shape) for a in arrays]
        out.write(json.dumps(head).encode() + b"\n")
        for a in arrays:
            out.write(a.astype("<f8").tobytes())
        out.flush()

    try:
        import numpy as np
        from deepmd.infer import DeepPot

        potential = DeepPot(model)
        say({"ok": True, "elements": list(potential.get_type_map()),
             "cutoff": float(potential.get_rcut())})  # fmt: skip
    except BaseException as error:
        say({"ok": False, "error": "%s: %s" % (type(error).__name__, error)})  # noqa: UP031
        return 1
    while True:
        line = source.readline()
        if not line:
            return 0
        ask = json.loads(line)
        n = ask["n"]
        r = np.frombuffer(source.read(24 * n), "<f8").reshape(1, 3 * n)
        cell = np.frombuffer(source.read(72), "<f8").reshape(1, 9) if ask["periodic"] else None
        try:
            e, f, v = potential.eval(r, cell, ask["types"])[:3]
            say({"ok": True, "energy": float(np.ravel(e)[0])},
                np.reshape(np.asarray(f, float), (n, 3)),
                np.reshape(np.asarray(v, float), (3, 3)))  # fmt: skip
        except Exception as error:
            say({"ok": False, "error": "%s: %s" % (type(error).__name__, error)})  # noqa: UP031


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
