#!/usr/bin/env python3
"""
Plot PINN/FlexPDE-Ergebnisse:
- VTK/VTKLIN (aus FlexPDE)   -> benötigt 'meshio'
- NPZ (aus Post_Process)     -> nur numpy/matplotlib

Beispiele:
  python plot_any.py out_data.npz --fields u v sigxy umag --quiver --save
  python plot_any.py beam.vtk     --fields ux uy sigxy       --quiver --save
"""
import argparse
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.tri import Triangulation

# -------------------------- Loader --------------------------


def load_npz(path: Path):
    data = np.load(path, allow_pickle=False)
    xy = np.asarray(data["xy"])
    fields = {k: np.asarray(data[k]).squeeze()
              for k in data.files if k != "xy"}

    # Fallbacks / Komfort
    if "u" in fields and "v" in fields and "umag" not in fields:
        fields["umag"] = np.sqrt(fields["u"]**2 + fields["v"]**2)

    return xy, fields


def load_vtk(path: Path):
    import meshio  # lazy import, nur wenn wirklich gebraucht
    mesh = meshio.read(str(path))
    xy = mesh.points[:, :2].copy()

    # Punktdaten zu Feldern
    fields = {}
    for key, arr in mesh.point_data.items():
        arr = np.asarray(arr)
        if arr.ndim == 2 and arr.shape[1] == 1:
            arr = arr[:, 0]
        fields[key] = arr

    if "ux" in fields and "uy" in fields and "umag" not in fields:
        fields["umag"] = np.sqrt(fields["ux"]**2 + fields["uy"]**2)

    return xy, fields


def load_any(path: Path):
    suf = path.suffix.lower()
    if suf == ".npz":
        return load_npz(path)
    elif suf in {".vtk", ".vtu"}:
        return load_vtk(path)
    else:
        raise ValueError(
            f"Unbekanntes Format: {suf}. Erwartet .npz oder .vtk/.vtu")

# -------------------------- Plot-Helfer --------------------------


def tricontour_plot(xy, values, title=None, savepath: Path | None = None):
    # Delaunay-Triangulation über Matplotlib (kein SciPy nötig)
    # triang = Triangulation(xy[:, 0], xy[:, 1])
    # print(triang.shape)
    fig, axs = plt.subplots(figsize=(7, 5))
    # h = plt.tricontourf(triang, values, levels=levels, cmap="jet")
    h = plt.scatter(xy[:, 0], xy[:, 1], c=values, s=5, cmap='jet')
    plt.colorbar(h, ax=axs, fraction=0.04)

    plt.gca().set_aspect("equal", adjustable="box")
    # plt.xlabel("x")
    # plt.ylabel("y"
    axs.axes.get_xaxis().set_visible(False)
    axs.axes.get_yaxis().set_visible(False)

    if title:
        plt.title(title)
    plt.tight_layout()
    if savepath:
        plt.savefig(savepath, dpi=200)
        print(f"✓ gespeichert: {savepath}")
        plt.close()
    else:
        plt.show()


def quiver_overlay(xy, u, v, step_max=500):
    n = len(xy)
    step = max(1, n // step_max)
    sel = slice(0, n, step)
    plt.quiver(xy[sel, 0], xy[sel, 1], u[sel], v[sel],
               angles="xy", scale_units="xy", scale=1)

# ------------------------------- Main --------------------------------


def main():
    ap = argparse.ArgumentParser(description="Plot NPZ oder VTK (2D).")
    ap.add_argument("file", type=Path, help="out_data.npz oder beam.vtk")
    ap.add_argument("--fields", nargs="*", default=["u", "v", "uy", "ux", "sigxy", "sigxx", "sigyy", "umag"],
                    help="Felder, die geplottet werden sollen. NPZ: u v sigxx sigyy sigxy umag; VTK: ux uy sigxx sigyy sigxy ...")
    ap.add_argument("--quiver", action="store_true",
                    help="Vektorfeld (u,v bzw. ux,uy) überlagern")
    ap.add_argument("--save", action="store_true",
                    help="als PNG speichern statt anzeigen")
    ap.add_argument("--outdir", type=Path, default=Path("figs"),
                    help="Ausgabeverzeichnis")
    args = ap.parse_args()

    xy, fields = load_any(args.file)
    print("Verfügbare Felder:", ", ".join(sorted(fields.keys())))

    if args.save:
        args.outdir.mkdir(parents=True, exist_ok=True)

    # Erkennen, wie Displacements heißen
    disp_x_key = "u" if "u" in fields else ("ux" if "ux" in fields else None)
    disp_y_key = "v" if "v" in fields else ("uy" if "uy" in fields else None)

    for f in args.fields:
        if f not in fields:
            print(f"⚠ Feld '{f}' nicht gefunden, überspringe.")
            continue

        title = None  # f"{f}"
        savepath = (
            args.outdir / f"{args.file.stem}_{f}.png") if args.save else None
        tricontour_plot(xy, fields[f], title=title, savepath=savepath)

        if args.quiver and disp_x_key and disp_y_key and f in {"u", "v", "uv", "ux", "sigxy", "sigxx", "sigyy", "umag"}:
            if not args.save:
                quiver_overlay(xy, fields[disp_x_key], fields[disp_y_key])
                plt.title(title + " + quiver")
                plt.show()
            else:
                # zweite Datei mit Quiver
                from pathlib import Path as _P
                qpath = args.outdir / f"{args.file.stem}_{f}_quiver.png"
                tricontour_plot(
                    xy, fields[f], title=title + " + quiver", levels=args.levels, savepath=None)
                quiver_overlay(xy, fields[disp_x_key], fields[disp_y_key])
                plt.tight_layout()
                plt.savefig(qpath, dpi=200)
                print(f"✓ gespeichert: {qpath}")
                plt.close()


if __name__ == "__main__":
    main()
