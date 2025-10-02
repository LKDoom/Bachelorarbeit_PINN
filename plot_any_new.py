#!/usr/bin/env python3
"""
Plot PINN/FlexPDE-Ergebnisse mit KDE-Glättung:
- VTK/VTKLIN (aus FlexPDE)   -> benötigt 'meshio'
- NPZ (aus Post_Process)     -> nur numpy/matplotlib

Beispiele:
  # KDE, auto Bandbreite, 200er Grid, imshow:
  python plot_any.py out_data.npz --fields sigxy --mode kde --save

  # KDE mit fester Bandbreite und contourf:
  python plot_any.py beam.vtk --fields ux --mode kde --bandwidth 0.03 --kde-plot contourf --levels 21 --save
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
    if "u" in fields and "v" in fields and "umag" not in fields:
        fields["umag"] = np.sqrt(fields["u"]**2 + fields["v"]**2)
    return xy, fields


def load_vtk(path: Path):
    import meshio  # lazy import
    mesh = meshio.read(str(path))
    xy = mesh.points[:, :2].copy()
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

# ---------------------- KDE helpers ----------------------


def _scott_bandwidth(xy: np.ndarray) -> float:
    """
    Scott's rule for isotropic Gaussian kernel in 2D:
      h = n^(-1/(d+4)) * sigma
      sigma ~ mean std over axes
    """
    n, d = xy.shape
    if n < 2:
        return 1.0
    scale = np.mean(np.std(xy, axis=0, ddof=1))
    h = n ** (-1.0 / (d + 4)) * scale
    return float(max(h, 1e-12))


def kde_regress_grid(xy: np.ndarray,
                     z: np.ndarray,
                     bandwidth: float | str = "auto",
                     grid_res: int = 200,
                     padding: float = 0.02,
                     chunk_size: int = 5000):
    """
    Gaussian kernel regression (Nadaraya-Watson) on a rectilinear grid.

    Returns X, Y, Z(kde) and extent=(xmin,xmax,ymin,ymax) for plotting.
    """
    xy = np.asarray(xy, dtype=float)
    z = np.asarray(z, dtype=float).reshape(-1)

    assert xy.shape[0] == z.shape[0], "xy und z müssen gleiche Länge haben"

    # Bandbreite
    if isinstance(bandwidth, str) and bandwidth.lower() == "auto":
        h = _scott_bandwidth(xy)
    else:
        h = float(bandwidth)
    h2 = (h * h)

    # Grid
    xmin, ymin = xy.min(axis=0)
    xmax, ymax = xy.max(axis=0)
    dx, dy = xmax - xmin, ymax - ymin
    xmin -= padding * dx
    xmax += padding * dx
    ymin -= padding * dy
    ymax += padding * dy

    xs = np.linspace(xmin, xmax, grid_res)
    ys = np.linspace(ymin, ymax, grid_res)
    X, Y = np.meshgrid(xs, ys)
    G = np.c_[X.ravel(), Y.ravel()]  # (G,2)

    n = xy.shape[0]
    GN = G.shape[0] * n
    if GN > 5e7:
        print(f"⚠ Hinweis: große KDE (Grid*Punkte = {GN/1e6:.1f} Mio). "
              f"Erwäge kleineres --grid-res oder größere --bandwidth.")

    # Chunked evaluation over grid points
    Z = np.zeros(G.shape[0], dtype=float)
    W = np.zeros(G.shape[0], dtype=float)
    for start in range(0, G.shape[0], chunk_size):
        stop = min(start + chunk_size, G.shape[0])
        Gc = G[start:stop]                                # (m,2)
        # distances squared to all sample points: ||Gc - xy||^2
        # (m,1,2) - (1,n,2) -> (m,n,2)
        diff = Gc[:, None, :] - xy[None, :, :]
        d2 = np.einsum("mni,mni->mn", diff, diff)        # (m,n)
        w = np.exp(-0.5 * d2 / h2)                       # Gaussian weights
        ws = w.sum(axis=1) + 1e-300                      # avoid /0
        zs = (w @ z) / ws
        Z[start:stop] = zs
        W[start:stop] = ws

    Z = Z.reshape(X.shape)
    extent = (xmin, xmax, ymin, ymax)
    return X, Y, Z, extent, h

# -------------------------- Plot helpers --------------------------


def plot_kde(X, Y, Z, extent, *, mode="imshow", cmap="jet",
             vmin=None, vmax=None, levels=21, title=None, savepath: Path | None = None):
    fig, ax = plt.subplots(figsize=(7, 5))
    if mode == "imshow":
        im = ax.imshow(Z, origin="lower", extent=extent, cmap=cmap,
                       vmin=vmin, vmax=vmax, aspect="equal")
        plt.colorbar(im, ax=ax, fraction=0.04)
    else:  # contourf
        h = ax.contourf(X, Y, Z, levels=levels,
                        cmap=cmap, vmin=vmin, vmax=vmax)
        plt.colorbar(h, ax=ax, fraction=0.04)

    ax.set_aspect("equal", adjustable="box")
    ax.axes.get_xaxis().set_visible(False)
    ax.axes.get_yaxis().set_visible(False)
    if title:
        ax.set_title(title)
    plt.tight_layout()
    if savepath:
        plt.savefig(savepath, dpi=200)
        print(f"✓ gespeichert: {savepath}")
        plt.close()
    else:
        plt.show()


def plot_scatter(xy, values, *, s=5, cmap="jet", title=None, savepath: Path | None = None):
    fig, ax = plt.subplots(figsize=(7, 5))
    h = ax.scatter(xy[:, 0], xy[:, 1], c=values, s=s, cmap=cmap)
    plt.colorbar(h, ax=ax, fraction=0.04)
    ax.set_aspect("equal", adjustable="box")
    ax.axes.get_xaxis().set_visible(False)
    ax.axes.get_yaxis().set_visible(False)
    if title:
        ax.set_title(title)
    plt.tight_layout()
    if savepath:
        plt.savefig(savepath, dpi=200)
        print(f"✓ gespeichert: {savepath}")
        plt.close()
    else:
        plt.show()


def triangulate_masked(
    xy: np.ndarray,
    area_eps: float = 1e-14,
    alpha_len: float | None = None,
    alpha_factor: float = 1.5,
) -> Triangulation:
    """
    Delaunay triangulation + masking:
      1) mask degenerate/zero-area triangles (area_eps)
      2) (optional) α-shape mask: drop triangles with circumradius > alpha_len
         If alpha_len is None, use alpha_factor * median edge length.
         This carves out concavities/holes (e.g., your quarter hole),
         preventing long 'bridge' triangles.

    Parameters
    ----------
    xy : (N,2) node coordinates
    area_eps : float
        Absolute threshold on 2*area (dbl_area) to reject slivers.
    alpha_len : float | None
        Max circumradius allowed for triangles to be kept. Same units as xy.
        Larger -> fewer triangles masked (fills holes), smaller -> more masked.
    alpha_factor : float
        If alpha_len is None, we set alpha_len = alpha_factor * median_edge_len.
    """
    tri = Triangulation(xy[:, 0], xy[:, 1])
    T = tri.triangles  # (M,3)

    # ---- (1) Degenerate/sliver mask by signed double-area ----
    p0, p1, p2 = xy[T[:, 0]], xy[T[:, 1]], xy[T[:, 2]]
    dbl_area = (p1[:, 0]-p0[:, 0])*(p2[:, 1]-p0[:, 1]) - \
        (p1[:, 1]-p0[:, 1])*(p2[:, 0]-p0[:, 0])
    base_mask = np.abs(dbl_area) <= area_eps

    # ---- (2) α-shape mask by circumradius threshold ----
    if alpha_len is None:
        # Estimate a typical scale from unique edge lengths of the triangulation
        E = tri.edges  # (K,2)
        e = xy[E[:, 0]] - xy[E[:, 1]]
        edge_len = np.sqrt((e**2).sum(axis=1))
        med_len = np.median(edge_len) if edge_len.size else 0.0
        alpha_len = alpha_factor * max(med_len, 1e-12)

    # Triangle edge lengths
    a = np.linalg.norm(p1 - p2, axis=1)
    b = np.linalg.norm(p2 - p0, axis=1)
    c = np.linalg.norm(p0 - p1, axis=1)

    # Triangle area A = |dbl_area|/2; circumradius R = a*b*c/(4A) = a*b*c / (2*|dbl_area|)
    # 4A in denominator shortcut needs 2*|dbl_area|
    A2 = 2.0 * np.abs(dbl_area)
    with np.errstate(divide='ignore', invalid='ignore'):
        R = (a * b * c) / np.maximum(A2, 1e-300)   # = a*b*c / (2*|dbl_area|)
    alpha_mask = R > alpha_len                     # True => drop (too large)

    mask = base_mask | alpha_mask

    # If everything is masked (overly strict alpha), relax to base mask only
    if np.all(mask):
        mask = base_mask

    tri.set_mask(mask)
    return tri


def plot_contour_triang(xy, values, *, levels=21, vmin=None, vmax=None, cmap="jet",
                        title=None, savepath: Path | None = None):
    fig, ax = plt.subplots(figsize=(7, 5))
    tri = triangulate_masked(xy)
    h = ax.tricontourf(tri, values, levels=levels,
                       cmap=cmap, vmin=vmin, vmax=vmax)
    plt.colorbar(h, ax=ax, fraction=0.04)
    ax.set_aspect("equal", adjustable="box")
    ax.axes.get_xaxis().set_visible(False)
    ax.axes.get_yaxis().set_visible(False)
    if title:
        ax.set_title(title)
    plt.tight_layout()
    if savepath:
        plt.savefig(savepath, dpi=200)
        print(f"✓ gespeichert: {savepath}")
        plt.close()
    else:
        plt.show()


def quiver_overlay_on_current_axes(xy, u, v, step_max=500):
    n = len(xy)
    step = max(1, n // step_max)
    sel = slice(0, n, step)
    ax = plt.gca()
    ax.quiver(xy[sel, 0], xy[sel, 1], u[sel], v[sel],
              angles="xy", scale_units="xy", scale=1)

# ------------------------------- Main --------------------------------


def main():
    ap = argparse.ArgumentParser(
        description="Plot NPZ/VTK (2D) mit KDE/Contour/Scatter.")
    ap.add_argument("file", type=Path, help="out_data.npz oder beam.vtk")
    ap.add_argument("--fields", nargs="*", default=["u", "v", "uy", "ux", "sigxy", "sigxx", "sigyy", "umag"],
                    help="Felder, die geplottet werden sollen.")

    ap.add_argument("--mode", choices=["kde", "contour", "scatter"], default="contour",
                    help="Darstellungsmodus (Standard: kde)")

    ap.add_argument("--title", type=str, default=None)

    # KDE options
    ap.add_argument("--bandwidth", default="auto",
                    help="Bandbreite h (z.B. 0.03) oder 'auto' (Scott). In selben Einheiten wie x/y.")
    ap.add_argument("--grid-res", type=int, default=200,
                    help="Grid-Auflösung für KDE (N x N).")
    ap.add_argument("--kde-plot", choices=["imshow", "contourf"], default="imshow",
                    help="Darstellung des KDE-Ergebnisses.")
    ap.add_argument("--padding", type=float, default=0.02,
                    help="Rand (relativ) um das Bounding-Box bei KDE.")

    # Common viz options
    ap.add_argument("--levels", default="1000",
                    help="Levels (bei contour/contourf): Anzahl oder Komma-Liste.")
    ap.add_argument("--vmin", type=float, default=None)

    ap.add_argument("--vmax", type=float, default=None)
    ap.add_argument("--cmap", default="jet")
    ap.add_argument("--point-size", type=float, default=5.0)
    ap.add_argument("--quiver", action="store_true")
    ap.add_argument("--save", action="store_true")
    ap.add_argument("--outdir", type=Path, default=Path("figs"))

    args = ap.parse_args()

    xy, fields = load_any(args.file)
    print("Verfügbare Felder:", ", ".join(sorted(fields.keys())))

    if args.save:
        args.outdir.mkdir(parents=True, exist_ok=True)

    # Displacement keys für Quiver
    disp_x_key = "u" if "u" in fields else ("ux" if "ux" in fields else None)
    disp_y_key = "v" if "v" in fields else ("uy" if "uy" in fields else None)

    def parse_levels(s):
        if isinstance(s, (int, float)):
            return int(s)
        s = str(s).strip()
        if "," in s:
            return [float(x) for x in s.split(",")]
        try:
            return int(s)
        except ValueError:
            return 21

    levels = parse_levels(args.levels)

    for f in args.fields:
        if f not in fields:
            print(f"⚠ Feld '{f}' nicht gefunden, überspringe.")
            continue

        vals = np.asarray(fields[f]).squeeze()
        if vals.shape[0] != xy.shape[0]:
            print(
                f"⚠ Größe passt nicht für Feld '{f}' (len(values)={len(vals)} vs len(xy)={len(xy)}), überspringe.")
            continue

        title = args.title
        savepath = (
            args.outdir / f"{args.file.stem}_{f}.png") if args.save else None

        if args.mode == "kde":
            X, Y, Z, extent, h = kde_regress_grid(
                xy, vals, bandwidth=args.bandwidth, grid_res=args.grid_res, padding=args.padding
            )
            plot_kde(X, Y, Z, extent,
                     mode=args.kde_plot, cmap=args.cmap,
                     vmin=args.vmin, vmax=args.vmax,
                     levels=levels if isinstance(levels, int) else 21,
                     title=title, savepath=savepath)
            if args.quiver and disp_x_key and disp_y_key and not args.save:
                quiver_overlay_on_current_axes(xy, np.asarray(
                    fields[disp_x_key]), np.asarray(fields[disp_y_key]))
                plt.title((title or f) + " + quiver (h={:.3g})".format(h))
                plt.show()
            elif args.quiver and disp_x_key and disp_y_key and args.save:
                qpath = args.outdir / f"{args.file.stem}_{f}_quiver.png"
                plot_kde(X, Y, Z, extent,
                         mode=args.kde_plot, cmap=args.cmap,
                         vmin=args.vmin, vmax=args.vmax,
                         levels=levels if isinstance(levels, int) else 21,
                         title=(title or f) + " + quiver", savepath=None)
                quiver_overlay_on_current_axes(xy, np.asarray(
                    fields[disp_x_key]), np.asarray(fields[disp_y_key]))
                plt.tight_layout()
                plt.savefig(qpath, dpi=200)
                print(f"✓ gespeichert: {qpath}")
                plt.close()

        elif args.mode == "contour":
            plot_contour_triang(xy, vals, levels=levels if isinstance(levels, int) else levels,
                                vmin=args.vmin, vmax=args.vmax, cmap=args.cmap,
                                title=title, savepath=savepath)
            if args.quiver and disp_x_key and disp_y_key and not args.save:
                quiver_overlay_on_current_axes(xy, np.asarray(
                    fields[disp_x_key]), np.asarray(fields[disp_y_key]))
                plt.title((title or f) + " + quiver")
                plt.show()

        else:  # scatter
            plot_scatter(xy, vals, s=args.point_size,
                         cmap=args.cmap, title=title, savepath=savepath)
            if args.quiver and disp_x_key and disp_y_key and not args.save:
                quiver_overlay_on_current_axes(xy, np.asarray(
                    fields[disp_x_key]), np.asarray(fields[disp_y_key]))
                plt.title((title or f) + " + quiver")
                plt.show()


if __name__ == "__main__":
    main()
