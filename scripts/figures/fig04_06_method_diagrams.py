"""Reproduce Fig. 4 (region&conv.jpg) & Fig. 6 (post_process_vert.jpg) clean vector diagrams."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np


def render_fig04(out_path: Path) -> None:
    """Plot Fig. 4: (a) R=5 regional Hausdorff window; (b) W_gc and W_fair erosion kernels."""
    fig = plt.figure(figsize=(13, 5.2))

    # Panel (a): Regional Hausdorff R=5 schematic
    ax = fig.add_subplot(1, 2, 1)
    n = 9
    for shift_x, label in [(0.0, "Optimized Grid y"), (11.5, "Input Grid x")]:
        for r in range(n):
            for c in range(n):
                is_nbd = (shift_x == 0.0) and (2 <= r <= 6) and (2 <= c <= 6)
                is_center = (r == 4) and (c == 4)
                fc = "#FF3B30" if is_center else ("#5AC8FA" if is_nbd else "#F2F4F7")
                rect = patches.Rectangle((shift_x + c, r), 0.92, 0.92, facecolor=fc, edgecolor="#8E9BAE", lw=0.8)
                ax.add_patch(rect)
        ax.text(shift_x + 4.5, -0.8, label, ha="center", va="center", fontsize=11, fontweight="bold")

    # R=5 bracket around blue window
    box = patches.Rectangle((1.95, 1.95), 5.02, 5.02, fill=False, edgecolor="#0055D4", lw=2.2, linestyle="--")
    ax.add_patch(box)
    ax.text(4.45, 7.45, "Nbd(i,j), R = 5", ha="center", color="#0055D4", fontsize=10, fontweight="bold")
    ax.annotate(
        "", xy=(4.46, 4.46), xytext=(15.96, 4.46),
        arrowprops=dict(arrowstyle="<->", color="#D70015", lw=1.8, connectionstyle="arc3,rad=-0.22"),
    )
    ax.text(10.2, 6.2, r"$d_{ij}=\min_{(u,v)\in Nbd(i,j)}\|x(i,j)-y(u,v)\|$", ha="center", fontsize=9.5)
    ax.set_xlim(-0.5, 21.0)
    ax.set_ylim(-1.4, 9.6)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("(a) Regional Proximity Neighborhood (R = 5)", fontsize=11, fontweight="bold")

    # Panel (b): 3x3 Erosion Kernels W_gc and W_fair
    ax2 = fig.add_subplot(1, 2, 2)
    w_gc = np.array([[1, 1, 0], [1, 1, 1], [0, 1, 1]], dtype=int)
    w_fair = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=int)

    for shift_x, mat, title in [(0.0, w_gc, r"$W_{gc}$ (7-point curvature stencil)"), (4.5, w_fair, r"$W_{fair}$ (5-point Laplacian stencil)")]:
        for r in range(3):
            for c in range(3):
                val = mat[2 - r, c]
                is_c = (r == 1 and c == 1)
                fc = "#FF9500" if is_c else ("#4A90E2" if val else "#FFFFFF")
                rect = patches.Rectangle((shift_x + c, r), 0.94, 0.94, facecolor=fc, edgecolor="#333333", lw=1.2)
                ax2.add_patch(rect)
                ax2.text(shift_x + c + 0.47, r + 0.47, str(int(val)), ha="center", va="center", fontsize=12, fontweight="bold",
                         color="white" if val else "#999999")
        ax2.text(shift_x + 1.45, -0.55, title, ha="center", va="center", fontsize=10.5, fontweight="bold")

    ax2.set_xlim(-0.5, 8.0)
    ax2.set_ylim(-1.1, 3.4)
    ax2.set_aspect("equal")
    ax2.axis("off")
    ax2.set_title("(b) Morphological Erosion Kernels", fontsize=11, fontweight="bold")

    fig.tight_layout()
    fig.savefig(str(out_path), dpi=220)
    plt.close(fig)


def render_fig06(out_path: Path) -> None:
    """Plot Fig. 6: Post-processing vertex classification (slit seam, 1-ring neighbor, interior)."""
    fig, ax = plt.subplots(figsize=(7.5, 5.8))
    nx, ny = 9, 7
    xs, ys = np.meshgrid(np.arange(nx), np.arange(ny))
    pts = np.stack([xs.ravel(), ys.ravel()], axis=-1).astype(float)
    # Slight organic curvature offset
    pts[:, 1] += 0.18 * np.sin(pts[:, 0] * 0.6)

    tris = []
    for r in range(ny - 1):
        for c in range(nx - 1):
            a = r * nx + c
            b = a + 1
            c_idx = (r + 1) * nx + c + 1
            d = (r + 1) * nx + c
            tris.append([a, b, c_idx])
            tris.append([a, c_idx, d])
    tris = np.asarray(tris)
    ax.triplot(pts[:, 0], pts[:, 1], tris, color="#9AA5B4", lw=0.9, zorder=1)

    # Highlight a Y-shaped / cross internal slit seam
    seam_edges = [(3 * nx + 1, 3 * nx + 2), (3 * nx + 2, 3 * nx + 3), (3 * nx + 3, 3 * nx + 4),
                  (3 * nx + 4, 2 * nx + 5), (3 * nx + 4, 4 * nx + 5), (4 * nx + 5, 4 * nx + 6)]
    seam_verts = sorted({u for e in seam_edges for u in e})
    for u, v in seam_edges:
        ax.plot([pts[u, 0], pts[v, 0]], [pts[u, 1], pts[v, 1]], color="#111111", lw=3.0, zorder=3)

    # Find 1-ring neighbors around seam vertices
    nbrs = set()
    for t in tris:
        st = set(map(int, t))
        if st & set(seam_verts):
            nbrs.update(st)
    ring1 = sorted(nbrs - set(seam_verts))
    interior = sorted(set(range(len(pts))) - set(seam_verts) - set(ring1))

    ax.scatter(pts[interior, 0], pts[interior, 1], c="#5AC8FA", s=55, zorder=4, label="Patch interior vertices (Sec. 3.5.2)")
    ax.scatter(pts[ring1, 0], pts[ring1, 1], c="#34C759", s=70, zorder=4, label="1-ring vertices around slit")
    ax.scatter(pts[seam_verts, 0], pts[seam_verts, 1], c="#FF3B30", s=90, zorder=5, label="Slit / seam boundary vertices (Sec. 3.5.1)")

    ax.legend(loc="upper right", frameon=True, fontsize=9.5)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("Post-Processing Vertex Classification (Fig. 6)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(str(out_path), dpi=220)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Reproduce Fig. 4 & Fig. 6 method diagrams.")
    parser.add_argument("--output-dir", type=str, default=str(Path(__file__).resolve().parent.parent.parent / "outputs" / "fig04_06"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    render_fig04(out_dir / "fig04_region_and_kernels.png")
    render_fig06(out_dir / "fig06_postprocess_verts.png")
    print(f"Saved Fig. 4 & Fig. 6 diagrams to {out_dir}")


if __name__ == "__main__":
    main()
