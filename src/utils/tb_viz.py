import matplotlib.pyplot as plt
import torch

def plot_skeleton_pair(gt_j, pred_j, skeleton_edges, title="GT (blue) vs Pred (red)"):
    """
    gt_j, pred_j: (J, 3) tensors
    skeleton_edges: list of (i, j)
    """
    fig = plt.figure(figsize=(4, 4))
    ax = fig.add_subplot(111, projection="3d")

    for (i, j) in skeleton_edges:
        ax.plot(
            [gt_j[i, 0], gt_j[j, 0]],
            [gt_j[i, 1], gt_j[j, 1]],
            [gt_j[i, 2], gt_j[j, 2]],
            color="blue",
        )
        ax.plot(
            [pred_j[i, 0], pred_j[j, 0]],
            [pred_j[i, 1], pred_j[j, 1]],
            [pred_j[i, 2], pred_j[j, 2]],
            color="red",
        )

    ax.set_title(title)
    ax.set_axis_off()
    ax.view_init(elev=15, azim=60)

    fig.tight_layout()
    return fig
