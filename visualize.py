import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import Normalize
from matplotlib import cm


def _count_leaves(node):
    """Count leaf nodes in the subtree (determines horizontal width)."""
    if node.is_leaf:
        return 1
    return _count_leaves(node.left) + _count_leaves(node.right)


def _get_max_depth(node):
    """Get the maximum depth in the subtree."""
    if node.is_leaf:
        return node.depth
    return max(_get_max_depth(node.left), _get_max_depth(node.right))


def _compute_positions(node, x_offset, positions, x_gap=1.0, y_gap=1.5):
    """Assign (x, y) positions to each node recursively.

    Leaves each get 1 unit of horizontal space. Internal nodes
    are centered over their children.
    """
    if node.is_leaf:
        x = x_offset + 0.5 * x_gap
        y = -node.depth * y_gap
        positions[id(node)] = (x, y)
        return x_gap  # width consumed

    left_width = _compute_positions(node.left, x_offset, positions,
                                    x_gap, y_gap)
    right_width = _compute_positions(node.right, x_offset + left_width,
                                     positions, x_gap, y_gap)

    # Center parent over children
    left_x = positions[id(node.left)][0]
    right_x = positions[id(node.right)][0]
    x = (left_x + right_x) / 2
    y = -node.depth * y_gap
    positions[id(node)] = (x, y)

    return left_width + right_width


def _get_split_label(node):
    """Format the split criteria text for a node."""
    if node.is_leaf:
        return f"Leaf (predict: {node.predicted_class})"
    if node.is_numerical:
        return f"{node.feature} <= {node.threshold:.2f}"
    else:
        cats = ", ".join(str(c) for c in sorted(node.categories_left))
        return f"{node.feature} in {{{cats}}}"


def _get_node_text(node):
    """Build the full multi-line label for a node box."""
    lines = [_get_split_label(node)]
    lines.append(f"Samples: {node.n_samples:,} ({node.pct_of_total_samples:.1f}%)")
    lines.append(f"Bads: {node.n_bads:,} ({node.pct_of_total_bads:.1f}% of total)")
    lines.append(f"Bad Rate: {node.bad_rate:.1f}%")
    return "\n".join(lines)


def plot_tree(tree, figsize=None, fontsize=8, save_path=None):
    """Render the decision tree as a matplotlib figure.

    Parameters
    ----------
    tree : ChiSquareDecisionTree (fitted)
    figsize : tuple or None (auto-computed)
    fontsize : int
    save_path : str or None — if provided, saves the figure to this path

    Returns
    -------
    matplotlib.figure.Figure
    """
    root = tree.root
    n_leaves = _count_leaves(root)
    max_depth = _get_max_depth(root)

    x_gap = 2.8
    y_gap = 2.2

    positions = {}
    _compute_positions(root, 0, positions, x_gap=x_gap, y_gap=y_gap)

    if figsize is None:
        fig_w = max(n_leaves * x_gap + 2, 12)
        fig_h = max((max_depth + 1) * y_gap + 2, 6)
        figsize = (fig_w, fig_h)

    fig, ax = plt.subplots(1, 1, figsize=figsize)

    # Color mapping based on bad rate
    all_bad_rates = []
    _collect_bad_rates(root, all_bad_rates)
    if len(set(all_bad_rates)) > 1:
        norm = Normalize(vmin=min(all_bad_rates), vmax=max(all_bad_rates))
    else:
        norm = Normalize(vmin=0, vmax=max(max(all_bad_rates), 1))
    cmap = cm.get_cmap("RdYlGn_r")

    box_w = x_gap * 0.85
    box_h = y_gap * 0.6

    _draw_node(ax, root, positions, cmap, norm, fontsize, box_w, box_h)

    ax.set_xlim(-1, n_leaves * x_gap + 1)
    ax.set_ylim(-(max_depth + 1) * y_gap, y_gap * 0.5)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("Chi-Square Decision Tree", fontsize=fontsize + 4,
                 fontweight="bold", pad=20)

    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight",
                    facecolor="white", edgecolor="none")

    return fig


def _collect_bad_rates(node, rates):
    rates.append(node.bad_rate)
    if not node.is_leaf:
        _collect_bad_rates(node.left, rates)
        _collect_bad_rates(node.right, rates)


def _draw_node(ax, node, positions, cmap, norm, fontsize, box_w, box_h):
    """Draw a node box and edges to children."""
    x, y = positions[id(node)]

    # Node color
    rgba = cmap(norm(node.bad_rate))
    # Determine text color for readability
    brightness = 0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2]
    text_color = "white" if brightness < 0.5 else "black"

    # Draw box
    rect = mpatches.FancyBboxPatch(
        (x - box_w / 2, y - box_h / 2),
        box_w, box_h,
        boxstyle="round,pad=0.05",
        facecolor=rgba,
        edgecolor="gray",
        linewidth=1.2,
    )
    ax.add_patch(rect)

    # Node text
    text = _get_node_text(node)
    ax.text(x, y, text, ha="center", va="center",
            fontsize=fontsize, color=text_color,
            fontfamily="monospace", linespacing=1.4)

    # Draw edges to children
    if not node.is_leaf:
        for child, label in [(node.left, "Yes"), (node.right, "No")]:
            cx, cy = positions[id(child)]
            ax.annotate(
                "", xy=(cx, cy + box_h / 2), xytext=(x, y - box_h / 2),
                arrowprops=dict(arrowstyle="-", color="gray", lw=1.0),
            )
            # Edge label
            mid_x = (x + cx) / 2
            mid_y = (y - box_h / 2 + cy + box_h / 2) / 2
            ax.text(mid_x, mid_y, label, fontsize=fontsize - 1,
                    ha="center", va="center", color="dimgray",
                    bbox=dict(boxstyle="round,pad=0.15", fc="white",
                              ec="none", alpha=0.8))

            _draw_node(ax, child, positions, cmap, norm, fontsize,
                       box_w, box_h)


def print_tree(tree):
    """Print the tree structure to the console."""
    _print_node(tree.root, indent="")


def _print_node(node, indent):
    label = _get_split_label(node)
    stats = (f"[n={node.n_samples:,}, bads={node.n_bads:,}, "
             f"bad_rate={node.bad_rate:.1f}%, "
             f"%samples={node.pct_of_total_samples:.1f}%, "
             f"%bads={node.pct_of_total_bads:.1f}%]")
    print(f"{indent}{label}  {stats}")

    if not node.is_leaf:
        print(f"{indent}  Yes ->")
        _print_node(node.left, indent + "    ")
        print(f"{indent}  No  ->")
        _print_node(node.right, indent + "    ")
