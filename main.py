"""
╔══════════════════════════════════════════════════════════════════╗
║   Matrix-Based Shear, Rotation & Reflection Transformations      ║
║   in Computer Graphics                                           ║
║   ─────────────────────────────────────────────────────────────  ║
║   An interactive visualization system for 2D geometric          ║
║   transformations using matrix algebra.                          ║
╚══════════════════════════════════════════════════════════════════╝
"""

import tkinter as tk
from tkinter import ttk, messagebox
import numpy as np
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.animation import FuncAnimation
from matplotlib.patches import FancyArrowPatch
import matplotlib.gridspec as gridspec
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
# COLOUR PALETTE  (dark-engineering theme)
# ─────────────────────────────────────────────────────────────────────────────
BG_DARK      = "#0d1117"   # window background
BG_PANEL     = "#161b22"   # side-panel background
BG_CARD      = "#1c2128"   # card / frame background
ACCENT_BLUE  = "#58a6ff"   # original shape colour
ACCENT_RED   = "#f85149"   # transformed shape colour
ACCENT_GREEN = "#3fb950"   # path / intermediate colour
ACCENT_YEL   = "#e3b341"   # matrix highlight
TEXT_MAIN    = "#e6edf3"   # primary text
TEXT_DIM     = "#8b949e"   # secondary text
BORDER       = "#30363d"   # border colour
BTN_PRIMARY  = "#238636"   # primary button
BTN_DANGER   = "#da3633"   # danger / reset button
BTN_INFO     = "#1f6feb"   # info button
GRAPH_BG     = "#0d1117"   # matplotlib axes background
GRID_CLR     = "#21262d"   # grid line colour
AXIS_CLR     = "#30363d"   # axis colour

# ─────────────────────────────────────────────────────────────────────────────
# SHAPE DEFINITIONS  (homogeneous 2-D coordinates  [x, y, 1])
# ─────────────────────────────────────────────────────────────────────────────
SHAPES = {
    "Triangle": np.array([
        [0, 0, 1],
        [2, 0, 1],
        [1, 2, 1],
    ], dtype=float),

    "Square": np.array([
        [-1, -1, 1],
        [ 1, -1, 1],
        [ 1,  1, 1],
        [-1,  1, 1],
    ], dtype=float),

    "Pentagon": np.array([
        [0,        1.5,    1],
        [1.4266,   0.4635, 1],
        [0.8817,  -1.2135, 1],
        [-0.8817, -1.2135, 1],
        [-1.4266,  0.4635, 1],
    ], dtype=float),

    "Arrow": np.array([
        [0,    1,   1],
        [0.5,  0,   1],
        [0.2,  0,   1],
        [0.2, -1,   1],
        [-0.2,-1,   1],
        [-0.2, 0,   1],
        [-0.5, 0,   1],
    ], dtype=float),

    "Custom": np.array([
        [0,   1.5, 1],
        [1,   0.5, 1],
        [1.5,-0.5, 1],
        [0,  -1,   1],
        [-1.5,-0.5,1],
        [-1,  0.5, 1],
    ], dtype=float),
}


# ─────────────────────────────────────────────────────────────────────────────
# MATRIX FACTORY
# ─────────────────────────────────────────────────────────────────────────────

def make_rotation_matrix(angle_deg: float) -> np.ndarray:
    """Return 3×3 homogeneous rotation matrix for `angle_deg` degrees."""
    θ = np.radians(angle_deg)
    c, s = np.cos(θ), np.sin(θ)
    return np.array([
        [c, -s, 0],
        [s,  c, 0],
        [0,  0, 1],
    ])


def make_shear_matrix(sx: float, sy: float) -> np.ndarray:
    """Return 3×3 homogeneous shear matrix."""
    return np.array([
        [1,  sx, 0],
        [sy, 1,  0],
        [0,  0,  1],
    ])


def make_reflection_matrix(axis: str) -> np.ndarray:
    """Return 3×3 homogeneous reflection matrix.

    axis : 'x'   → reflect across X-axis
           'y'   → reflect across Y-axis
           'y=x' → reflect across the line y = x
    """
    if axis == "x":
        return np.array([[1, 0, 0], [0, -1, 0], [0, 0, 1]], dtype=float)
    if axis == "y":
        return np.array([[-1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=float)
    if axis == "y=x":
        return np.array([[0, 1, 0], [1, 0, 0], [0, 0, 1]], dtype=float)
    raise ValueError(f"Unknown reflection axis: {axis}")


def combine_matrices(*matrices: np.ndarray) -> np.ndarray:
    """Multiply a sequence of transformation matrices (left-to-right order)."""
    result = np.eye(3)
    for M in matrices:
        result = M @ result
    return result


# ─────────────────────────────────────────────────────────────────────────────
# SHAPE UTILITIES
# ─────────────────────────────────────────────────────────────────────────────

def apply_transformation(shape: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Apply a 3×3 matrix to an (N,3) array of homogeneous 2-D points."""
    return (matrix @ shape.T).T


def get_closed_xy(shape: np.ndarray):
    """Return x and y arrays with the first point repeated to close the polygon."""
    pts = np.vstack([shape, shape[0]])
    return pts[:, 0], pts[:, 1]


def interpolate_shapes(src: np.ndarray, dst: np.ndarray, t: float) -> np.ndarray:
    """Linear interpolation between two shapes at parameter t ∈ [0,1]."""
    return src * (1 - t) + dst * t


# ─────────────────────────────────────────────────────────────────────────────
# MAIN APPLICATION
# ─────────────────────────────────────────────────────────────────────────────

class MatrixTransformApp:
    """Interactive GUI application for 2-D matrix transformations."""

    # ── construction ──────────────────────────────────────────────────────────

    def __init__(self, root: tk.Tk):
        self.root = root
        self._configure_root()

        # state
        self.shape_name      = tk.StringVar(value="Triangle")
        self.rot_angle       = tk.DoubleVar(value=0.0)
        self.shear_x         = tk.DoubleVar(value=0.0)
        self.shear_y         = tk.DoubleVar(value=0.0)
        self.show_path       = tk.BooleanVar(value=True)
        self.show_coords     = tk.BooleanVar(value=True)
        self.reflection_axis = None          # None or 'x' / 'y' / 'y=x'
        self.animation       = None
        self.anim_running    = False
        self.custom_pts      = None          # custom polygon override

        # build UI
        self._build_layout()
        self._init_figure()
        self._attach_traces()

        # initial draw
        self._refresh()

    # ── root / window setup ───────────────────────────────────────────────────

    def _configure_root(self):
        self.root.title("Matrix Transformations — Computer Graphics Visualizer")
        self.root.configure(bg=BG_DARK)
        self.root.geometry("1480x880")
        self.root.minsize(1200, 720)
        self._apply_ttk_theme()

    def _apply_ttk_theme(self):
        style = ttk.Style()
        style.theme_use("clam")

        style.configure(".", background=BG_DARK, foreground=TEXT_MAIN,
                        font=("Consolas", 10))
        style.configure("TFrame",  background=BG_DARK)
        style.configure("Card.TFrame", background=BG_CARD,
                        relief="flat", borderwidth=1)
        style.configure("TLabel",  background=BG_DARK, foreground=TEXT_MAIN)
        style.configure("Dim.TLabel", background=BG_CARD, foreground=TEXT_DIM,
                        font=("Consolas", 9))
        style.configure("Title.TLabel", background=BG_DARK,
                        foreground=ACCENT_BLUE, font=("Consolas", 13, "bold"))
        style.configure("Section.TLabel", background=BG_CARD,
                        foreground=ACCENT_YEL, font=("Consolas", 10, "bold"))
        style.configure("Matrix.TLabel", background=BG_CARD,
                        foreground=ACCENT_GREEN, font=("Courier New", 10))
        style.configure("Coord.TLabel", background=BG_CARD,
                        foreground=TEXT_MAIN, font=("Courier New", 9))
        style.configure("TScale",  background=BG_CARD,
                        troughcolor=BORDER, sliderlength=18)
        style.configure("TCombobox", fieldbackground=BG_CARD,
                        background=BG_CARD, foreground=TEXT_MAIN,
                        selectbackground=BTN_INFO)
        style.map("TCombobox",
                  fieldbackground=[("readonly", BG_CARD)],
                  foreground=[("readonly", TEXT_MAIN)])
        style.configure("TCheckbutton", background=BG_CARD,
                        foreground=TEXT_MAIN)

    # ── layout ────────────────────────────────────────────────────────────────

    def _build_layout(self):
        # ── header bar
        hdr = tk.Frame(self.root, bg=BG_PANEL, height=54)
        hdr.pack(fill="x", side="top")
        hdr.pack_propagate(False)

        tk.Label(hdr, text="⬡  MATRIX TRANSFORMATION VISUALIZER",
                 bg=BG_PANEL, fg=ACCENT_BLUE,
                 font=("Consolas", 14, "bold")).pack(side="left", padx=20, pady=12)
        tk.Label(hdr,
                 text="2D Computer Graphics  ·  Rotation · Shear · Reflection",
                 bg=BG_PANEL, fg=TEXT_DIM,
                 font=("Consolas", 10)).pack(side="left", padx=10, pady=12)

        # ── main body
        body = tk.Frame(self.root, bg=BG_DARK)
        body.pack(fill="both", expand=True, padx=10, pady=(0, 8))

        # left panel (controls) — fixed width, never shrinks
        self.left_panel = tk.Frame(body, bg=BG_DARK, width=360)
        self.left_panel.pack(side="left", fill="y", padx=(0, 6))
        self.left_panel.pack_propagate(False)

        # right panel (graph + matrix)
        right = tk.Frame(body, bg=BG_DARK)
        right.pack(side="left", fill="both", expand=True)

        # graph frame
        self.graph_frame = tk.Frame(right, bg=BG_DARK)
        self.graph_frame.pack(fill="both", expand=True)

        # bottom info bar
        self.info_frame = tk.Frame(right, bg=BG_PANEL, height=36)
        self.info_frame.pack(fill="x", side="bottom")
        self.info_frame.pack_propagate(False)
        self.status_var = tk.StringVar(value="Ready  ·  Select a shape and adjust controls")
        tk.Label(self.info_frame, textvariable=self.status_var,
                 bg=BG_PANEL, fg=TEXT_DIM,
                 font=("Consolas", 9)).pack(side="left", padx=12, pady=8)

        self._build_controls()

    def _build_controls(self):
        p = self.left_panel

        # ── title
        ttk.Label(p, text="CONTROLS", style="Title.TLabel").pack(pady=(10, 4), padx=10, anchor="w")

        # scrollable canvas inside left panel
        canvas_scroll = tk.Canvas(p, bg=BG_DARK, highlightthickness=0)
        scrollbar     = ttk.Scrollbar(p, orient="vertical", command=canvas_scroll.yview)
        self.ctrl_frame = tk.Frame(canvas_scroll, bg=BG_DARK)

        # keep the inner frame exactly as wide as the canvas viewport
        def _on_canvas_configure(event):
            canvas_scroll.itemconfig(_win_id, width=event.width)
        def _on_frame_configure(event):
            canvas_scroll.configure(scrollregion=canvas_scroll.bbox("all"))

        self.ctrl_frame.bind("<Configure>", _on_frame_configure)

        _win_id = canvas_scroll.create_window((0, 0), window=self.ctrl_frame,
                                              anchor="nw")
        canvas_scroll.bind("<Configure>", _on_canvas_configure)
        canvas_scroll.configure(yscrollcommand=scrollbar.set)
        canvas_scroll.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

        canvas_scroll.bind_all("<MouseWheel>",
            lambda e: canvas_scroll.yview_scroll(-1*(e.delta//120), "units"))

        f = self.ctrl_frame   # shorthand

        # ── Shape Selection ───────────────────────────────────────────────────
        self._card_label(f, "▸ SHAPE SELECTION")

        card = self._card(f)
        ttk.Label(card, text="Select Shape:", style="Dim.TLabel").pack(anchor="w", padx=8, pady=(6, 2))
        cb = ttk.Combobox(card, textvariable=self.shape_name,
                          values=list(SHAPES.keys()), state="readonly", width=28)
        cb.pack(padx=8, pady=(0, 6), fill="x")
        cb.bind("<<ComboboxSelected>>", lambda e: self._on_shape_change())

        self._btn(card, "✏  Enter Custom Coordinates",
                  BTN_INFO, self._open_custom_dialog)

        # ── Rotation ──────────────────────────────────────────────────────────
        self._card_label(f, "▸ ROTATION")
        card = self._card(f)
        self.rot_val_lbl = ttk.Label(card, text="Angle: 0.0°", style="Dim.TLabel")
        self.rot_val_lbl.pack(anchor="w", padx=8, pady=(6, 2))
        ttk.Scale(card, variable=self.rot_angle,
                  from_=0, to=360, orient="horizontal",
                  command=lambda v: self._update_label(
                      self.rot_val_lbl, f"Angle: {float(v):.1f}°")).pack(
                  fill="x", padx=8, pady=(0, 8))

        # ── Shear ─────────────────────────────────────────────────────────────
        self._card_label(f, "▸ SHEAR")
        card = self._card(f)
        self.shx_lbl = ttk.Label(card, text="Shear X: 0.00", style="Dim.TLabel")
        self.shx_lbl.pack(anchor="w", padx=8, pady=(6, 2))
        ttk.Scale(card, variable=self.shear_x,
                  from_=-2, to=2, orient="horizontal",
                  command=lambda v: self._update_label(
                      self.shx_lbl, f"Shear X: {float(v):.2f}")).pack(
                  fill="x", padx=8, pady=(0, 4))

        self.shy_lbl = ttk.Label(card, text="Shear Y: 0.00", style="Dim.TLabel")
        self.shy_lbl.pack(anchor="w", padx=8, pady=(2, 2))
        ttk.Scale(card, variable=self.shear_y,
                  from_=-2, to=2, orient="horizontal",
                  command=lambda v: self._update_label(
                      self.shy_lbl, f"Shear Y: {float(v):.2f}")).pack(
                  fill="x", padx=8, pady=(0, 8))

        # ── Reflection ────────────────────────────────────────────────────────
        self._card_label(f, "▸ REFLECTION")
        card = self._card(f)
        for label, axis in [("Reflect X-axis (y→−y)",  "x"),
                             ("Reflect Y-axis (x→−x)",  "y"),
                             ("Reflect y = x  (swap)",  "y=x")]:
            self._btn(card, label, BTN_INFO,
                      lambda a=axis: self._apply_reflection(a))

        # ── Animation ─────────────────────────────────────────────────────────
        self._card_label(f, "▸ ANIMATION")
        card = self._card(f)
        self.anim_btn = self._btn(card, "▶  Animate Transformation",
                                  BTN_PRIMARY, self._toggle_animation,
                                  ret=True)
        self._btn(card, "⟳  Reset All",
                  BTN_DANGER, self._reset)

        # ── Display Options ───────────────────────────────────────────────────
        self._card_label(f, "▸ DISPLAY OPTIONS")
        card = self._card(f)
        ttk.Checkbutton(card, text="Show Transformation Path",
                        variable=self.show_path,
                        command=self._refresh).pack(anchor="w", padx=8, pady=4)
        ttk.Checkbutton(card, text="Show Vertex Coordinates",
                        variable=self.show_coords,
                        command=self._refresh).pack(anchor="w", padx=8, pady=(0, 8))

        # ── Matrix Display ────────────────────────────────────────────────────
        self._card_label(f, "▸ CURRENT MATRIX")
        self.matrix_card = self._card(f)
        self.matrix_labels = []
        for r in range(3):
            row_frame = tk.Frame(self.matrix_card, bg=BG_CARD)
            row_frame.pack(pady=1, anchor="center")
            row_lbl = []
            for c in range(3):
                lbl = tk.Label(row_frame, text=" 0.000 ",
                               bg="#1a2332", fg=ACCENT_GREEN,
                               font=("Courier New", 10, "bold"),
                               relief="flat", bd=0, padx=4, pady=2,
                               width=9)
                lbl.pack(side="left", padx=2)
                row_lbl.append(lbl)
            self.matrix_labels.append(row_lbl)

        # ── Coordinates Panel ─────────────────────────────────────────────────
        self._card_label(f, "▸ VERTEX COORDINATES")
        self.coord_card = self._card(f)
        self.coord_text = tk.Text(self.coord_card, bg=BG_CARD, fg=TEXT_MAIN,
                                  font=("Courier New", 8), height=10,
                                  relief="flat", bd=0, wrap="none",
                                  insertbackground=TEXT_MAIN)
        self.coord_text.pack(fill="both", padx=6, pady=6)
        self.coord_text.config(state="disabled")

        # bottom padding
        tk.Frame(f, bg=BG_DARK, height=20).pack()

    # ── UI helpers ────────────────────────────────────────────────────────────

    def _card(self, parent) -> tk.Frame:
        card = tk.Frame(parent, bg=BG_CARD, bd=0,
                        highlightbackground=BORDER, highlightthickness=1)
        card.pack(fill="x", padx=8, pady=3)
        return card

    def _card_label(self, parent, text: str):
        tk.Label(parent, text=text, bg=BG_DARK,
                 fg=ACCENT_YEL, font=("Consolas", 9, "bold")).pack(
                 anchor="w", padx=10, pady=(10, 1))

    def _btn(self, parent, text, color, cmd, ret=False):
        btn = tk.Button(parent, text=text, bg=color, fg="white",
                        font=("Consolas", 9, "bold"),
                        activebackground=color, activeforeground="white",
                        relief="flat", bd=0, cursor="hand2",
                        padx=6, pady=5, command=cmd)
        btn.pack(fill="x", padx=6, pady=3)
        if ret:
            return btn

    @staticmethod
    def _update_label(lbl: ttk.Label, text: str):
        lbl.config(text=text)

    # ── matplotlib figure ─────────────────────────────────────────────────────

    def _init_figure(self):
        self.fig = plt.Figure(figsize=(9, 7), dpi=100, facecolor=GRAPH_BG)

        gs = gridspec.GridSpec(1, 1, figure=self.fig)
        self.ax = self.fig.add_subplot(gs[0])
        self._style_axes(self.ax)

        self.canvas = FigureCanvasTkAgg(self.fig, master=self.graph_frame)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        self.canvas.mpl_connect("button_press_event", self._on_click)

    def _style_axes(self, ax):
        ax.set_facecolor(GRAPH_BG)
        ax.tick_params(colors=TEXT_DIM, labelsize=8)
        for spine in ax.spines.values():
            spine.set_color(BORDER)
        ax.xaxis.label.set_color(TEXT_DIM)
        ax.yaxis.label.set_color(TEXT_DIM)

    # ── traces / bindings ─────────────────────────────────────────────────────

    def _attach_traces(self):
        for var in (self.rot_angle, self.shear_x, self.shear_y):
            var.trace_add("write", lambda *_: self._refresh())

    # ── core refresh ─────────────────────────────────────────────────────────

    def _current_shape(self) -> np.ndarray:
        if self.shape_name.get() == "Custom" and self.custom_pts is not None:
            return self.custom_pts
        return SHAPES[self.shape_name.get()].copy()

    def _build_matrix(self) -> np.ndarray:
        """Compose rotation + shear + (optional) reflection into one matrix."""
        R = make_rotation_matrix(self.rot_angle.get())
        S = make_shear_matrix(self.shear_x.get(), self.shear_y.get())
        M = S @ R           # shear after rotation
        if self.reflection_axis:
            F = make_reflection_matrix(self.reflection_axis)
            M = F @ M
        return M

    def _refresh(self, *_):
        if self.anim_running:
            return
        self._draw()

    def _draw(self, t_override=None):
        """Full redraw of the canvas."""
        ax = self.ax
        ax.cla()
        self._style_axes(ax)

        orig   = self._current_shape()
        M      = self._build_matrix()
        transf = apply_transformation(orig, M)

        if t_override is not None:
            transf = interpolate_shapes(orig, transf, t_override)

        # ── grid & axes
        ax.set_xlim(-5, 5)
        ax.set_ylim(-5, 5)
        ax.axhline(0, color=AXIS_CLR, linewidth=1.2, zorder=1)
        ax.axvline(0, color=AXIS_CLR, linewidth=1.2, zorder=1)
        ax.grid(True, color=GRID_CLR, linewidth=0.5, linestyle="--", zorder=0)
        ax.set_xlabel("X  axis", color=TEXT_DIM, fontsize=9)
        ax.set_ylabel("Y  axis", color=TEXT_DIM, fontsize=9)
        ax.set_title("2D Geometric Transformation  ·  Matrix Algebra",
                     color=ACCENT_BLUE, fontsize=10, pad=10,
                     fontfamily="monospace")

        # origin marker
        ax.plot(0, 0, "o", color=ACCENT_YEL, markersize=7, zorder=5,
                label="Origin (0,0)")

        # ── transformation path
        if self.show_path.get():
            for o_pt, t_pt in zip(orig, transf):
                ax.annotate("",
                    xy=(t_pt[0], t_pt[1]),
                    xytext=(o_pt[0], o_pt[1]),
                    arrowprops=dict(arrowstyle="->",
                                   color=ACCENT_GREEN, lw=1.0,
                                   connectionstyle="arc3,rad=0.25"),
                    zorder=2)

        # ── original shape (blue, dashed)
        ox, oy = get_closed_xy(orig)
        ax.fill(ox, oy, alpha=0.12, color=ACCENT_BLUE, zorder=3)
        ax.plot(ox, oy, color=ACCENT_BLUE, linewidth=1.8,
                linestyle="--", label="Original", zorder=4)
        ax.plot(orig[:, 0], orig[:, 1], "o",
                color=ACCENT_BLUE, markersize=5, zorder=5)

        # ── transformed shape (red, solid)
        tx, ty = get_closed_xy(transf)
        ax.fill(tx, ty, alpha=0.18, color=ACCENT_RED, zorder=3)
        ax.plot(tx, ty, color=ACCENT_RED, linewidth=2.2,
                label="Transformed", zorder=4)
        ax.plot(transf[:, 0], transf[:, 1], "o",
                color=ACCENT_RED, markersize=6, zorder=5)

        # ── vertex coordinate labels
        if self.show_coords.get():
            for pt in orig:
                ax.annotate(f"({pt[0]:.1f},{pt[1]:.1f})",
                            xy=(pt[0], pt[1]),
                            xytext=(4, 6), textcoords="offset points",
                            color=ACCENT_BLUE, fontsize=6.5,
                            fontfamily="monospace", zorder=6)
            for pt in transf:
                ax.annotate(f"({pt[0]:.1f},{pt[1]:.1f})",
                            xy=(pt[0], pt[1]),
                            xytext=(4, -12), textcoords="offset points",
                            color=ACCENT_RED, fontsize=6.5,
                            fontfamily="monospace", zorder=6)

        # ── legend
        leg = ax.legend(loc="upper right", fontsize=8,
                        facecolor=BG_CARD, edgecolor=BORDER,
                        labelcolor=TEXT_MAIN)

        self.fig.tight_layout(pad=1.5)
        self.canvas.draw()

        # side-panel updates
        self._update_matrix_display(M)
        self._update_coord_panel(orig, transf)
        self._update_status()

    # ── matrix display ────────────────────────────────────────────────────────

    def _update_matrix_display(self, M: np.ndarray):
        for r in range(3):
            for c in range(3):
                val  = M[r, c]
                text = f"{val:+.3f}"
                bg   = "#1a2d1a" if abs(val) > 0.01 else "#1a1a2d"
                self.matrix_labels[r][c].config(text=text, bg=bg)

    def _update_coord_panel(self, orig: np.ndarray, transf: np.ndarray):
        lines = ["  VERTEX       ORIGINAL     TRANSFORMED\n",
                 "  " + "─"*38 + "\n"]
        for i, (o, t) in enumerate(zip(orig, transf)):
            lines.append(
                f"  V{i+1:02d}    ({o[0]:+5.2f},{o[1]:+5.2f})  "
                f"→  ({t[0]:+5.2f},{t[1]:+5.2f})\n")
        self.coord_text.config(state="normal")
        self.coord_text.delete("1.0", "end")
        self.coord_text.insert("1.0", "".join(lines))
        self.coord_text.config(state="disabled")

    def _update_status(self):
        axis_str = f" + Reflect({self.reflection_axis})" \
                   if self.reflection_axis else ""
        self.status_var.set(
            f"Shape: {self.shape_name.get()}  ·  "
            f"Rot: {self.rot_angle.get():.1f}°  ·  "
            f"Shear: ({self.shear_x.get():.2f}, {self.shear_y.get():.2f})"
            f"{axis_str}"
        )

    # ── event handlers ────────────────────────────────────────────────────────

    def _on_shape_change(self):
        if self.shape_name.get() == "Custom" and self.custom_pts is None:
            self._open_custom_dialog()
        else:
            self._refresh()

    def _apply_reflection(self, axis: str):
        # toggle off if same axis clicked twice
        if self.reflection_axis == axis:
            self.reflection_axis = None
        else:
            self.reflection_axis = axis
        self._refresh()

    def _reset(self):
        self.rot_angle.set(0)
        self.shear_x.set(0)
        self.shear_y.set(0)
        self.reflection_axis = None
        self.custom_pts      = None
        self.shape_name.set("Triangle")
        if self.anim_running:
            self._stop_animation()
        self._refresh()

    def _on_click(self, event):
        pass   # reserved for future coordinate picker

    # ── animation ─────────────────────────────────────────────────────────────

    def _toggle_animation(self):
        if self.anim_running:
            self._stop_animation()
        else:
            self._start_animation()

    def _start_animation(self):
        self.anim_running = True
        self.anim_btn.config(text="⏹  Stop Animation", bg=BTN_DANGER)
        self._anim_t = 0.0
        self._anim_dir = 1

        def update(_frame):
            self._anim_t += 0.02 * self._anim_dir
            if self._anim_t >= 1.0:
                self._anim_t = 1.0
                self._anim_dir = -1
            elif self._anim_t <= 0.0:
                self._anim_t = 0.0
                self._anim_dir = 1
            self._draw(t_override=self._anim_t)

        self.animation = FuncAnimation(self.fig, update,
                                       interval=30, blit=False, cache_frame_data=False)
        self.canvas.draw()

    def _stop_animation(self):
        if self.animation:
            self.animation.event_source.stop()
            self.animation = None
        self.anim_running = False
        self.anim_btn.config(text="▶  Animate Transformation", bg=BTN_PRIMARY)
        self._refresh()

    # ── custom polygon dialog ─────────────────────────────────────────────────

    def _open_custom_dialog(self):
        dlg = tk.Toplevel(self.root)
        dlg.title("Custom Polygon — Enter Coordinates")
        dlg.configure(bg=BG_DARK)
        dlg.geometry("420x480")
        dlg.resizable(False, False)
        dlg.grab_set()

        tk.Label(dlg, text="CUSTOM POLYGON EDITOR",
                 bg=BG_DARK, fg=ACCENT_BLUE,
                 font=("Consolas", 12, "bold")).pack(pady=(16, 4))
        tk.Label(dlg,
                 text="Enter one vertex per line:  x , y\n"
                      "Minimum 3 vertices required.",
                 bg=BG_DARK, fg=TEXT_DIM,
                 font=("Consolas", 9), justify="center").pack(pady=(0, 8))

        txt = tk.Text(dlg, bg=BG_CARD, fg=ACCENT_GREEN,
                      font=("Courier New", 11), relief="flat",
                      insertbackground=TEXT_MAIN, height=14, width=28)
        txt.pack(padx=20, pady=4)
        txt.insert("end", "0 , 2\n1.5 , -1\n-1.5 , -1")

        def _apply():
            raw = txt.get("1.0", "end").strip().splitlines()
            pts = []
            try:
                for line in raw:
                    if not line.strip():
                        continue
                    x_s, y_s = line.replace(",", " ").split()
                    pts.append([float(x_s), float(y_s), 1.0])
                if len(pts) < 3:
                    raise ValueError("Need ≥ 3 vertices")
                self.custom_pts = np.array(pts, dtype=float)
                self.shape_name.set("Custom")
                dlg.destroy()
                self._refresh()
            except Exception as ex:
                messagebox.showerror("Input Error",
                                     f"Invalid coordinates:\n{ex}", parent=dlg)

        tk.Button(dlg, text="  Apply Custom Shape  ",
                  bg=BTN_PRIMARY, fg="white",
                  font=("Consolas", 10, "bold"),
                  relief="flat", cursor="hand2",
                  command=_apply).pack(pady=10)
        tk.Button(dlg, text="Cancel",
                  bg=BG_CARD, fg=TEXT_DIM,
                  font=("Consolas", 9),
                  relief="flat", cursor="hand2",
                  command=dlg.destroy).pack()


# ─────────────────────────────────────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────

def main():
    root = tk.Tk()
    app  = MatrixTransformApp(root)
    root.protocol("WM_DELETE_WINDOW", root.destroy)
    root.mainloop()


if __name__ == "__main__":
    main()