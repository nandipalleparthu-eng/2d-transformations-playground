# 2D Transformations Playground

An interactive visualization tool for **2D geometric transformations** using matrix algebra — built with Python, Tkinter, and Matplotlib.

![Python](https://img.shields.io/badge/Python-3.8%2B-blue) ![Matplotlib](https://img.shields.io/badge/Matplotlib-3.x-orange) ![NumPy](https://img.shields.io/badge/NumPy-2.x-green)

---

## Features

- **Rotation** — Rotate shapes from 0° to 360° using a live slider
- **Shear** — Apply X and Y shear transformations independently
- **Reflection** — Reflect across X-axis, Y-axis, or the line y = x
- **Animation** — Smoothly animate the transformation in real time
- **Custom Polygon** — Enter your own vertex coordinates
- **Live Matrix Display** — See the combined 3×3 transformation matrix update instantly
- **Vertex Coordinates Panel** — Compare original vs transformed coordinates for every vertex
- **Transformation Path Arrows** — Visual arrows showing how each vertex moves

## Shapes Included

- Triangle
- Square
- Pentagon
- Arrow
- Custom (user-defined polygon)

---

## Requirements

- Python 3.8+
- numpy
- matplotlib
- tkinter *(built into Python standard library)*

---

## Installation & Running

**1. Clone the repository**
```bash
git clone https://github.com/nandipalleparthu-eng/2d-transformations-playground.git
cd 2d-transformations-playground
```

**2. Install dependencies**
```bash
pip install numpy matplotlib
```

**3. Run the app**
```bash
python main.py
```

---

## How It Works

All transformations are represented as **3×3 homogeneous matrices** and composed via matrix multiplication:

| Transformation | Matrix |
|---|---|
| Rotation by θ | `[[cos θ, -sin θ, 0], [sin θ, cos θ, 0], [0, 0, 1]]` |
| Shear (sx, sy) | `[[1, sx, 0], [sy, 1, 0], [0, 0, 1]]` |
| Reflect X-axis | `[[1, 0, 0], [0, -1, 0], [0, 0, 1]]` |
| Reflect Y-axis | `[[-1, 0, 0], [0, 1, 0], [0, 0, 1]]` |
| Reflect y = x  | `[[0, 1, 0], [1, 0, 0], [0, 0, 1]]` |

The combined matrix is applied as: `T = Reflection @ Shear @ Rotation`

---

## Project Structure

```
2d-transformations-playground/
├── main.py       # Full application — UI, math, and rendering
└── README.md
```

---

## License

MIT License
