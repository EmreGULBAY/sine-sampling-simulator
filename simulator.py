from __future__ import annotations

import argparse

import numpy as np

from sampling import A_DEFAULT, F_DEFAULT, explain, original, reconstruct, sample_times


def plot_into(ax, state):
    A = A_DEFAULT
    f = F_DEFAULT
    fs_over_f = float(state["fs_over_f"])
    phi = np.deg2rad(float(state["phi_deg"]))
    cycles = float(state["cycles"])
    extra = int(state["extra"])
    fs = fs_over_f * f
    t_end = cycles / f

    t = np.linspace(0.0, t_end, 900)
    truth = original(t, A, f, phi)
    rebuilt = reconstruct(t, A, f, fs, phi, extra, 0.0, t_end)
    error = float(np.max(np.abs(rebuilt - truth)))

    n, t_s = sample_times(fs, 0.0, t_end)
    y_s = original(t_s, A, f, phi)

    ax.clear()
    ax.set_facecolor("white")
    ax.axhline(0, color="#a8a29e", linewidth=0.8, zorder=0)
    if len(t_s) <= 40:
        ax.vlines(t_s, 0, y_s, colors="#d6d3d1", linewidth=1, zorder=1)
    ax.plot(
        t,
        rebuilt,
        color="#1d4ed8",
        linewidth=1.8,
        linestyle="--",
        label="Sinc reconstruction",
        zorder=2,
    )
    ax.plot(
        t,
        truth,
        color="#1c1917",
        linewidth=2.2,
        label="Original sine",
        zorder=3,
    )
    ax.plot(
        t_s,
        y_s,
        linestyle="none",
        marker="o",
        color="#dc2626",
        markersize=8 if len(t_s) <= 24 else 4,
        markeredgecolor="white",
        markeredgewidth=0.8,
        label="Samples",
        zorder=4,
    )
    ax.set_xlim(0, t_end)
    ax.set_ylim(-1.35, 1.45)
    ax.set_xlabel("time (cycles of the sine)")
    ax.set_ylabel("amplitude")
    ax.set_title("Original sine, samples, and sinc reconstruction")
    ax.legend(loc="upper right", frameon=True, fontsize=9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    info = explain(fs_over_f, phi, error, extra)
    preview = ", ".join(format_sample(v) for v in y_s[:8])
    info["samples"] = f"First samples: {preview}"
    info["error"] = error
    return info


def format_sample(value):
    if abs(value) < 5e-4:
        value = 0.0
    return f"{value:+.3f}".replace("-", "−")


def save_figure(path, state):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(10.4, 5.1), dpi=120)
    ax = fig.add_axes([0.07, 0.12, 0.90, 0.78])
    info = plot_into(ax, state)
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    return info


def launch_gui(state):
    import tkinter as tk
    from tkinter import ttk

    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
    from matplotlib.figure import Figure

    root = tk.Tk()
    root.title("Sine sampling simulator")
    root.geometry("1040x820")
    root.minsize(860, 680)

    fig = Figure(figsize=(10.2, 4.8), dpi=100)
    ax = fig.add_subplot(111)
    canvas = FigureCanvasTkAgg(fig, master=root)
    canvas.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=8, pady=(8, 0))

    panel = ttk.Frame(root, padding=12)
    panel.pack(side=tk.TOP, fill=tk.X)

    fs_var = tk.StringVar(value=f"{state['fs_over_f']:.3f}")
    phase_var = tk.StringVar(value=f"{state['phi_deg']:.1f}")
    cycles_var = tk.StringVar(value=f"{state['cycles']:.0f}")
    extra_var = tk.StringVar(value=str(state["extra"]))

    busy = {"on": False}
    pending = {"id": None}

    def read_state():
        fs_over_f = float(fs_var.get())
        phi_deg = float(phase_var.get())
        cycles = float(cycles_var.get())
        extra = int(float(extra_var.get()))
        if fs_over_f <= 0 or cycles <= 0 or extra < 0:
            raise ValueError
        extra = min(extra, 2000)
        cycles = min(cycles, 30)
        return {
            "fs_over_f": fs_over_f,
            "phi_deg": phi_deg,
            "cycles": cycles,
            "extra": extra,
        }

    status = ttk.Label(panel, justify=tk.LEFT, anchor="w", wraplength=980)
    formulas = ttk.Label(panel, justify=tk.LEFT, anchor="w", font=("Consolas", 10))
    samples = ttk.Label(panel, justify=tk.LEFT, anchor="w")

    def redraw():
        pending["id"] = None
        try:
            current = read_state()
        except ValueError:
            status.configure(text="Enter a sampling rate above 0, a phase, at least one cycle, and a sample count of 0 or more.")
            return
        info = plot_into(ax, current)
        busy["on"] = True
        if 0.5 <= current["fs_over_f"] <= 8:
            fs_scale.set(current["fs_over_f"])
        if -180 <= current["phi_deg"] <= 180:
            phase_scale.set(current["phi_deg"])
        busy["on"] = False
        canvas.draw_idle()
        status.configure(text=info["status"])
        formulas.configure(text=info["formulas"])
        samples.configure(text=info["samples"])

    def schedule(*_):
        if busy["on"]:
            return
        if pending["id"] is not None:
            root.after_cancel(pending["id"])
        pending["id"] = root.after(40, redraw)

    def set_fs(value, extra=None):
        busy["on"] = True
        fs_var.set(f"{float(value):.3f}")
        if 0.5 <= float(value) <= 8:
            fs_scale.set(float(value))
        if extra is not None:
            extra_var.set(str(int(extra)))
        busy["on"] = False
        schedule()

    def on_fs_scale(value):
        if busy["on"]:
            return
        set_fs(round(float(value), 3))

    def on_phase_scale(value):
        if busy["on"]:
            return
        busy["on"] = True
        phase_var.set(f"{float(value):.1f}")
        busy["on"] = False
        schedule()

    fs_row = ttk.Frame(panel)
    fs_row.pack(fill=tk.X, pady=2)
    ttk.Label(fs_row, text="Sampling rate fs/f", width=22).pack(side=tk.LEFT)
    fs_entry = ttk.Entry(fs_row, textvariable=fs_var, width=10)
    fs_entry.pack(side=tk.LEFT)
    fs_scale = ttk.Scale(fs_row, from_=0.5, to=8.0, command=on_fs_scale)
    fs_scale.set(state["fs_over_f"])
    fs_scale.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=12)

    phase_row = ttk.Frame(panel)
    phase_row.pack(fill=tk.X, pady=2)
    ttk.Label(phase_row, text="Phase φ (degrees)", width=22).pack(side=tk.LEFT)
    ttk.Entry(phase_row, textvariable=phase_var, width=10).pack(side=tk.LEFT)
    phase_scale = ttk.Scale(phase_row, from_=-180, to=180, command=on_phase_scale)
    phase_scale.set(state["phi_deg"])
    phase_scale.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=12)

    other = ttk.Frame(panel)
    other.pack(fill=tk.X, pady=2)
    ttk.Label(other, text="Cycles on screen", width=22).pack(side=tk.LEFT)
    ttk.Entry(other, textvariable=cycles_var, width=10).pack(side=tk.LEFT)
    ttk.Label(other, text="   Extra samples outside the plot").pack(side=tk.LEFT)
    ttk.Entry(other, textvariable=extra_var, width=8).pack(side=tk.LEFT, padx=(8, 0))

    presets = ttk.Frame(panel)
    presets.pack(fill=tk.X, pady=(8, 4))
    ttk.Button(presets, text="fs = 2f", command=lambda: set_fs(2, 40)).pack(side=tk.LEFT, padx=(0, 6))
    ttk.Button(presets, text="fs = 2.01f", command=lambda: set_fs(2.01, 40)).pack(side=tk.LEFT, padx=6)
    ttk.Button(presets, text="fs = 2.01f, long sum", command=lambda: set_fs(2.01, 500)).pack(side=tk.LEFT, padx=6)
    ttk.Button(presets, text="fs = 4f", command=lambda: set_fs(4, 40)).pack(side=tk.LEFT, padx=6)

    samples.pack(fill=tk.X, pady=(8, 2))
    formulas.pack(fill=tk.X, pady=2)
    status.pack(fill=tk.X, pady=(2, 0))

    for variable in (fs_var, phase_var, cycles_var, extra_var):
        variable.trace_add("write", schedule)

    redraw()
    root.mainloop()


def main():
    parser = argparse.ArgumentParser(description="Sample a sine wave and rebuild it with the sinc series.")
    parser.add_argument("--save", metavar="PNG", help="Write one figure and exit, without opening the window.")
    parser.add_argument("--fs", type=float, default=2.0, help="Sampling rate in samples per cycle.")
    parser.add_argument("--phase", type=float, default=60.0, help="Phase in degrees.")
    parser.add_argument("--cycles", type=float, default=4.0)
    parser.add_argument("--extra", type=int, default=40, help="Samples used beyond each side of the plot.")
    args = parser.parse_args()
    state = {
        "fs_over_f": args.fs,
        "phi_deg": args.phase,
        "cycles": args.cycles,
        "extra": args.extra,
    }
    if args.save:
        info = save_figure(args.save, state)
        print(info["status"])
        print(info["samples"])
        return
    launch_gui(state)


if __name__ == "__main__":
    main()
