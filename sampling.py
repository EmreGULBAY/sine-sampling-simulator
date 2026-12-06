from __future__ import annotations

import numpy as np

A_DEFAULT = 1.0
F_DEFAULT = 1.0


def original(t, A, f, phi):
    return A * np.cos(2 * np.pi * f * np.asarray(t, dtype=float) + phi)


def reconstruct(t, A, f, fs, phi, extra, t_start, t_end):
    t = np.atleast_1d(np.asarray(t, dtype=float))
    if np.isclose(fs, 2 * f, rtol=0.0, atol=1e-9 * max(f, 1e-12)):
        return A * np.cos(phi) * np.cos(2 * np.pi * f * t)

    n_lo = int(np.floor(t_start * fs)) - int(extra)
    n_hi = int(np.floor(t_end * fs + 1e-6)) + int(extra)
    n = np.arange(n_lo, n_hi + 1)
    xn = original(n / fs, A, f, phi)
    u = fs * t.reshape(-1, 1) - n.reshape(1, -1)
    return (xn * np.sinc(u)).sum(axis=1)


def sample_times(fs, t_start, t_end):
    n_lo = int(np.ceil(t_start * fs - 1e-9))
    n_hi = int(np.floor(t_end * fs + 1e-6))
    n = np.arange(n_lo, n_hi + 1)
    return n, n / fs


def format_signed(value):
    text = f"{value:+.3f}"
    return text.replace("-", "−")


def explain(fs_over_f, phi, error, extra):
    C = float(np.cos(phi))
    phi_deg = float(np.rad2deg(phi))
    formulas = [
        f"x(t) = cos(2πft + φ),   φ = {phi_deg:.1f}°",
        "x[n] = cos(2π n f/fs + φ)",
    ]
    if abs(fs_over_f - 2.0) <= 1e-9:
        formulas.append(f"x[n] = (−1)^n cos φ = (−1)^n · {C:.3f}")
        formulas.append(f"s(t) = {C:.3f} cos(2πft)")
        if abs(np.sin(phi)) < 1e-3:
            status = (
                "Exactly two samples per cycle, and this phase puts a crest on the samples. "
                "The blue curve is the original sine."
            )
        elif abs(C) < 1e-3:
            status = (
                "Exactly two samples per cycle, and this phase puts every sample on zero. "
                "The blue curve is a flat line. The original sine is still turning between the samples."
            )
        else:
            status = (
                f"Exactly two samples per cycle. The samples alternate between {format_signed(C)} "
                f"and {format_signed(-C)}. The blue curve is s(t) = {C:.3f} cos(2πft): "
                "a smooth wave whose peaks sit on the dots, "
                f"lower than the black crests by {abs(np.sin(phi)):.3f}."
            )
    elif fs_over_f < 2:
        status = (
            f"fs = {fs_over_f:.3f} f, fewer than two samples per cycle. "
            "The blue curve passes through every red dot, and it is a different wave from the black sine."
        )
    else:
        gap = fs_over_f - 2.0
        n_beat = fs_over_f / (2.0 * gap)
        if n_beat > 5000:
            beat = "many thousands of"
        else:
            beat = f"about {n_beat:.0f}"
        if error < 0.03:
            status = (
                f"fs = {fs_over_f:.3f} f, more than two samples per cycle. "
                f"With {extra} extra samples outside the window, the blue curve matches the original. "
                f"Largest gap in this window: {error:.3f}."
            )
        else:
            status = (
                f"fs = {fs_over_f:.3f} f is enough for the infinite sinc sum to equal the original sine. "
                f"This sum only reaches {extra} samples past the window, so the blue curve has not settled "
                f"(largest gap {error:.3f}). Near this rate the sample height takes {beat} samples "
                "to drift from a crest down to zero."
            )
    return {"status": status, "formulas": "\n".join(formulas), "error": float(error)}


def _check():
    A, f = 1.0, 1.0
    phi = np.pi / 3
    fs = 2.0
    n, _ = sample_times(fs, 0.0, 4.0)
    xn = original(n / fs, A, f, phi)
    expected = A * np.cos(phi) * ((-1.0) ** n)
    if not np.allclose(xn, expected):
        raise AssertionError("samples at fs = 2f are not A (−1)^n cos φ")

    t = np.linspace(0.0, 4.0, 400)
    s = reconstruct(t, A, f, fs, phi, extra=5, t_start=0.0, t_end=4.0)
    closed = A * np.cos(phi) * np.cos(2 * np.pi * f * t)
    if not np.allclose(s, closed):
        raise AssertionError("closed form at fs = 2f did not match")

    gap = float(np.max(np.abs(original(t, A, f, phi) - s)))
    if gap < 0.5:
        raise AssertionError("fs = 2f with this phase should miss the crests")

    t_mid = np.linspace(1.0, 3.0, 200)
    recovered = reconstruct(t_mid, A, f, 4.0, phi, extra=40, t_start=0.0, t_end=4.0)
    err4 = float(np.max(np.abs(recovered - original(t_mid, A, f, phi))))
    if err4 > 0.02:
        raise AssertionError(f"fs = 4f should already match, gap was {err4}")

    short = reconstruct(t, A, f, 2.01, phi, extra=40, t_start=0.0, t_end=4.0)
    err_short = float(np.max(np.abs(short - original(t, A, f, phi))))
    if err_short < 0.2:
        raise AssertionError("a short sum at fs = 2.01f should still miss the original")

    long = reconstruct(t_mid, A, f, 2.01, phi, extra=500, t_start=0.0, t_end=4.0)
    err_long = float(np.max(np.abs(long - original(t_mid, A, f, phi))))
    if err_long > 0.05:
        raise AssertionError(f"a long sum at fs = 2.01f should be close, gap was {err_long}")

    print(f"  fs=2 gap {gap:.3f}")
    print(f"  fs=4 gap {err4:.4f}")
    print(f"  fs=2.01 short {err_short:.3f}  long {err_long:.4f}")


if __name__ == "__main__":
    _check()
