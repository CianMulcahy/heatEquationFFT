import os
import math
import argparse
import numpy as np
import matplotlib.pyplot as plt
import imageio.v2 as imageio


def make_grid(N: int, L: float):
    x = np.linspace(0.0, L, N, endpoint=False)
    y = np.linspace(0.0, L, N, endpoint=False)
    X, Y = np.meshgrid(x, y, indexing="xy")
    return x, y, X, Y


def make_wavenumbers(N: int, L: float):
    dx = L / N
    k = 2.0 * np.pi * np.fft.fftfreq(N, d=dx)  # angfreq
    KX, KY = np.meshgrid(k, k, indexing="xy")
    k2 = KX**2 + KY**2
    return KX, KY, k2


def ic_two_gaussians(X, Y, L, sigma=0.25, amp=1.0):
    x1, y1 = 0.30 * L, 0.35 * L
    x2, y2 = 0.70 * L, 0.60 * L
    g1 = amp * np.exp(-((X - x1) ** 2 + (Y - y1) ** 2) / (2.0 * sigma**2))
    g2 = amp * np.exp(-((X - x2) ** 2 + (Y - y2) ** 2) / (2.0 * sigma**2))
    return g1 + g2


def ic_checkerboard(X, Y, L, squares=10):
    ix = np.floor(squares * X / L).astype(int)
    iy = np.floor(squares * Y / L).astype(int)
    return ((ix + iy) % 2).astype(float)


def ic_noise(N, seed=0):
    rng = np.random.default_rng(seed)
    return rng.standard_normal((N, N))


def ic_initials_UL(X, Y, L):
    u = np.zeros_like(X, dtype=float)

    # [0,1)
    xn = X / L
    yn = Y / L

    u += ((0.12 < xn) & (xn < 0.16) & (0.20 < yn) & (yn < 0.80)).astype(float)
    u += ((0.26 < xn) & (xn < 0.30) & (0.20 < yn) & (yn < 0.80)).astype(float)
    u += ((0.12 < xn) & (xn < 0.30) & (0.18 < yn) & (yn < 0.24)).astype(float)

    u += ((0.55 < xn) & (xn < 0.59) & (0.20 < yn) & (yn < 0.80)).astype(float)
    u += ((0.55 < xn) & (xn < 0.75) & (0.18 < yn) & (yn < 0.24)).astype(float)

    return u


def spectral_smooth(u, k2, strength=0.002):
    uh = np.fft.fft2(u)
    uh *= np.exp(-strength * k2)
    return np.fft.ifft2(uh).real


def radial_average_spectrum(power2):
    N = power2.shape[0]

    p = np.fft.fftshift(power2)
    yy, xx = np.indices((N, N))
    cx, cy = (N - 1) / 2.0, (N - 1) / 2.0
    rr = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    r = rr.astype(int)

    maxr = r.max()
    radial = np.zeros(maxr + 1, dtype=float)
    counts = np.zeros(maxr + 1, dtype=float)

    for i in range(N):
        for j in range(N):
            ri = r[i, j]
            radial[ri] += p[i, j]
            counts[ri] += 1.0

    radial /= np.maximum(counts, 1.0)
    return radial


def ensure_dir(path):
    if path and not os.path.exists(path):
        os.makedirs(path, exist_ok=True)


def main():
    parser = argparse.ArgumentParser(description="2D heat equation via FFT spectral method (periodic).")
    parser.add_argument("--N", type=int, default=256, help="Grid size (NxN).")
    parser.add_argument("--L", type=float, default=2.0 * math.pi, help="Domain length.")
    parser.add_argument("--alpha", type=float, default=0.05, help="Diffusivity.")
    parser.add_argument("--dt", type=float, default=0.1, help="Time step.")
    parser.add_argument("--steps", type=int, default=200, help="Number of time steps.")
    parser.add_argument("--save_every", type=int, default=1, help="Save every n steps into the animation.")
    parser.add_argument("--ic", type=str, default="UL",
                        choices=["UL", "gaussians", "checkerboard", "noise"],
                        help="Initial condition type.")
    parser.add_argument("--gif", type=str, default="outputs/heat_fft.gif", help="Output GIF path.")
    parser.add_argument("--fps", type=int, default=25, help="GIF frames per second.")
    parser.add_argument("--show_spectrum", action="store_true", help="Include spectrum panel.")
    parser.add_argument("--seed", type=int, default=0, help="Seed for noise IC.")
    args = parser.parse_args()

    N = args.N
    L = args.L
    alpha = args.alpha
    dt = args.dt
    steps = args.steps
    save_every = max(1, args.save_every)

    ensure_dir(os.path.dirname(args.gif))

    _, _, X, Y = make_grid(N, L)
    _, _, k2 = make_wavenumbers(N, L)

    if args.ic == "gaussians":
        u = ic_two_gaussians(X, Y, L, sigma=0.25, amp=1.0)
    elif args.ic == "checkerboard":
        u = ic_checkerboard(X, Y, L, squares=12)
    elif args.ic == "noise":
        u = ic_noise(N, seed=args.seed)
    else:
        u = ic_initials_UL(X, Y, L)
        u = spectral_smooth(u, k2, strength=0.002)

    decay = np.exp(-alpha * k2 * dt)

    u0 = u.copy()
    vmin = float(np.min(u0))
    vmax = float(np.max(u0))

    if args.ic in ["UL", "gaussians", "checkerboard"]:
        vmin = 0.0

    if args.show_spectrum:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    else:
        fig, ax1 = plt.subplots(1, 1, figsize=(5, 4))
        ax2 = None

    im = ax1.imshow(u, origin="lower", extent=(0, L, 0, L), vmin=vmin, vmax=vmax)
    ax1.set_title("u(x,y,t)")
    ax1.set_xlabel("x")
    ax1.set_ylabel("y")
    cbar = fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.04)
    cbar.set_label("temperature")

    spec_line = None
    if args.show_spectrum:
        ax2.set_title("radially averaged spectrum")
        ax2.set_xlabel("k (index)")
        ax2.set_ylabel("log10 energy")

        uh = np.fft.fft2(u)
        power2 = np.abs(uh) ** 2
        rad = radial_average_spectrum(power2)
        rad_plot = np.log10(rad + 1e-30)
        (spec_line,) = ax2.plot(rad_plot)
        ax2.set_ylim(np.min(rad_plot) - 0.5, np.max(rad_plot) + 0.5)

    fig.tight_layout()

    frames = []
    t = 0.0

    print(f"N={N}, L={L}, alpha={alpha}, dt={dt}, steps={steps}, ic={args.ic}")
    print("Note: periodic domain; Fourier modes decay as exp(-alpha*k^2*t).")

    for n in range(steps + 1):
        if n % save_every == 0:

            im.set_data(u)
            ax1.set_title(f"u(x,y,t), t={t:.3f}")

            if args.show_spectrum:
                uh = np.fft.fft2(u)
                power2 = np.abs(uh) ** 2
                rad = radial_average_spectrum(power2)
                rad_plot = np.log10(rad + 1e-30)
                spec_line.set_ydata(rad_plot)

            fig.canvas.draw()
            w, h = fig.canvas.get_width_height()
            img = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8).reshape(h, w, 3)
            frames.append(img.copy())

        if n == steps:
            break

        u_hat = np.fft.fft2(u)
        u_hat *= decay
        u = np.fft.ifft2(u_hat).real

        t += dt

    plt.close(fig)

    print(f"Writing GIF to {args.gif} ({len(frames)} frames at {args.fps} fps)")
    imageio.mimsave(args.gif, frames, fps=args.fps)
    print("Done.")


if __name__ == "__main__":
    main()
