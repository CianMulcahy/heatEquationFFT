# Spectral Solution of the Two-Dimensional Heat Equation Using FFTs

This project implements a numerical solver for the two-dimensional heat equation
on a periodic domain using a Fourier spectral method. The solver evolves the
temperature field in time by transforming between physical space and Fourier
space using Fast Fourier Transforms (FFTs).

The approach exploits the diagonal structure of the Laplacian operator in
Fourier space, allowing each Fourier mode to be evolved exactly in time. This
results in a method that is spectrally accurate in space and unconditionally
stable with respect to the time step.

-----------------------------------------------------------------------

## Governing Equation

The heat equation considered is

    u_t(x,y,t) = alpha * Laplacian(u(x,y,t))

on the domain (x,y) in [0, L] x [0, L], with periodic boundary conditions.

Taking the Fourier transform of u(x,y,t) gives

    d/dt u_hat(kx,ky,t) = -alpha * (kx^2 + ky^2) * u_hat(kx,ky,t),

where u_hat denotes the Fourier coefficients. Each Fourier mode evolves
independently and admits the exact solution

    u_hat(kx,ky,t + dt)
        = exp( -alpha * (kx^2 + ky^2) * dt ) * u_hat(kx,ky,t).

This exact update is applied at each time step, and the solution is transformed
back to physical space using an inverse FFT.

The computational cost per time step scales as O(N^2 log N), dominated by the
FFT operations.

-----------------------------------------------------------------------

## Numerical Method

- Spatial discretization is performed on a uniform N x N grid.
- Periodic boundary conditions are enforced implicitly by the Fourier basis.
- Spatial derivatives are computed spectrally using FFTs.
- Time evolution is performed exactly for each Fourier mode.
- The solution is reconstructed in physical space via inverse FFTs.

Because the time evolution is exact in Fourier space, the method does not suffer
from the stability constraints typical of explicit finite-difference schemes.

-----------------------------------------------------------------------

## Example Simulations

Several initial conditions are evolved to demonstrate the behavior of the
spectral method and the physical properties of diffusion.

### Diffusion of a Structured Initial Condition

A sharp, structured temperature distribution is initialized and allowed to
diffuse. High-frequency features decay rapidly, while large-scale structures
persist longer, illustrating the k-dependent decay of Fourier modes.

![Heat diffusion with spectral method](outputs/heat_fft.gif)

-----------------------------------------------------------------------

### Diffusion of Two Localized Hot Spots

Two Gaussian temperature peaks are initialized at different locations. The
simulation shows isotropic diffusion and the eventual merging of the two peaks
as the temperature field relaxes toward a spatially uniform state.

![Two Gaussian heat sources](outputs/gaussians.gif)

-----------------------------------------------------------------------

### Diffusion of a Random Initial Field

A random initial temperature field is evolved in time. High-frequency noise is
rapidly damped, leaving only low-frequency modes at later times. This example
highlights the spectral filtering nature of the heat equation and the efficiency
of the FFT-based approach.

![Diffusion of random initial field](outputs/noise.gif)

-----------------------------------------------------------------------

### Diffusion of a Checkerboard Initial Condition

A checkerboard pattern with sharp spatial discontinuities is used as an initial
condition.

Under the heat equation, each Fourier mode decays at a rate proportional to the
square of its wavenumber. As a result, the smallest spatial scales are rapidly
suppressed, while lower-frequency components persist for longer times. The
checkerboard pattern therefore smooths quickly, transitioning from a highly
oscillatory field to a slowly varying temperature distribution.

![Checkerboard diffusion](outputs/checker.gif)

-----------------------------------------------------------------------

## Summary

This project demonstrates the use of Fourier spectral methods and FFTs for the
solution of time-dependent partial differential equations. By exploiting the
diagonal structure of the Laplacian in Fourier space, the heat equation can be
solved efficiently and with high accuracy.

The simulations provide clear visual evidence of mode-by-mode decay, spectral
smoothing, and diffusion dynamics, illustrating both the mathematical structure
of the heat equation and the practical advantages of spectral numerical methods.
