# -*- coding: utf-8 -*-
"""
Time-Resolved Spectra Animation Generator

Loads time-resolved spectroscopic data and creates an animated visualization
of spectral evolution over time with standard deviation bands.

Requirements:
    - numpy
    - matplotlib
    - scipy
"""

import os
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.ticker import MaxNLocator, FuncFormatter
from scipy.signal import savgol_filter


# ============================================================================
# CONFIGURATION SECTION
# ============================================================================

class Config:
    """Configuration settings for the animation."""

    # File names (must be in the same folder as this script)
    MATRIX_FILE = "Map_reviewed(3,120).D.dat"  # Tab-separated, absorbance values
    TIME_FILE = "Map_reviewed(3,120).T.dat"    # Column vector, length = matrix columns
    WAVENUMBER_FILE = "Map_reviewed(3,120).W.dat"  # Column vector, length = matrix rows

    # Plot appearance
    LINE_WIDTH = 3.0
    FONT_SIZE = 16                    # Tick label font size
    LABEL_FONT_SIZE = 18              # Axes label font size
    FONT_NAME = "Arial"
    FPS = 15                          # Frames per second for the animation
    AVG_WINDOW = 5                    # Number of columns to average per frame
    SHADE_ALPHA = 0.5                 # Transparency of shaded area

    # Animation saving
    SAVE_GIF = True                   # Save animation as GIF
    GIF_NAME = "Tres_Spectra_Animation_SGOFF.gif"
    GIF_DPI = 300

    # Time window (set to None to use full range)
    T_MIN = 50e-8   # e.g., 1e-6
    T_MAX = None    # e.g., 1e-3

    # Savitzky-Golay smoothing
    APPLY_SAVGOL = False              # Set False to disable smoothing
    SAVGOL_WINDOW = 7                 # Must be odd (e.g., 5, 7, 9, 11...)
    SAVGOL_POLY = 3                   # Polynomial order (< window size)


# ============================================================================
# DATA LOADING AND PREPROCESSING
# ============================================================================

def load_data(script_dir: str) -> tuple:
    """
    Load spectroscopic data from files.

    Args:
        script_dir: Directory containing the data files.

    Returns:
        Tuple of (matrix, time, wavenumber) arrays.

    Raises:
        ValueError: If file dimensions don't match.
    """
    matrix_path = os.path.join(script_dir, Config.MATRIX_FILE)
    time_path = os.path.join(script_dir, Config.TIME_FILE)
    wn_path = os.path.join(script_dir, Config.WAVENUMBER_FILE)

    # Load data
    matrix = np.loadtxt(matrix_path, delimiter="\t")
    time = np.loadtxt(time_path)
    wavenumber = np.loadtxt(wn_path)

    # Validate dimensions
    n_rows, n_cols = matrix.shape
    if wavenumber.shape[0] != n_rows:
        raise ValueError(
            f"Wavenumber vector length ({wavenumber.shape[0]}) does not match "
            f"matrix rows ({n_rows})"
        )
    if time.shape[0] != n_cols:
        raise ValueError(
            f"Time vector length ({time.shape[0]}) does not match "
            f"matrix columns ({n_cols})"
        )

    return matrix, time, wavenumber

def preprocess_data(
    matrix: np.ndarray,
    time: np.ndarray,
    avg_window: int = Config.AVG_WINDOW,
) -> tuple:
    """
    Average frames and compute standard deviations.

    Args:
        matrix: Spectroscopic data (n_wavelengths × n_timepoints).
        time: Time vector (length = n_timepoints).
        avg_window: Number of columns to average per frame.

    Returns:
        Tuple of (avg_matrix, std_matrix, avg_time, n_frames).

    Raises:
        ValueError: If Savitzky-Golay window is invalid.
    """
    n_rows, n_cols = matrix.shape
    n_frames = n_cols // avg_window
    avg_matrix = np.zeros((n_rows, n_frames))
    std_matrix = np.zeros((n_rows, n_frames))
    avg_time = np.zeros(n_frames)

    for i in range(n_frames):
        start = i * avg_window
        end = start + avg_window
        y = np.mean(matrix[:, start:end], axis=1)

        # Apply Savitzky-Golay filter if enabled
        if Config.APPLY_SAVGOL:
            if Config.SAVGOL_WINDOW >= len(y):
                raise ValueError(
                    f"Savitzky-Golay window ({Config.SAVGOL_WINDOW}) must be "
                    f"smaller than data length ({len(y)})"
                )
            y = savgol_filter(
                y,
                window_length=Config.SAVGOL_WINDOW,
                polyorder=Config.SAVGOL_POLY,
            )

        avg_matrix[:, i] = y
        std_matrix[:, i] = np.std(matrix[:, start:end], axis=1, ddof=1)
        avg_time[i] = np.mean(time[start:end])

    return avg_matrix, std_matrix, avg_time, n_frames

def apply_time_window(
    avg_matrix: np.ndarray,
    std_matrix: np.ndarray,
    avg_time: np.ndarray,
    t_min=None,
    t_max=None,
) -> tuple:
    """
    Apply time window selection to the data.

    Args:
        avg_matrix: Averaged spectra.
        std_matrix: Standard deviation bands.
        avg_time: Average time values.
        t_min: Minimum time (None = no lower limit).
        t_max: Maximum time (None = no upper limit).

    Returns:
        Tuple of filtered (avg_matrix, std_matrix, avg_time, n_frames).

    Raises:
        ValueError: If no frames remain after filtering.
    """
    n_frames = len(avg_time)
    mask = np.ones(n_frames, dtype=bool)

    if t_min is not None:
        mask &= avg_time >= t_min
    if t_max is not None:
        mask &= avg_time <= t_max

    avg_matrix = avg_matrix[:, mask]
    std_matrix = std_matrix[:, mask]
    avg_time = avg_time[mask]
    n_frames = avg_matrix.shape[1]

    if n_frames == 0:
        raise ValueError("No frames remain after applying the selected time range!")

    return avg_matrix, std_matrix, avg_time, n_frames


# ============================================================================
# ANIMATION SETUP AND RENDERING
# ============================================================================

class SpectraAnimator:
    """Manages the animation of time-resolved spectra."""

    def __init__(
        self,
        wavenumber: np.ndarray,
        avg_matrix: np.ndarray,
        std_matrix: np.ndarray,
        avg_time: np.ndarray,
        n_frames: int,
    ): 
        """
        Initialize the animator.

        Args:
            wavenumber: Wavenumber vector.
            avg_matrix: Averaged spectra.
            std_matrix: Standard deviation bands.
            avg_time: Average time values.
            n_frames: Number of frames.
        """
        self.wn = wavenumber
        self.avg_matrix = avg_matrix
        self.std_matrix = std_matrix
        self.avg_time = avg_time
        self.n_frames = n_frames

        # Create figure and axis
        self._setup_figure()

    def _setup_figure(self):
        """Configure the matplotlib figure and axes."""
        # Set global matplotlib parameters
        plt.rcParams.update({
            "font.size": Config.FONT_SIZE,
            "font.family": Config.FONT_NAME,
            "mathtext.fontset": "custom",
            "mathtext.rm": Config.FONT_NAME,
            "mathtext.it": f"{Config.FONT_NAME}:italic",
            "mathtext.bf": f"{Config.FONT_NAME}:bold",
        })

        self.fig, self.ax = plt.subplots(figsize=(8, 6))

        # Initialize plot elements
        self.line, = self.ax.plot(
            [], [],
            lw=Config.LINE_WIDTH,
            color="black",
        )
        self.shade = self.ax.fill_between(
            self.wn, 0, 0,
            color="grey",
            alpha=Config.SHADE_ALPHA,
            linewidth=0,
        )

        # Configure axes
        self.ax.yaxis.set_major_locator(MaxNLocator(nbins=8))
        self.ax.yaxis.set_major_formatter(
            FuncFormatter(lambda y, _: f"{y*10000:.0f}")
        )

        # Labels
        self.ax.set_xlabel(
            "Wavenumber [cm$^{-1}$]",
            fontsize=Config.LABEL_FONT_SIZE,
        )
        self.ax.set_ylabel(
            "$\\Delta$ Abs ×10$^{4}$",
            fontsize=Config.LABEL_FONT_SIZE,
        )

        # Set limits and reverse wavenumber axis
        self.ax.set_xlim(np.max(self.wn), np.min(self.wn))
        self.ax.set_ylim(np.min(self.avg_matrix), np.max(self.avg_matrix))

        # Add reference line
        self.ax.axhline(0, color="black", linestyle="--", linewidth=1)

        # Time text annotation
        self.time_text = self.ax.text(
            0.9, 0.95, "",
            transform=self.ax.transAxes,
            ha="right",
            va="top",
            fontsize=Config.FONT_SIZE,
            fontname=Config.FONT_NAME,
        )

        # Style adjustments
        for spine in self.ax.spines.values():
            spine.set_linewidth(1.5)
        self.ax.tick_params(width=1.5, length=6)

    def init(self):
        """Initialize animation elements."""
        self.line.set_data([], [])
        self.time_text.set_text("")
        return self.line, self.time_text, self.shade

    def update(self, frame: int):
        """Update animation for a given frame."""
        y = self.avg_matrix[:, frame]
        e = 3 * self.std_matrix[:, frame]

        self.line.set_data(self.wn, y)

        # Update error band
        self.ax.collections.remove(self.shade)
        self.shade = self.ax.fill_between(
            self.wn, y - e, y + e,
            color="grey",
            alpha=Config.SHADE_ALPHA,
            linewidth=0,
        )

        # Format time text with scientific notation
        t_val = self.avg_time[frame]
        t_val_str = f"{t_val:.2e}"
        base, exp = t_val_str.split("e")
        exp = int(exp)
        time_str = f"$t = {base} \times 10^{{{exp}}}$"
        self.time_text.set_text(time_str)

        return self.line, self.time_text, self.shade

    def animate(self):
        """Create the animation."""
        return animation.FuncAnimation(
            self.fig,
            self.update,
            frames=self.n_frames,
            init_func=self.init,
            blit=False,
            interval=1000 / Config.FPS,
        )

    def save_gif(self, output_dir: str):
        """Save animation as GIF."""
        output_path = os.path.join(output_dir, Config.GIF_NAME)
        self.fig.tight_layout()
        self.ani.save(
            output_path,
            writer=animation.PillowWriter(fps=Config.FPS),
            dpi=Config.GIF_DPI,
            savefig_kwargs={"bbox_inches": "tight", "pad_inches": 0.2},
        )
        print(f"Animation saved to: {output_path}")

    def show(self):
        """Display the animation."""
        plt.show()


# ============================================================================
# MAIN EXECUTION
# ============================================================================

def main():
    """Main execution function."""
    # Get script directory
    script_dir = os.path.dirname(os.path.abspath(__file__))

    # Load and validate data
    print("Loading spectroscopic data...")
    matrix, time, wavenumber = load_data(script_dir)
    print(f"  Matrix shape: {matrix.shape}")
    print(f"  Time range: {time[0]:.2e} to {time[-1]:.2e}")
    print(f"  Wavenumber range: {wavenumber[0]:.1f} to {wavenumber[-1]:.1f}")

    # Preprocess data
    print("Preprocessing data...")
    avg_matrix, std_matrix, avg_time, n_frames = preprocess_data(
        matrix, time, Config.AVG_WINDOW
    )
    print(f"  Frames after averaging: {n_frames}")

    # Apply time window
    print("Applying time window filter...")
    avg_matrix, std_matrix, avg_time, n_frames = apply_time_window(
        avg_matrix, std_matrix, avg_time,
        t_min=Config.T_MIN,
        t_max=Config.T_MAX,
    )
    print(f"  Frames after filtering: {n_frames}")

    # Create animator and animation
    print("Setting up animation...")
    animator = SpectraAnimator(
        wavenumber, avg_matrix, std_matrix, avg_time, n_frames
    )
    animator.ani = animator.animate()

    # Save or display
    if Config.SAVE_GIF:
        animator.save_gif(script_dir)

    print("Displaying animation...")
    animator.show()


if __name__ == "__main__":
    main()