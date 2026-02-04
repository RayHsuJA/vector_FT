import numpy as np
import seaborn as sns
from scipy import fftpack
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider
from matplotlib import colors

# Ensure 3D plotting toolkit is imported
from mpl_toolkits.mplot3d import Axes3D

# Create a custom colormap based on seaborn's husl palette
flat_huslmap = colors.ListedColormap(sns.color_palette("husl", 256))

# ==========================================
# 1. Parameter Settings and Data Generation
# ==========================================
N = 30
t = np.linspace(0, 1, N, endpoint=False)  # Time axis for discrete samples
tt = np.linspace(0, 1, 10 * N, endpoint=True)  # Finer time axis for smooth lines

# Initial parameters
init_f_Q, init_f_U, init_f_V = 1, 1, 1
init_phi_0, init_phi_QU, init_phi_UV = 0, np.pi / 2, 0
init_a_Q, init_a_U, init_a_V = 1, 1, 1


def generate_signals(freq, phase, amp, time):
    """Generate sinusoidal signal."""
    return amp * np.sin(2 * np.pi * freq * time + phase)


# Generate initial signals (discrete samples)
Q = generate_signals(init_f_Q, init_phi_0, init_a_Q, t)
U = generate_signals(init_f_U, init_phi_QU + init_phi_0, init_a_U, t)
V = generate_signals(init_f_V, init_phi_UV + init_phi_QU + init_phi_0, init_a_V, t)

# Generate initial signals (smooth lines)
Q_line = generate_signals(init_f_Q, init_phi_0, init_a_Q, tt)
U_line = generate_signals(init_f_U, init_phi_QU + init_phi_0, init_a_U, tt)
V_line = generate_signals(
    init_f_V, init_phi_UV + init_phi_QU + init_phi_0, init_a_V, tt
)

# Calculate Intensity vector magnitude
I = np.sqrt(Q**2 + U**2 + V**2)
I_line = np.sqrt(Q_line**2 + U_line**2 + V_line**2)


def compute_fft_complex(signal):
    """Compute FFT and return complex array."""
    ft = fftpack.fftn(signal) / len(signal)
    # Shift zero frequency to center
    return fftpack.fftshift(ft)


def get_colors(mag, phase, cmap):
    """
    Map phase to color using a colormap,
    and map magnitude to alpha (transparency).
    """
    norm_phase = (phase + np.pi) / (2 * np.pi)
    rgba_colors = cmap(norm_phase)

    max_mag = mag.max()
    if max_mag == 0:
        max_mag = 1

    # Set alpha channel based on magnitude
    rgba_colors[:, 3] = np.clip(mag / max_mag, 0, 1)
    return rgba_colors


# ==========================================
# 3. Initialize the Figure
# ==========================================
fig = plt.figure(figsize=(12, 7))
plt.subplots_adjust(
    left=0.05, right=0.95, top=0.9, bottom=0.28, wspace=0.3, hspace=0.15
)

# --- Left: 3D Scatter Plot (p-space) ---
ax_3d = fig.add_subplot(2, 2, 1, projection="3d")
ax_3d.set_title(r"$\boldsymbol{p}$-space", fontsize=14)
ax_3d.set_xlabel("$Q$")
ax_3d.set_ylabel("$U$")
ax_3d.set_zlabel("$V$")  # type: ignore
ax_3d.set_axis_off()  # Hide default axes

# Calculate initial plot limit based on max intensity
current_limit = np.max(I_line) * 0.7
if current_limit == 0:
    current_limit = 1

ax_3d.set_xlim(-current_limit, current_limit)
ax_3d.set_ylim(-current_limit, current_limit)
ax_3d.set_zlim(-current_limit, current_limit)  # type: ignore

# --- Store Axes Line Objects ---
# We store these to update them later when amplitude changes
(axis_x_line,) = ax_3d.plot(
    [-current_limit, current_limit], [0, 0], [0, 0], "k-", lw=2, alpha=0.5
)
(axis_y_line,) = ax_3d.plot(
    [0, 0], [-current_limit, current_limit], [0, 0], "k-", lw=2, alpha=0.5
)
(axis_z_line,) = ax_3d.plot(
    [0, 0], [0, 0], [-current_limit, current_limit], "k-", lw=2, alpha=0.5
)

# --- Store Text Label Objects ---
label_q = ax_3d.text(
    current_limit * 1.2,
    0,
    0,
    s="$Q$",  # type: ignore
    color="black",
    fontsize=12,
    fontweight="bold",
    alpha=0.5,
    ha="center",
    va="center",
)
label_u = ax_3d.text(
    0,
    current_limit * 1.2,
    0,
    s="$U$",  # type: ignore
    color="black",
    fontsize=12,
    fontweight="bold",
    alpha=0.5,
    ha="center",
    va="center",
)
label_v = ax_3d.text(
    0,
    0,
    current_limit * 1.2,
    s="$V$",  # type: ignore
    color="black",
    fontsize=12,
    fontweight="bold",
    alpha=0.5,
    ha="center",
    va="center",
)

# --- Other 3D Subplots (Placeholders) ---
ax_3d_k1 = fig.add_subplot(2, 6, 7, projection="3d")
ax_3d_k1.set_title(r"$\boldsymbol{P}_{k_1}$", fontsize=14)
ax_3d_k2 = fig.add_subplot(2, 6, 8, projection="3d")
ax_3d_k2.set_title(r"$\boldsymbol{P}_{k_2}$", fontsize=14)
ax_3d_k3 = fig.add_subplot(2, 6, 9, projection="3d")
ax_3d_k3.set_title(r"$\boldsymbol{P}_{k_3}$", fontsize=14)


def update_k_subplot(ax, q_c, u_c, v_c, k_val):
    """Helper to draw P_k vector (Real & Imag) and sphere on a 3D axis."""
    ax.clear()
    ax.set_axis_off()

    # Extract Real and Imag parts
    q_r, u_r, v_r = q_c.real, u_c.real, v_c.real
    q_i, u_i, v_i = q_c.imag, u_c.imag, v_c.imag

    # Extract A and B vectors
    phi = np.angle(np.dot([q_c, u_c, v_c], [q_c, u_c, v_c])) / 2
    q_c2 = q_c * np.exp(-1j * phi)
    u_c2 = u_c * np.exp(-1j * phi)
    v_c2 = v_c * np.exp(-1j * phi)
    q_A, u_A, v_A = q_c2.real, u_c2.real, v_c2.real
    q_B, u_B, v_B = q_c2.imag, u_c2.imag, v_c2.imag

    # Draw Vectors
    # Real part (Red)
    ax.quiver(
        0,
        0,
        0,
        q_r,
        u_r,
        v_r,
        color="r",
        length=1.0,
        arrow_length_ratio=0.3,
        lw=2,
        label="Real",
    )
    # Imag part (Blue)
    ax.quiver(
        0,
        0,
        0,
        q_i,
        u_i,
        v_i,
        color="b",
        length=1.0,
        arrow_length_ratio=0.3,
        lw=2,
        label="Imag",
    )
    # A vector
    ax.quiver(
        -q_A,
        -u_A,
        -v_A,
        2 * q_A,
        2 * u_A,
        2 * v_A,
        ls="--",
        color="r",
        length=1.0,
        arrow_length_ratio=0,
        lw=1,
        label="A",
    )
    # B vector
    ax.quiver(
        -q_B,
        -u_B,
        -v_B,
        2 * q_B,
        2 * u_B,
        2 * v_B,
        ls="--",
        color="b",
        length=1.0,
        arrow_length_ratio=0,
        lw=1,
        label="B",
    )
    ax.legend(bbox_to_anchor=(0.5, 0), loc="upper center", fontsize=8)

    # Magnitude for scaling (use max of real or imag vector length)
    mag_r = np.sqrt(q_r**2 + u_r**2 + v_r**2)
    mag_i = np.sqrt(q_i**2 + u_i**2 + v_i**2)
    limit = max(mag_r, mag_i)
    if limit < 1e-6:
        limit = 1.0

    # Draw Sphere Grid (Wireframe)
    phi_vals = np.linspace(0, 2 * np.pi, 12)
    theta_vals = np.linspace(-np.pi / 2, np.pi / 2, 8)
    theta_highres = np.linspace(-np.pi / 2, np.pi / 2, 50)
    phi_highres = np.linspace(0, 2 * np.pi, 50)

    # Longitudes
    for phi in phi_vals:
        x = limit * np.cos(theta_highres) * np.cos(phi)
        y = limit * np.cos(theta_highres) * np.sin(phi)
        z = limit * np.sin(theta_highres)
        ax.plot(x, y, z, color="gray", alpha=0.2, lw=0.5)

    # Latitudes
    for theta in theta_vals:
        x = limit * np.cos(theta) * np.cos(phi_highres)
        y = limit * np.cos(theta) * np.sin(phi_highres)
        z = limit * np.sin(theta) * np.ones_like(x)
        ax.plot(x, y, z, color="gray", alpha=0.2, lw=0.5)

    # Draw Axes
    ax.plot([-limit, limit], [0, 0], [0, 0], "k-", lw=1, alpha=0.5)
    ax.plot([0, 0], [-limit, limit], [0, 0], "k-", lw=1, alpha=0.5)
    ax.plot([0, 0], [0, 0], [-limit, limit], "k-", lw=1, alpha=0.5)

    # Add Axis Labels
    ax.text(
        limit * 1.3,
        0,
        0,
        "$\\hat Q$",
        color="black",
        fontsize=10,
        fontweight="bold",
        ha="center",
        va="center",
        alpha=0.5,
    )
    ax.text(
        0,
        limit * 1.3,
        0,
        "$\\hat U$",
        color="black",
        fontsize=10,
        fontweight="bold",
        ha="center",
        va="center",
        alpha=0.5,
    )
    ax.text(
        0,
        0,
        limit * 1.3,
        "$\\hat V$",
        color="black",
        fontsize=10,
        fontweight="bold",
        ha="center",
        va="center",
        alpha=0.5,
    )

    # Title
    ax.set_title(r"$\boldsymbol{P}_{k}$" + f" (k={k_val:.0f})", fontsize=9)

    # Limits
    ax.set_xlim(-limit * 0.7, limit * 0.7)
    ax.set_ylim(-limit * 0.7, limit * 0.7)
    ax.set_zlim(-limit * 0.7, limit * 0.7)


def select_top_k_indices(mag_array, k_vals, n=3):
    """
    Select indices of top n magnitudes, preferring k > 0.
    If fewer than n non-zero magnitudes exist for k > 0,
    fill with k=1, 2, 3...
    """
    # Indices where k > 0
    pos_candidates = np.where(k_vals > 0)[0]

    # Filter for non-zero magnitude (using epsilon)
    non_zero_indices = [i for i in pos_candidates if mag_array[i] > 1e-6]

    # Sort non-zero indices by magnitude descending
    sorted_non_zero = sorted(non_zero_indices, key=lambda i: mag_array[i], reverse=True)

    selected = list(sorted_non_zero)

    # If we have fewer than n non-zero k values, fill with k=1, 2, 3, 4...
    if len(selected) < n:
        max_k = int(np.max(k_vals))
        for k in range(1, max_k + 1):
            if len(selected) >= n:
                break

            # Find index of this k
            idx_arr = np.where(k_vals == k)[0]
            if len(idx_arr) > 0:
                idx = idx_arr[0]
                if idx not in selected:
                    selected.append(idx)

    return selected[:n]


# --- Right: FFT Analysis Plot setup ---
ax_ft_q = fig.add_subplot(3, 2, 2)
ax_ft_q.set_ylabel(r"$\boldsymbol{P}_Q$", fontsize=14)
ax_ft_q.grid(True, linestyle=":", alpha=0.6)
ax_ft_q.set_xlim(-N / 2, N / 2)
plt.setp(ax_ft_q.get_xticklabels(), visible=False)

ax_ft_u = fig.add_subplot(3, 2, 4)
ax_ft_u.set_ylabel(r"$\boldsymbol{P}_U$", fontsize=14)
ax_ft_u.grid(True, linestyle=":", alpha=0.6)
ax_ft_u.set_xlim(-N / 2, N / 2)
plt.setp(ax_ft_u.get_xticklabels(), visible=False)

ax_ft_v = fig.add_subplot(3, 2, 6)
ax_ft_v.set_ylabel(r"$\boldsymbol{P}_V$", fontsize=14)
ax_ft_v.set_xlabel(r"$k$", fontsize=14)
ax_ft_v.grid(True, linestyle=":", alpha=0.6)
ax_ft_v.set_xlim(-N / 2, N / 2)

# ==========================================
# 4. Initial Plot Data
# ==========================================

# --- Initial 3D Trajectory ---
(line_3d,) = ax_3d.plot(Q_line, U_line, V_line, lw=1, color="gray")
scat_3d = ax_3d.scatter(
    xs=Q, ys=U, zs=V, c=np.linspace(0, 1, N), cmap="cool", s=30, alpha=1
)  # type: ignore

# Add Time Colorbar for p-space
cbar_time = fig.colorbar(scat_3d, ax=ax_3d, shrink=1, pad=0.1)
cbar_time.set_label("Time")

# --- Sphere Grid Settings and Storage ---
R = np.max(I_line)
if R == 0:
    R = 1

# Lists to store grid line objects for dynamic updating
sphere_longs = []
sphere_lats = []

# Define grid resolution
phi_vals = np.linspace(0, 2 * np.pi, 12)
theta_vals = np.linspace(-np.pi / 2, np.pi / 2, 8)
theta_highres = np.linspace(-np.pi / 2, np.pi / 2, 200)
phi_highres = np.linspace(0, 2 * np.pi, 200)

# Draw Longitudes and store references
for phi in phi_vals:
    x = R * np.cos(theta_highres) * np.cos(phi)
    y = R * np.cos(theta_highres) * np.sin(phi)
    z = R * np.sin(theta_highres)
    (ln,) = ax_3d.plot(x, y, z, color="gray", alpha=0.3, lw=0.8)
    sphere_longs.append(ln)

# Draw Latitudes and store references
for theta in theta_vals:
    x = R * np.cos(theta) * np.cos(phi_highres)
    y = R * np.cos(theta) * np.sin(phi_highres)
    z = R * np.sin(theta) * np.ones_like(x)  # Z is constant for latitude
    (ln,) = ax_3d.plot(x, y, z, color="gray", alpha=0.3, lw=0.8)
    sphere_lats.append(ln)

# --- Initial FFT Computation ---
q_complex = compute_fft_complex(Q)
u_complex = compute_fft_complex(U)
v_complex = compute_fft_complex(V)

q_mag, q_phase = np.abs(q_complex), np.angle(q_complex)
u_mag, u_phase = np.abs(u_complex), np.angle(u_complex)
v_mag, v_phase = np.abs(v_complex), np.angle(v_complex)

k_indices = np.arange(-N / 2, N / 2)

# --- Initial P_k Subplots ---
p_k_mag_init = np.sqrt(q_mag**2 + u_mag**2 + v_mag**2)
top_indices_init = select_top_k_indices(p_k_mag_init, k_indices, 3)
k_axes_list = [ax_3d_k1, ax_3d_k2, ax_3d_k3]

for i, idx in enumerate(top_indices_init):
    update_k_subplot(
        k_axes_list[i], q_complex[idx], u_complex[idx], v_complex[idx], k_indices[idx]
    )

# --- Initial FFT Scatter Points ---
scat_q = ax_ft_q.scatter(
    k_indices,
    q_mag,
    c=get_colors(q_mag, q_phase, flat_huslmap),
    s=40,
    edgecolors="none",
)

# Add Phase Colorbar above P_Q plot
norm_phase = colors.Normalize(vmin=-np.pi, vmax=np.pi)
sm_phase = plt.cm.ScalarMappable(cmap=flat_huslmap, norm=norm_phase)
sm_phase.set_array([])

# Create a colorbar on the right, spanning the 3 vertical subplots
cbar_phase = fig.colorbar(sm_phase, ax=[ax_ft_q, ax_ft_u, ax_ft_v], aspect=40, pad=0.02)
cbar_phase.set_label("FT complex phase")
cbar_phase.set_ticks([-np.pi, 0, np.pi])
cbar_phase.set_ticklabels([r"$-\pi$", r"$0$", r"$\pi$"])

scat_u = ax_ft_u.scatter(
    k_indices,
    u_mag,
    c=get_colors(u_mag, u_phase, flat_huslmap),
    s=40,
    edgecolors="none",
)
scat_v = ax_ft_v.scatter(
    k_indices,
    v_mag,
    c=get_colors(v_mag, v_phase, flat_huslmap),
    s=40,
    edgecolors="none",
)


def draw_stem(ax, x, y):
    """Helper to draw stems with specific styling."""
    markerline, stemlines, baseline = ax.stem(
        x, y, linefmt="gray", markerfmt="ok", basefmt="gray"
    )
    baseline.set_linestyle("--")
    baseline.set_alpha(0.5)
    baseline.set_linewidth(1.0)
    markerline.set_alpha(0.1)
    markerline.set_markersize(5)
    markerline.set_zorder(2)
    stemlines.set_alpha(0.5)
    stemlines.set_linewidth(1)
    stemlines.set_zorder(1)
    return (markerline, stemlines, baseline)


def remove_stem(stem_container):
    """Helper to safely remove stem plot objects."""
    markerline, stemlines, baseline = stem_container
    markerline.remove()
    stemlines.remove()
    baseline.remove()


# Draw initial stems
stem_q = draw_stem(ax_ft_q, k_indices, q_mag)
stem_u = draw_stem(ax_ft_u, k_indices, u_mag)
stem_v = draw_stem(ax_ft_v, k_indices, v_mag)

# ==========================================
# 5. Slider Controls & Update Function
# ==========================================
# Slider layout definitions
ax_freq_q = plt.axes((0.15, 0.15, 0.15, 0.03))
ax_freq_u = plt.axes((0.15, 0.1, 0.15, 0.03))
ax_freq_v = plt.axes((0.15, 0.05, 0.15, 0.03))
ax_phase_q = plt.axes((0.45, 0.15, 0.15, 0.03))
ax_phase_u = plt.axes((0.45, 0.1, 0.15, 0.03))
ax_phase_v = plt.axes((0.45, 0.05, 0.15, 0.03))
ax_amp_q = plt.axes((0.75, 0.15, 0.15, 0.03))
ax_amp_u = plt.axes((0.75, 0.1, 0.15, 0.03))
ax_amp_v = plt.axes((0.75, 0.05, 0.15, 0.03))

# Initialize Sliders
s_freq_q = Slider(ax_freq_q, "Freq $Q$", 0, 5, valstep=0.5, valinit=init_f_Q)
s_freq_u = Slider(ax_freq_u, "Freq $U$", 0, 5, valstep=0.5, valinit=init_f_U)
s_freq_v = Slider(ax_freq_v, "Freq $V$", 0, 5, valstep=0.5, valinit=init_f_V)
s_phase_0 = Slider(ax_phase_q, "$\\phi_0$", 0, 2 * np.pi, valinit=init_phi_0)
s_phase_qu = Slider(ax_phase_u, "$\\phi_U-\\phi_Q$", 0, 2 * np.pi, valinit=init_phi_QU)
s_phase_uv = Slider(ax_phase_v, "$\\phi_V-\\phi_U$", 0, 2 * np.pi, valinit=init_phi_UV)
s_amp_q = Slider(ax_amp_q, "Amp $Q$", 0, 5.0, valstep=0.01, valinit=init_a_Q)
s_amp_u = Slider(ax_amp_u, "Amp $U$", 0, 5.0, valstep=0.01, valinit=init_a_U)
s_amp_v = Slider(ax_amp_v, "Amp $V$", 0, 5.0, valstep=0.01, valinit=init_a_V)


def update(val):
    global stem_q, stem_u, stem_v

    # --- 1. Calculate new signals ---
    new_Q = generate_signals(s_freq_q.val, s_phase_0.val, s_amp_q.val, time=t)
    new_U = generate_signals(
        s_freq_u.val, s_phase_qu.val + s_phase_0.val, s_amp_u.val, time=t
    )
    new_V = generate_signals(
        s_freq_v.val,
        s_phase_uv.val + s_phase_qu.val + s_phase_0.val,
        s_amp_v.val,
        time=t,
    )

    new_Q_line = generate_signals(s_freq_q.val, s_phase_0.val, s_amp_q.val, time=tt)
    new_U_line = generate_signals(
        s_freq_u.val, s_phase_qu.val + s_phase_0.val, s_amp_u.val, time=tt
    )
    new_V_line = generate_signals(
        s_freq_v.val,
        s_phase_uv.val + s_phase_qu.val + s_phase_0.val,
        s_amp_v.val,
        time=tt,
    )

    # --- 2. Calculate new Intensity (I) and Limit ---
    new_I_line = np.sqrt(new_Q_line**2 + new_U_line**2 + new_V_line**2)
    new_R = np.max(new_I_line)
    if new_R == 0:
        new_R = 1.0

    new_limit = new_R * 0.7

    # --- 3. Update 3D Chart (Axes, Text, Sphere) ---

    # Update axes limits
    ax_3d.set_xlim(-new_limit, new_limit)
    ax_3d.set_ylim(-new_limit, new_limit)
    ax_3d.set_zlim(-new_limit, new_limit)  # type: ignore

    # Update axes lines geometry
    axis_x_line.set_data([-new_limit, new_limit], [0, 0])
    axis_x_line.set_3d_properties([0, 0])  # type: ignore

    axis_y_line.set_data([0, 0], [-new_limit, new_limit])
    axis_y_line.set_3d_properties([0, 0])  # type: ignore

    axis_z_line.set_data([0, 0], [0, 0])
    axis_z_line.set_3d_properties([-new_limit, new_limit])  # type: ignore

    # Update Label Positions
    label_q.set_position((new_limit * 1.2, 0))
    label_q.set_3d_properties(0, zdir="z")

    label_u.set_position((0, new_limit * 1.2))
    label_u.set_3d_properties(0, zdir="z")

    label_v.set_position((0, 0))
    label_v.set_3d_properties(new_limit * 1.2, zdir="z")

    # Update Sphere Grid
    # Update Longitudes
    for ln, phi in zip(sphere_longs, phi_vals):
        x = new_R * np.cos(theta_highres) * np.cos(phi)
        y = new_R * np.cos(theta_highres) * np.sin(phi)
        z = new_R * np.sin(theta_highres)
        ln.set_data(x, y)
        ln.set_3d_properties(z)

    # Update Latitudes
    for ln, theta in zip(sphere_lats, theta_vals):
        x = new_R * np.cos(theta) * np.cos(phi_highres)
        y = new_R * np.cos(theta) * np.sin(phi_highres)
        z = new_R * np.sin(theta) * np.ones_like(x)
        ln.set_data(x, y)
        ln.set_3d_properties(z)

    # --- 4. Update Signal Trajectory and Scatter ---
    line_3d.set_data(new_Q_line, new_U_line)
    line_3d.set_3d_properties(new_V_line)  # type: ignore
    scat_3d._offsets3d = (new_Q, new_U, new_V)

    # --- 5. Update FFT Data and Plots ---
    nq_complex = compute_fft_complex(new_Q)
    nu_complex = compute_fft_complex(new_U)
    nv_complex = compute_fft_complex(new_V)

    nq_mag, nq_phase = np.abs(nq_complex), np.angle(nq_complex)
    nu_mag, nu_phase = np.abs(nu_complex), np.angle(nu_complex)
    nv_mag, nv_phase = np.abs(nv_complex), np.angle(nv_complex)

    # Update P_k subplots
    p_k_mag = np.sqrt(nq_mag**2 + nu_mag**2 + nv_mag**2)
    top_indices = select_top_k_indices(p_k_mag, k_indices, 3)

    for i, idx in enumerate(top_indices):
        update_k_subplot(
            k_axes_list[i],
            nq_complex[idx],
            nu_complex[idx],
            nv_complex[idx],
            k_indices[idx],
        )

    # Remove old stems and draw new ones
    remove_stem(stem_q)
    stem_q = draw_stem(ax_ft_q, k_indices, nq_mag)
    remove_stem(stem_u)
    stem_u = draw_stem(ax_ft_u, k_indices, nu_mag)
    remove_stem(stem_v)
    stem_v = draw_stem(ax_ft_v, k_indices, nv_mag)

    # Update scatter positions
    scat_q.set_offsets(np.c_[k_indices, nq_mag])
    scat_u.set_offsets(np.c_[k_indices, nu_mag])
    scat_v.set_offsets(np.c_[k_indices, nv_mag])

    # Update scatter colors
    scat_q.set_facecolors(get_colors(nq_mag, nq_phase, flat_huslmap))  # type: ignore
    scat_u.set_facecolors(get_colors(nu_mag, nu_phase, flat_huslmap))  # type: ignore
    scat_v.set_facecolors(get_colors(nv_mag, nv_phase, flat_huslmap))  # type: ignore

    # Rescale FFT Y-axis
    ax_ft_q.set_ylim(None, max(nq_mag.max(), 0.1) * 1.2)
    ax_ft_u.set_ylim(None, max(nu_mag.max(), 0.1) * 1.2)
    ax_ft_v.set_ylim(None, max(nv_mag.max(), 0.1) * 1.2)

    fig.canvas.draw_idle()


# Bind events
for s in [
    s_freq_q,
    s_freq_u,
    s_freq_v,
    s_phase_0,
    s_phase_qu,
    s_phase_uv,
    s_amp_q,
    s_amp_u,
    s_amp_v,
]:
    s.on_changed(update)

plt.show()
