import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from matplotlib.animation import FuncAnimation

df = pd.read_csv("../../../freemocap_data/recording_sessions/import_video_folder/output_data/mediapipe_body_3d_xyz.csv")

n_frames, n_cols = df.shape
n_joints = n_cols // 3
points = df.values.reshape(n_frames, n_joints, 3)

print(f"Loaded {n_frames} frames with {n_joints} joints each")

connections = [
        (11, 13), (13, 15),
        (12, 14), (14, 16),
        (11, 12),
        (23, 24),
        (11, 23), (12, 24),
        (23, 25), (25, 27), (27, 29), (29, 31),
        (24, 26), (26, 28), (28, 30), (30, 32)
]

fig = plt.figure(figsize=(7, 7))
ax = fig.add_subplot(111, projection='3d')

ax.set_xlabel('X')
ax.set_ylabel('Y')
ax.set_zlabel('Z')
ax.set_title("freemocap 3d skeleton animation")

x_min, x_max = points[:, :, 0].min(), points[:, :, 0].max()
y_min, y_max = points[:, :, 1].min(), points[:, :, 2].max()
z_min, z_max = points[:, :, 2].min(), points[:, :, 2].max()

ax.set_xlim([x_min, x_max])
ax.set_ylim([y_min, y_max])
ax.set_zlim([z_min, z_max])
ax.view_init(elev=15, azim=-70)

# === 4️⃣ Initialize plot elements ===
scatter = ax.scatter([], [], [], c='r', s=20)
lines = [ax.plot([], [], [], c='b', lw=2)[0] for _ in connections]

# === 5️⃣ Update function for animation ===
def update(frame):
    pose = points[frame]
    scatter._offsets3d = (pose[:, 0], pose[:, 1], pose[:, 2])

    for line, (i, j) in zip(lines, connections):
        x = [pose[i, 0], pose[j, 0]]
        y = [pose[i, 1], pose[j, 1]]
        z = [pose[i, 2], pose[j, 2]]
        line.set_data(x, y)
        line.set_3d_properties(z)

    ax.set_title(f"Frame {frame}/{n_frames}")
    return scatter, *lines

# === 6️⃣ Create the animation ===
ani = FuncAnimation(fig, update, frames=n_frames, interval=30, blit=False)

plt.show()
