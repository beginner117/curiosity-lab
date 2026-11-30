
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import butter, sosfilt

# Simulation parameters
fs = 1000
duration = 20
t = np.arange(0, duration, 1/fs)

# Artificial seismic disturbance
np.random.seed(42)

noise = np.random.normal(0, 1, len(t))

sos = butter(
    4, [1, 30],
    btype="bandpass",
    fs=fs,
    output="sos"
)

seismic = sosfilt(sos, noise)

# Add low-frequency disturbances
seismic += 0.5 * np.sin(2*np.pi*2*t)
seismic += 0.2 * np.sin(2*np.pi*8*t)

# Sensor measurement noise
sensor_noise = np.random.normal(
    0, 0.05, len(t)
)

sensor_signal = seismic + sensor_noise

plt.figure(figsize=(12, 4))
plt.plot(t, seismic, label="True seismic motion")
plt.plot(t, sensor_signal, alpha=0.5,
         label="Sensor measurement")

plt.xlabel("Time (s)")
plt.ylabel("Amplitude")
plt.legend()
plt.title("Simulated seismic sensor")
plt.show()

# Prepare time-series dataset
window = 100

X = []
Y = []

for i in range(len(sensor_signal) - window - 1):
    X.append(sensor_signal[i:i+window])
    Y.append(seismic[i+window])

X = np.array(X)
Y = np.array(Y)

# Convert to PyTorch tensors
X = torch.tensor(X, dtype=torch.float32)
Y = torch.tensor(Y, dtype=torch.float32).reshape(-1, 1)

# Neural network
class SeismicPredictor(nn.Module):

    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(window, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )

    def forward(self, x):
        return self.network(x)


model = SeismicPredictor()

criterion = nn.MSELoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)

# Training
for epoch in range(30):

    prediction = model(X)

    loss = criterion(prediction, Y)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if epoch % 5 == 0:
        print(
            f"Epoch {epoch}, "
            f"Loss: {loss.item():.6f}"
        )

print("Training completed")

class LIFNeuron:

    def __init__(
        self,
        tau=0.02,
        threshold=1.0,
        reset=0.0,
        dt=0.001
    ):

        self.tau = tau
        self.threshold = threshold
        self.reset = reset
        self.dt = dt

        self.v = reset

    def update(self, current):

        self.v += (
            self.dt / self.tau
        ) * (-self.v + current)

        spike = 0

        if self.v >= self.threshold:

            spike = 1
            self.v = self.reset

        return self.v, spike


# Simulate neuron
neuron = LIFNeuron()

time = np.arange(0, 1, 0.001)

input_signal = (
    1.5 * np.sin(2*np.pi*5*time)
    + 0.5
)

membrane = []
spikes = []

for current in input_signal:

    voltage, spike = neuron.update(current)

    membrane.append(voltage)
    spikes.append(spike)

plt.figure(figsize=(12, 5))

plt.subplot(2, 1, 1)
plt.plot(time, input_signal)
plt.ylabel("Input")

plt.subplot(2, 1, 2)
plt.plot(time, membrane)
plt.scatter(
    time[np.array(spikes) == 1],
    np.ones(sum(spikes)),
    color="red",
    label="Spikes"
)

plt.ylabel("Membrane potential")
plt.xlabel("Time (s)")
plt.legend()

plt.tight_layout()
plt.show()


# Physical sensor parameters
fs = 1000
dt = 1/fs

natural_frequency = 10       # Hz
damping = 0.7
sensitivity = 1.0

# Simulation time
t = np.arange(0, 20, dt)

# Simulated seismic disturbance
np.random.seed(42)

ground_motion = (
    0.5*np.sin(2*np.pi*2*t)
    + 0.2*np.sin(2*np.pi*8*t)
    + 0.05*np.random.randn(len(t))
)

# Second-order sensor transfer function:
#
# H(s) = sensitivity * wn^2 /
#        (s^2 + 2*zeta*wn*s + wn^2)

wn = 2*np.pi*natural_frequency

# Discrete approximation using a bilinear transform
from scipy.signal import cont2discrete

num = [sensitivity * wn**2]
den = [1, 2*damping*wn, wn**2]

b, a, _ = cont2discrete(
    (num, den),
    dt,
    method="bilinear"
)

# Sensor output
sensor_output = lfilter(
    np.squeeze(b),
    np.squeeze(a),
    ground_motion
)

# Add measurement noise
sensor_output += 0.01*np.random.randn(len(t))

plt.figure(figsize=(12, 5))

plt.plot(t, ground_motion,
         label="Ground motion")

plt.plot(t, sensor_output,
         label="Sensor output",
         alpha=0.8)

plt.xlabel("Time (s)")
plt.ylabel("Amplitude")
plt.title("Physical sensor simulation")
plt.legend()
plt.grid()
plt.show()

class SeismicANN(nn.Module):

    def __init__(self, input_size=100):

        super().__init__()

        self.layers = nn.Sequential(

            nn.Linear(input_size, 64),
            nn.ReLU(),

            nn.Linear(64, 32),
            nn.ReLU(),

            nn.Linear(32, 1)

        )

    def forward(self, x):

        return self.layers(x)


# Create model
model = SeismicANN(input_size=100)

# Example input
sample = torch.randn(1, 100)

# Predict future seismic disturbance
prediction = model(sample)

print("Predicted disturbance:", prediction.item())

