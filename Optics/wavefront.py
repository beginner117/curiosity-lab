
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import time

from sklearn.metrics import mean_squared_error, mean_absolute_error
from scipy.signal import welch

# CONFIGURATION


np.random.seed(42)
torch.manual_seed(42)

FS = 500
DT = 1 / FS
DURATION = 8
N = int(FS * DURATION)

WINDOW = 50
HORIZON = 5
EPISODES = 60

EPOCHS = 25
BATCH_SIZE = 256

DEVICE = "cpu"

# Sensor parameters (illustrative)
SENSITIVITY = 3.6
EXCITATION_CURRENT = 1.0
EXCITATION_FREQUENCY = 10000
SENSOR_BANDWIDTH = 100
SENSOR_NOISE = 0.001

# Actuator parameters (illustrative)
KF = 0.7
KE = 0.7
R = 4.0
L = 0.02
MAX_CURRENT = 0.15
MAX_VOLTAGE = 1.0

# Mechanical parameters (illustrative)
MASS = 10.0
DAMPING = 10.0
STIFFNESS = 1000.0

EFFECTIVE_SENSITIVITY = SENSITIVITY * EXCITATION_CURRENT


def seismic_noise(t, rng):

    f1 = rng.uniform(0.5, 2.0)
    f2 = rng.uniform(3.0, 8.0)

    a1 = rng.uniform(0.02, 0.08)
    a2 = rng.uniform(0.005, 0.03)

    signal = (
        a1 * np.sin(2*np.pi*f1*t)
        + a2 * np.sin(2*np.pi*f2*t)
    )

    white = rng.normal(0, 1, len(t))
    coloured = np.zeros(len(t))

    for i in range(1, len(t)):
        coloured[i] = 0.98*coloured[i-1] + 0.02*white[i]

    return signal + 0.02*coloured


class Sensor:

    def __init__(self):

        tau = 1 / (2*np.pi*SENSOR_BANDWIDTH)

        self.alpha = DT / (tau + DT)

    def measure(self, displacement, rng):

        ideal = EFFECTIVE_SENSITIVITY * displacement

        voltage = np.zeros(len(displacement))

        for i in range(1, len(voltage)):

            voltage[i] = (
                voltage[i-1]
                + self.alpha*(ideal[i]-voltage[i-1])
            )

        voltage += rng.normal(
            0, SENSOR_NOISE, len(voltage)
        )

        return voltage

    def calibrate(self, voltage):

        return voltage / EFFECTIVE_SENSITIVITY


class Actuator:

    def __init__(self):

        self.current = 0.0

    def step(self, voltage, velocity):

        back_emf = KE * velocity

        di = (
            voltage - R*self.current - back_emf
        ) / L

        self.current += di * DT

        self.current = np.clip(
            self.current, -MAX_CURRENT, MAX_CURRENT
        )

        force = KF * self.current

        return self.current, force


# ==========================================================
# SYSTEM
# ==========================================================

def simulate(seed):

    rng = np.random.default_rng(seed)

    t = np.arange(N)*DT

    disturbance = seismic_noise(t, rng)

    sensor = Sensor()
    actuator = Actuator()

    displacement = np.zeros(N)
    velocity = np.zeros(N)

    current = np.zeros(N)
    force = np.zeros(N)
    voltage = np.zeros(N)

    command = rng.normal(0, 0.25, N)

    for i in range(1, N):

        voltage[i] = np.clip(
            command[i], -MAX_VOLTAGE, MAX_VOLTAGE
        )

        current[i], force[i] = actuator.step(
            voltage[i], velocity[i-1]
        )

        acceleration = (
            disturbance[i] + force[i]
            - DAMPING*velocity[i-1]
            - STIFFNESS*displacement[i-1]
        ) / MASS

        velocity[i] = (
            velocity[i-1] + acceleration*DT
        )

        displacement[i] = (
            displacement[i-1] + velocity[i]*DT
        )

    displacement_mm = displacement*1000

    sensor_voltage = sensor.measure(
        displacement_mm, rng
    )

    measured_position = sensor.calibrate(sensor_voltage)

    return {
        "time": t,
        "disturbance": disturbance,
        "displacement": displacement_mm,
        "velocity": velocity,
        "current": current,
        "force": force,
        "voltage": sensor_voltage,
        "measured_position": measured_position
    }


# ==========================================================
#  GENERATE DATASETS
# ==========================================================

print("Generating datasets...")

data = [
    simulate(42+i)
    for i in range(EPISODES)
]


def create_dataset(episodes):

    X, Y = [], []

    for ep in episodes:

        features = np.column_stack([
            ep["voltage"],
            ep["current"]
        ])

        target = ep["displacement"]

        for i in range(WINDOW, len(features)-HORIZON):

            X.append(features[i-WINDOW:i])

            Y.append(target[i+HORIZON])

    return (
        np.asarray(X, dtype=np.float32),
        np.asarray(Y, dtype=np.float32)
    )


# Split complete episodes

n_train = int(0.70*EPISODES)
n_val = int(0.15*EPISODES)

X_train, Y_train = create_dataset(data[:n_train])

X_val, Y_val = create_dataset(
    data[n_train:n_train+n_val]
)

X_test, Y_test = create_dataset(
    data[n_train+n_val:]
)


xm = X_train.mean(axis=(0,1), keepdims=True)
xs = X_train.std(axis=(0,1), keepdims=True) + 1e-8

ym = Y_train.mean()
ys = Y_train.std() + 1e-8

def norm_x(x):
    return (x-xm)/xs

def norm_y(y):
    return (y-ym)/ys

def denorm_y(y):
    return y*ys+ym


X_train = torch.tensor(norm_x(X_train))
X_val = torch.tensor(norm_x(X_val))
X_test = torch.tensor(norm_x(X_test))

Y_train = torch.tensor(
    norm_y(Y_train).reshape(-1,1)
)

Y_val = torch.tensor(
    norm_y(Y_val).reshape(-1,1)
)

Y_test = torch.tensor(
    norm_y(Y_test).reshape(-1,1)
)


# ==========================================================
# ANN
# ==========================================================

class ANN(nn.Module):

    def __init__(self):

        super().__init__()

        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(WINDOW*2,128),
            nn.ReLU(),
            nn.Linear(128,64),
            nn.ReLU(),
            nn.Linear(64,32),
            nn.ReLU(),
            nn.Linear(32,1)
        )

    def forward(self,x):

        return self.net(x)


# ==========================================================
# SNN
# ==========================================================

class Spike(torch.autograd.Function):

    @staticmethod
    def forward(ctx,v):

        ctx.save_for_backward(v)

        return (v>=1).float()

    @staticmethod
    def backward(ctx,grad):

        v, = ctx.saved_tensors

        s = torch.sigmoid(5*(v-1))

        derivative = 5*s*(1-s)

        return grad*derivative


class SNN(nn.Module):

    def __init__(self):

        super().__init__()

        self.beta = 0.90

        self.input_layer = nn.Linear(2,64)

        self.output_layer = nn.Linear(64,1)

    def forward(self,x):

        batch = x.shape[0]

        membrane = torch.zeros(
            batch,64,device=x.device
        )

        spikes_total = torch.zeros_like(membrane)

        for step in range(WINDOW):

            current = self.input_layer(
                x[:,step,:]
            )

            membrane = self.beta*membrane+current

            spikes = Spike.apply(membrane)

            membrane = membrane-spikes.detach()

            spikes_total += spikes

        firing_rate = spikes_total/WINDOW

        return self.output_layer(firing_rate)


# ==========================================================
# TRAINING
# ==========================================================

def train(model,name):

    optimizer = torch.optim.Adam(
        model.parameters(),lr=0.001
    )

    loss_fn = nn.MSELoss()

    train_loss = []
    val_loss = []

    best_loss = float("inf")
    best_weights = None

    for epoch in range(EPOCHS):

        model.train()

        indices = torch.randperm(len(X_train))

        total = 0

        for start in range(0,len(X_train),BATCH_SIZE):

            idx = indices[start:start+BATCH_SIZE]

            xb = X_train[idx]
            yb = Y_train[idx]

            optimizer.zero_grad()

            prediction = model(xb)

            loss = loss_fn(prediction,yb)

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),1.0
            )

            optimizer.step()

            total += loss.item()*len(idx)

        tr = total/len(X_train)

        model.eval()

        with torch.no_grad():

            vl = loss_fn(
                model(X_val),Y_val
            ).item()

        train_loss.append(tr)
        val_loss.append(vl)

        if vl < best_loss:

            best_loss = vl

            best_weights = {
                k:v.clone()
                for k,v in model.state_dict().items()
            }

        if (epoch+1)%5 == 0:

            print(
                f"{name} Epoch {epoch+1}: "
                f"Train={tr:.6f}, Validation={vl:.6f}"
            )

    model.load_state_dict(best_weights)

    return train_loss,val_loss


ann = ANN()
snn = SNN()

print("\nTraining ANN...")
ann_train,ann_val = train(ann,"ANN")

print("\nTraining SNN...")
snn_train,snn_val = train(snn,"SNN")


# ==========================================================
# EVALUATION
# ==========================================================

def evaluate(model):

    model.eval()

    with torch.no_grad():

        pred = model(X_test).numpy().flatten()

    pred = denorm_y(pred)

    actual = denorm_y(
        Y_test.numpy().flatten()
    )

    return {
        "actual":actual,
        "prediction":pred,
        "RMSE":np.sqrt(mean_squared_error(actual,pred)),
        "MAE":mean_absolute_error(actual,pred),
        "MSE":mean_squared_error(actual,pred)
    }


ann_results = evaluate(ann)
snn_results = evaluate(snn)


latest_voltage = (
    X_test[:,-1,0].numpy()*xs[0,0,0]
    + xm[0,0,0]
)

baseline = latest_voltage/EFFECTIVE_SENSITIVITY

actual = ann_results["actual"]

baseline_rmse = np.sqrt(
    mean_squared_error(actual,baseline)
)


# ==========================================================
#LATENCY 
# ==========================================================

def benchmark(model,repetitions=300):

    model.eval()

    sample = X_test[:1]

    with torch.no_grad():

        for _ in range(20):
            model(sample)

        start = time.perf_counter()

        for _ in range(repetitions):
            model(sample)

        elapsed = time.perf_counter()-start

    return elapsed*1000/repetitions


def resources(model):

    parameters = sum(
        p.numel() for p in model.parameters()
    )

    return {
        "parameters":parameters,
        "FP32_KB":parameters*4/1024,
        "INT8_KB_estimate":parameters/1024
    }


for name,model,result in [
    ("ANN",ann,ann_results),
    ("SNN",snn,snn_results)
]:

    print("\n",name)

    print("RMSE:",result["RMSE"],"mm")
    print("MAE:",result["MAE"],"mm")
    print("MSE:",result["MSE"])

    print("CPU latency:",benchmark(model),"ms")

    print("Resources:",resources(model))

print("\nBaseline RMSE:",baseline_rmse,"mm")


# ==========================================================
# PHYSICAL SYSTEM 
# ==========================================================

example = data[-1]

fig,ax = plt.subplots(4,1,figsize=(12,10))

ax[0].plot(
    example["time"],example["disturbance"]
)
ax[0].set_ylabel("Force (N)")
ax[0].set_title("Seismic disturbance")

ax[1].plot(
    example["time"],example["displacement"]
)
ax[1].set_ylabel("Displacement (mm)")
ax[1].set_title("Mechanical response")

ax[2].plot(
    example["time"],example["voltage"]
)
ax[2].set_ylabel("Voltage (V)")
ax[2].set_title("Sensor output")

ax[3].plot(
    example["time"],example["current"]
)
ax[3].set_ylabel("Current (A)")
ax[3].set_xlabel("Time (s)")
ax[3].set_title("Actuator current")

plt.tight_layout()
#plt.savefig("physical_system.png",dpi=300)
plt.show()


# ==========================================================
# ANN VS SNN PREDICTION
# ==========================================================

limit = min(500,len(actual))

plt.figure(figsize=(12,5))

plt.plot(
    actual[:limit],label="Reference"
)

plt.plot(
    ann_results["prediction"][:limit],label="ANN"
)

plt.plot(
    snn_results["prediction"][:limit],label="SNN"
)

plt.xlabel("Test sample")
plt.ylabel("Displacement (mm)")

plt.title("ANN vs SNN displacement prediction")

plt.legend()
plt.grid()
plt.tight_layout()

#plt.savefig("ann_snn_comparison.png",dpi=300)
plt.show()


plt.figure(figsize=(10,5))

plt.plot(ann_train,label="ANN training")
plt.plot(ann_val,label="ANN validation")

plt.plot(snn_train,label="SNN training")
plt.plot(snn_val,label="SNN validation")

plt.xlabel("Epoch")
plt.ylabel("MSE loss")

plt.title("ANN and SNN training convergence")

plt.legend()
plt.grid()
plt.tight_layout()

#plt.savefig("training_curves.png",dpi=300)
plt.show()


# ==========================================================
#  ANALYSIS
# ==========================================================

freq,actual_psd = welch(
    actual,fs=FS,nperseg=min(512,len(actual))
)

_,ann_psd = welch(
    ann_results["prediction"],
    fs=FS,nperseg=min(512,len(actual))
)

_,snn_psd = welch(
    snn_results["prediction"],
    fs=FS,nperseg=min(512,len(actual))
)

plt.figure(figsize=(10,5))

plt.semilogy(freq,actual_psd,label="Reference")
plt.semilogy(freq,ann_psd,label="ANN")
plt.semilogy(freq,snn_psd,label="SNN")

plt.xlabel("Frequency (Hz)")
plt.ylabel("PSD")

plt.title("Frequency-domain prediction comparison")

plt.legend()
plt.grid()
plt.tight_layout()

#plt.savefig("frequency_analysis.png",dpi=300)
plt.show()


torch.save(ann.state_dict(),"ann_model.pth")
torch.save(snn.state_dict(),"snn_model.pth")
