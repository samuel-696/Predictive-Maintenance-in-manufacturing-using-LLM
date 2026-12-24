# Predictive Maintenance for Turbofan Engines

Estimates engine health from sensor data, recommends a maintenance action, and explains that recommendation in plain English.

- **Health prediction:** a bidirectional LSTM scores engine health from 0 to 1.
- **Decision making:** a PPO agent chooses to do nothing, inspect, repair or replace.
- **Explanations:** an LLM (Gemini, OpenAI or Anthropic) explains the decision, with a rule-based fallback.
- **Dashboard:** a Streamlit app shows health trends, sensor readings, actions and costs, and accepts custom CSV files.

## How it works

```
Sensor data → LSTM (health score) → PPO agent (action) → LLM (explanation) → Dashboard
```

## Dataset

[NASA C-MAPSS](https://data.nasa.gov/), subset FD001: 100 run-to-failure engine trajectories.

- 14 of the 21 sensors are used; 7 near-constant sensors are dropped.
- Inputs are standardized and split into windows of 30 time steps.
- The health label is `min(RUL, 125) / 125`, where RUL is the remaining useful life.

## Getting started

Requires Python 3.10+. A GPU is optional.

```bash
git clone <repo-url>
cd PdM

python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

pip install torch               # for CUDA builds, see pytorch.org
pip install -r requirements.txt
```

Train the models and start the dashboard:

```bash
python pipeline.py              # LSTM and PPO
python pipeline.py --skip-ppo   # LSTM only (faster, uses a heuristic for actions)

streamlit run app.py
```

For LLM explanations, set one API key. Without a key, rule-based explanations are used.

```bash
export GEMINI_API_KEY=your_key      # or OPENAI_API_KEY / ANTHROPIC_API_KEY
```

## Model details

**LSTM**

| Setting | Value |
|---|---|
| Layers | 2, bidirectional |
| Hidden size | 64 per direction |
| Dropout | 0.2 |
| Loss | MSE |
| Optimizer | Adam with ReduceLROnPlateau |

**PPO** (Stable-Baselines3)

| Setting | Value |
|---|---|
| Policy network | MLP (128, 128) |
| Learning rate | 3e-4 |
| Discount factor | 0.99 |
| Total timesteps | 100,000 |

| Action | Cost |
|---|---|
| Do nothing | $0 |
| Inspect | $50 |
| Repair | $300 |
| Replace | $800 |

The reward penalizes cost, downtime, failures and unnecessary replacements, and rewards keeping the engine healthy and acting early.

## Project structure

```
PdM/
├── app.py               # Streamlit dashboard
├── pipeline.py          # Training pipeline
├── config.py            # Hyperparameters and settings
├── data_generator.py    # Data loading and preprocessing
├── lstm_model.py        # LSTM model
├── maintenance_env.py   # Gymnasium environment
├── train_ppo.py         # PPO training
├── explainer.py         # LLM explanations
├── requirements.txt
├── CMAPSSData.zip       # Dataset
└── assets/              # Saved models (created during training)
```

All hyperparameters and the LLM provider can be changed in `config.py`.
