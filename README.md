# Pokémon TCG AI Battle Challenge - Group 17

Autonomous Agent Design for Imperfect-Information Card Games: A Comparative Study in the Pokémon Trading Card Game (PTCG) AI Battle Challenge Playground (Kaggle).

## Project Overview

- **Course:** Artificial Intelligence Course Project
- **Group:** Group 17
- **Members:**
  - Asad Ali Lodhi (Student ID: 08157) — Heuristic / Rule-Based Expert Agent
  - Syed Hamza Ahmed (Student ID: 08401) — Search-Based Planning Agent
  - Hanzala M. Khan (Student ID: 08521) — Reinforcement Learning Agent
- **Target Competition:** [The Pokémon Company - PTCG AI Battle Challenge Playground](https://www.kaggle.com/competitions/the-pokemon-company-ptcg-ai-battle-challenge-playground)
- **Simulation Engine:** `kaggle-environments` with native `cabt` engine.

---

## Directory Layout

```
ai-ptcg-battle/
├── .gitignore
├── README.md
├── requirements.txt
├── data/
│   ├── deck.csv                   # Chosen fixed 60-card starter deck
│   └── card_reference/            # Verified card & enum metadata for the deck
├── src/
│   ├── __init__.py
│   ├── env/                       # Environment wrapper & simulator runners
│   │   ├── __init__.py
│   │   └── local_runner.py        # Local match runner (single & Bo3 evaluator)
│   ├── parsing/                   # Shared parser (Component A in proposal)
│   │   ├── __init__.py
│   │   └── state_extractor.py     # Converts raw obs_dict -> structured features
│   └── agents/
│       ├── __init__.py
│       ├── random_agent.py        # Sanity check baseline
│       ├── heuristic_agent/       # Member 1: Domain-rule expert agent
│       │   ├── __init__.py
│       │   └── agent.py
│       ├── search_agent/          # Member 2: Determinized Monte Carlo search
│       │   ├── __init__.py
│       │   ├── agent.py
│       │   ├── determinization.py
│       │   ├── rollout.py
│       │   └── state_evaluator.py
│       └── rl_agent/              # Member 3: Action-masked DQN / Policy Network
│           ├── __init__.py
│           ├── model.py
│           ├── agent.py
│           └── train.py
├── evaluation/
│   ├── __init__.py
│   ├── tournament.py              # Round-robin benchmark runner
│   └── plots.py                   # Win-rate matrices & inference time graphs
└── submission/
    ├── package.py                 # Automated script to bundle main.py + deck.csv into .tar.gz
    └── main_template.py           # Boilerplate Kaggle submission wrapper
```

---

## Setup & Quickstart

### 1. Environment Setup
```powershell
# Activate the virtual environment
.\.venv\Scripts\Activate.ps1

# Install requirements
pip install -r requirements.txt
```

### 2. Run a Local Test Match
```powershell
python -m src.env.local_runner
```

### 3. Run Heuristic Showcase Demo
```powershell
python demo.py --open
```

### 4. Run Agent Tournament
```powershell
python -m evaluation.tournament --matches 10
```

### 5. Package Submission for Kaggle
```powershell
python -m submission.package --agent heuristic
python -m submission.package --agent rl
```

### 6. Train the RL Agent
See [results](docs/RL_RESULTS.md).
```powershell
python -m src.agents.rl_agent.train --reward shaped --seed 0 --episodes 24000
```
