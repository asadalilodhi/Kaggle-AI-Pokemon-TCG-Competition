# Pokémon TCG AI Battle Challenge - Group 17

Autonomous Agent Design for Imperfect-Information Card Games: A Comparative Study in the Pokémon Trading Card Game (PTCG) AI Battle Challenge Playground (Kaggle).

## Project Overview

- **Course:** Artificial Intelligence Course Project
- **Group:** Group 17
- **Members:**
  - Asad Ali Lodhi (Student ID: 08157)
  - Syed Hamza Ahmed (Student ID: 08401)
  - Hanzala M. Khan (Student ID: 08521)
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
│   └── card_reference/            # Cached card metadata (from cabt.all_card_data)
├── src/
│   ├── __init__.py
│   ├── env/                       # Environment wrapper & simulator runners
│   │   ├── __init__.py
│   │   └── local_runner.py        # Local match runner (Bo3 evaluator)
│   ├── parsing/                   # Shared parser (Component A in proposal)
│   │   ├── __init__.py
│   │   └── state_extractor.py     # Converts raw obs_dict -> structured features
│   └── agents/
│       ├── __init__.py
│       ├── random_agent.py        # Sanity check baseline
│       ├── heuristic_agent/       # Member 1: Domain-rule expert agent
│       │   ├── __init__.py
│       │   └── agent.py
│       ├── search_agent/          # Member 2: Expectimax / MCTS determinization
│       │   ├── __init__.py
│       │   └── agent.py
│       └── rl_agent/              # Member 3: Action-masked DQN / Policy Network
│           ├── __init__.py
│           ├── model.py
│           ├── agent.py
│           └── train.py
├── evaluation/
│   ├── __init__.py
│   ├── tournament.py              # 200+ match round-robin runner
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

### 3. Run Agent Tournament
```powershell
python -m evaluation.tournament --matches 10
```

### 4. Package Submission for Kaggle
```powershell
python -m submission.package --agent heuristic
```

Hamza