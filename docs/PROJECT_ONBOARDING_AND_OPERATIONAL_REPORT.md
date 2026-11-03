# Project Operational Onboarding & Status Report
**Course:** CS 4001 / Artificial Intelligence  
**Group No:** Group 17  
**Project Title:** Autonomous Agent Design for Imperfect-Information Card Games: A Comparative Study in the Pokémon TCG AI Battle Challenge  
**Selected Competition:** The Pokémon Company - PTCG AI Battle Challenge Playground (Kaggle)  
**Date:** November 3, 2026  

---

### Group Members & Division of Tracks
* **Asad Ali Lodhi (Student ID: 08157)** — Track 1: Heuristic / Rule-Based Expert Agent
* **Syed Hamza Ahmed (Student ID: 08401)** — Track 2: Search-Based Planning Agent (Determinized Expectimax / MCTS)
* **Hanzala M. Khan (Student ID: 08521)** — Track 3: Reinforcement Learning Agent (Action-Masked DQN / Policy Network)

---

## 1. Executive Summary & Current Foundation

The initial phase ("the birth process") of the project is complete. The repository has been structured, initialized with Git version control, and fully integrated with the official Pokémon Trading Card Game simulation environment (`kaggle-environments` and the native C++ `cabt` engine). 

All foundational components are in place and verified to execute without errors on local hardware. The environment is now ready for each team member to clone the repository, run isolated baseline experiments, make algorithm adjustments on their respective branches, and benchmark their agents locally and against the Kaggle competition specification.

### Key Milestones Achieved
1. **Engine Verification:** Successfully installed and integrated `kaggle-environments` 1.33.3, PyTorch 2.15.0, pandas, numpy, and matplotlib/seaborn. Local battles run in seconds using native C++ simulation libraries (`cg.dll` on Windows).
2. **Fixed 60-Card Starter Deck:** Extracted, verified, and saved the official 60-card starter deck configuration (`data/deck.csv`).
3. **Shared State Parser:** Implemented an imperfect-information feature extractor (`src/parsing/state_extractor.py`) that handles hidden opponent cards, board state tracking, and converts observations into numerical tensors for machine learning.
4. **4-Agent Benchmark Suite:** Established working implementations of:
   * **Random Baseline Agent** (`src/agents/random_agent.py`)
   * **Domain Heuristic Agent** (`src/agents/heuristic_agent/agent.py`)
   * **Search Agent Skeleton** (`src/agents/search_agent/agent.py`)
   * **RL Agent Skeleton** (`src/agents/rl_agent/`)
5. **Evaluation Harness:** Automated local single games, Best-of-3 (Bo3) matches with alternating turns, and full 4-agent round-robin tournaments.
6. **Kaggle Packager:** Created a script (`submission/package.py`) that validates submission constraints and bundles top-level `main.py` and `deck.csv` into a `.tar.gz` archive under the 197.7 MiB limit.

---

## 2. Repository Architecture

The codebase follows a modular layout designed to allow independent agent development without merge conflicts:

```
ai-ptcg-battle/
├── .gitignore                     # Ignores .venv, checkpoints (*.pth), cache, archives
├── README.md                      # Repository quickstart and summary
├── requirements.txt               # Locked project dependencies
├── AI_Project_Proposal_Group_17.pdf
├── PokeProject.pdf
├── data/
│   ├── deck.csv                   # Validated 60-card starter deck (mandatory for submission)
│   └── card_reference/            # Cached card metadata (.gitkeep)
├── src/
│   ├── __init__.py
│   ├── env/                       # Environment wrapper & match runners
│   │   ├── __init__.py
│   │   └── local_runner.py        # Local match runner (Single & Bo3 series)
│   ├── parsing/                   # Shared Component A (State Parser)
│   │   ├── __init__.py
│   │   └── state_extractor.py     # Converts raw obs_dict -> structured state & features
│   └── agents/
│       ├── __init__.py
│       ├── random_agent.py        # Baseline benchmark agent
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
│   ├── tournament.py              # 4-agent round-robin tournament harness
│   └── plots.py                   # Win-rate heatmaps & inference time graphs
└── submission/
    ├── package.py                 # Automated .tar.gz packager (verifies size < 197.7 MiB)
    └── main_template.py           # Standalone entrypoint for Kaggle container
```

---

## 3. Clone & Environment Setup Guide (For Each Team Member)

Follow these exact steps when cloning this repository onto your laptop for the first time.

### Step 1: Clone the Repository
```powershell
git clone <REPO_URL>
cd "AI Competition Project"
```

### Step 2: Create and Activate Virtual Environment
Ensure you are using **Python 3.10, 3.11, or 3.12**.

* **On Windows (PowerShell):**
  ```powershell
  python -m venv .venv
  .\.venv\Scripts\Activate.ps1
  ```
  *(If execution policies block activation, run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` first).*

* **On macOS / Linux:**
  ```bash
  python3 -m venv .venv
  source .venv/bin/activate
  ```

### Step 3: Upgrade Pip & Install Dependencies
```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

> [!NOTE]
> The installation downloads PyTorch and simulation libraries (`gymnasium`, `open_spiel`, etc.). It will take 2–5 minutes depending on connection speed.

### Step 4: Verify Your Installation
Run the following verification command:
```powershell
python -c "import kaggle_environments, torch, pandas, numpy; print('✓ Environment successfully initialized!')"
```

---

## 4. Execution Guide & Baseline Test Verification

To ensure your local environment operates identically to the project baseline, execute the following verified test commands.

### Test 1: Run a Local Best-of-3 Match (Random vs. Random)
```powershell
python -m src.env.local_runner
```
* **Expected Output:**
  ```text
  Testing local runner with random vs random in a Best-of-3...
  Bo3 Finished! Winner: Player 0 (Score: 2-0)
    - Game 1: Winner: Player 0, Steps: 98
    - Game 2: Winner: Player 0, Steps: 104
  ```

### Test 2: Run Heuristic Agent in a Best-of-3 Match
```powershell
python -m src.agents.heuristic_agent.agent
```
* **Expected Output:**
  ```text
  Testing Heuristic Agent vs Random in Best-of-3...
  Result: Winner P1 with series score 0-2
  ```

### Test 3: Run the 4-Agent Round-Robin Tournament
Executes a round-robin tournament across all 4 agents (Random, Heuristic, Search, RL) and computes the empirical win-rate matrix:
```powershell
python -m evaluation.tournament --matches 1
```
* **Empirical Baseline Matrix Output:**
  ```text
  === Final Win-Rate Matrix ===
             Random  Heuristic  Search   RL
  Random        0.5        0.0     0.0  0.0
  Heuristic     1.0        0.5     1.0  0.0
  Search        1.0        0.0     0.5  0.0
  RL            1.0        1.0     1.0  0.5
  ```

### Test 4: Verify Kaggle Submission Packaging
Builds and validates the `.tar.gz` archive:
```powershell
python -m submission.package
```
* **Expected Output:**
  ```text
  Archive successfully created: ...\submission\dist\submission.tar.gz
  Archive size: 0.001 MiB (Limit: 197.7 MiB)
  Submission archive is verified and ready for upload to Kaggle!
  ```

---

## 5. Development Workflow: Making Changes & Running Your Own Tests

### Where to Make Code Changes
Each member should work inside their dedicated directory:

| Member / Track | Primary Working Directory | Key File to Edit | Role |
| :--- | :--- | :--- | :--- |
| **Track 1 (Member 1)** | `src/agents/heuristic_agent/` | `agent.py` | Refine domain scoring logic (`score_option` function), knockout calculations, retreat timing, energy management. |
| **Track 2 (Member 2)** | `src/agents/search_agent/` | `agent.py` | Implement Expectimax / Monte Carlo search, determinization sampling of hidden cards, and look-ahead depth. |
| **Track 3 (Member 3)** | `src/agents/rl_agent/` | `model.py`, `agent.py`, `train.py` | Train neural network, refine invalid action masks, design intermediate reward shaping, and save weights to `best_model.pth`. |
| **Shared (All)** | `src/parsing/` | `state_extractor.py` | Add additional board-state features if needed (e.g. status effect durations, card IDs in discard). |

### Running Custom Tests During Development
To test your updated agent against any other agent or baseline:

```python
# In python or a test script:
from src.env.local_runner import run_bo3_match
from src.agents.heuristic_agent.agent import heuristic_agent
from src.agents.search_agent.agent import search_agent

# Run a 3-game series
result = run_bo3_match(heuristic_agent, search_agent)
print(f"Winner: P{result['bo3_winner']} | Score: {result['series_score']}")
```

---

## 6. Strict Team Git & Collaboration Protocol

To prevent code loss, overwritten branches, and merge conflicts, **all team members must strictly observe the following rules**:

> [!CAUTION]
> ### 1. NEVER FORCE PUSH (`git push --force` is STRICTLY PROHIBITED)
> Under no circumstances should any team member run `git push --force` or `git push -f` to `main` or any shared remote branch. Force pushing overwrites commit history and destroys teammates' work.

> [!IMPORTANT]
> ### 2. STRICT PULL REQUEST (PR) WORKFLOW
> Direct commits to the `main` branch are disabled/prohibited. All code must be submitted via feature branches and Pull Requests.

### Standard Git Workflow for Every Member

1. **Before Starting New Work, Update Your Local `main`:**
   ```powershell
   git checkout main
   git pull origin main
   ```

2. **Create a Named Feature Branch:**
   Use clear branch prefixes:
   * `feat/heuristic-<description>` (Member 1)
   * `feat/search-<description>` (Member 2)
   * `feat/rl-<description>` (Member 3)
   ```powershell
   git checkout -b feat/heuristic-knockout-logic
   ```

3. **Stage and Commit Regularly:**
   Commit with clear, descriptive messages:
   ```powershell
   git add src/agents/heuristic_agent/agent.py
   git commit -m "feat(heuristic): prioritize active pokemon attacks over bench attacks"
   ```

4. **Push Your Branch to GitHub:**
   ```powershell
   git push -u origin feat/heuristic-knockout-logic
   ```

5. **Open a Pull Request (PR) on GitHub:**
   * Go to the GitHub repository page.
   * Click **"Compare & pull request"**.
   * Add a brief summary of what you implemented and the test result.
   * Request review from at least one other team member.
   * Once approved, merge the PR into `main`.

---

## 7. Next Steps for Each Member (Ahead of Interim Demo)

* **Member 1 (Heuristic Agent):** Expand `score_option` in `src/agents/heuristic_agent/agent.py` to account for specific attack damage vs. opponent active HP, energy efficiency, and bench preservation.
* **Member 2 (Search Agent):** Implement determinization logic in `src/agents/search_agent/agent.py` to sample hypothetical hidden hands and simulate 1–2 turn rollouts.
* **Member 3 (RL Agent):** Execute initial self-play training using `src/agents/rl_agent/train.py` to verify PyTorch gradient updates and verify reward convergence.
* **Shared Evaluation:** Use `evaluation/tournament.py` to re-run the round-robin tournament after each PR merge and record win-rate trends for the Interim Demo presentation.

