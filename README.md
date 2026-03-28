# AI4EAC Hackathon

Machine learning solutions for three AI4EAC challenge tracks.

## Challenges

| Branch | Challenge | Description |
|--------|-----------|-------------|
| `health` | Health Challenge | TBD |
| `bean` | Bean Challenge | TBD |
| `liquidity` | Liquidity Stress Prediction | Predict which mobile money customers will experience financial stress in the next 30 days |

## Branch Strategy

```
main
├── health          ← stable, merged work for the health challenge
│   └── health/your-name    ← your personal working branch
├── bean            ← stable, merged work for the bean challenge
│   └── bean/your-name
└── liquidity       ← stable, merged work for the liquidity challenge
    └── liquidity/your-name
```

**Rules:**
- Never commit directly to `main`, `health`, `bean`, or `liquidity`
- Always branch off the relevant challenge branch
- Name your branch `<challenge>/your-name` (e.g. `liquidity/alice`)
- Open a pull request into the challenge branch when your work is ready for review

## Getting Started

```bash
# Clone the repo
git clone https://github.com/<your-org>/AI4EAC-hackaton.git
cd AI4EAC-hackaton

# Pick your challenge branch and create your working branch
git checkout liquidity
git checkout -b liquidity/your-name
```

## Folder Structure

Each challenge folder follows the same layout:

```
<challenge>/
├── data/           # Raw and processed data (gitignored — add your own locally)
├── notebooks/      # Exploratory and experimental notebooks
├── src/            # Clean, reusable scripts and pipeline code
└── submissions/    # Generated submission files (gitignored)
```

## Submitting Work

1. Push your branch: `git push origin liquidity/your-name`
2. Open a pull request into the `liquidity` branch (not `main`)
3. At least one teammate reviews before merging

## Requirements

Each challenge folder contains its own `requirements.txt`. Install with:

```bash
pip install -r liquidity/requirements.txt
```
