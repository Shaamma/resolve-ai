# ResolveAI

[![CI](https://github.com/Shaamma/resolve-ai/actions/workflows/ci.yml/badge.svg)](https://github.com/Shaamma/resolve-ai/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.12-blue)
![License](https://img.shields.io/badge/License-MIT-green)
![Status](https://img.shields.io/badge/Status-In%20development-orange)

**Enterprise AI Service Desk Automation and Agentic Resolution Platform**

ResolveAI is an AI/ML portfolio project that automates IT support ticket triage and helps
technicians resolve issues with evidence-grounded recommendations. It combines supervised
machine learning, hybrid retrieval and generative AI in a reproducible, modular system, with a
human in control of every consequential decision.

> **Project status:** Initial development. The Python package, development environment, smoke
> test and CI workflow are in place. The AI/ML components below are planned and not yet
> implemented or evaluated.

## Problem statement

Enterprise IT service desks handle large volumes of support requests. Manual classification,
inconsistent prioritisation, incorrect routing and repeated troubleshooting increase resolution
time and staff workload, while useful solutions stay buried in historical tickets and technical
documentation. Generic chatbots neither classify tickets reliably nor ground their answers in
approved procedures.

ResolveAI aims to automate repetitive triage, surface relevant knowledge and recommend
troubleshooting steps for human review.

## Example workflow

1. An employee submits: *"I cannot connect to the VPN after updating my laptop."*
2. ResolveAI predicts the ticket type, support queue and priority, with confidence scores.
3. It retrieves relevant documentation and similar past tickets.
4. It drafts troubleshooting steps that cite the retrieved sources.
5. A technician approves, edits or rejects the recommendation.
6. If confidence or evidence is insufficient, the ticket is escalated for manual assessment.

*Illustrative scenario only. Final labels depend on the selected dataset.*

## Planned capabilities

| Component | Intended functionality |
| --- | --- |
| Ticket intake | Accept subject and description, redact sensitive text, track ticket status |
| Ticket classification | Predict ticket type and support category |
| Priority and routing | Recommend urgency and the appropriate support queue |
| Similar-ticket retrieval | Find related historical tickets using semantic embeddings |
| Knowledge retrieval | Retrieve technical documentation using hybrid search and reranking |
| Resolution assistant | Generate grounded, cited recommendations using RAG and controlled tool calling |
| Human review | Escalate uncertain predictions; require approval for consequential actions |
| ML lifecycle | Track experiments, evaluate models and monitor inference |

## Proposed architecture

```mermaid
flowchart TD
    A[Incoming support ticket] --> B[Validation and PII redaction]
    B --> C[Classification and routing models]
    B --> D[Hybrid retrieval and reranking]
    E[(Historical tickets and knowledge base)] --> D
    C --> G{Confidence and evidence gate}
    D --> G
    G -- sufficient --> F[Grounded resolution assistant]
    G -- insufficient --> M[Escalate to manual triage]
    F --> R[Technician review and approval]
    R --> L[(Ticket store, audit log and feedback)]
    C -.-> H[Evaluation and monitoring]
    D -.-> H
    F -.-> H
```

### Design principles

- **Grounded, not guessed:** recommendations are generated only from retrieved evidence and must
  cite their sources; unsupported answers are rejected.
- **Human in the loop:** uncertain predictions are escalated, and any simulated state-changing
  action requires technician approval.
- **Leakage-aware evaluation:** models use only information available at ticket intake;
  near-duplicates are grouped before splitting, and the test set is never used for tuning.
- **Baselines first:** every advanced model is compared against a simple, reproducible baseline.

The demonstration uses simulated IT tools and does not execute actions on real infrastructure.

## Technology stack

| Layer | Technology |
| --- | --- |
| Development foundation (configured) | Python 3.12, uv, Ruff, Pytest, pytest-cov |
| Version control and CI (configured) | Git, GitHub, GitHub Actions |
| Data processing (planned) | pandas, NumPy |
| Machine learning (planned) | scikit-learn, XGBoost |
| Deep learning and NLP (planned) | PyTorch, Hugging Face Transformers, Sentence Transformers |
| Retrieval and orchestration (planned) | Qdrant, LangGraph, LLM API |
| Application (planned) | FastAPI, React, TypeScript, PostgreSQL |
| ML lifecycle and deployment (planned) | MLflow, Docker |

## Repository structure

```text
resolve-ai/
├── .github/workflows/ci.yml    # Continuous integration
├── configs/                    # Configuration files (reserved)
├── data/
│   ├── raw/                    # Original datasets (local only)
│   └── processed/              # Processed datasets (local only)
├── docs/
│   └── proposal/               # Project proposal
├── notebooks/                  # Exploratory analysis and experiments
├── src/resolve_ai/             # Python package
├── tests/                      # Test suite
├── .env.example                # Environment variable template
├── .gitattributes
├── .gitignore
├── .python-version
├── LICENSE
├── pyproject.toml
├── README.md
└── uv.lock
```

Empty directories may not appear in a fresh clone. Modules are added as development progresses.

## Getting started

### Prerequisites

- Git
- [uv](https://docs.astral.sh/uv/getting-started/installation/) (installs and manages Python 3.12)

### Installation

```bash
git clone https://github.com/Shaamma/resolve-ai.git
cd resolve-ai
uv python install 3.12
uv sync --locked --all-groups
```

Environment variables are not required at this stage. When later components need them, copy the
template and fill in your own values:

```bash
cp .env.example .env            # Windows PowerShell: Copy-Item .env.example .env
```

### Development checks

```bash
uv run ruff check .                                         # lint
uv run ruff format --check .                                # format check
uv run ruff format .                                        # apply formatting
uv run pytest                                               # tests
uv run pytest --cov=resolve_ai --cov-report=term-missing    # tests with coverage
```

CI runs linting, format checks and tests on Ubuntu for every push to `main` and every pull
request. No API keys or GPU are required for the current checks.

## Datasets

These public sources are candidates for the data pipeline. Quality, label definitions, access
conditions and licensing will be reviewed before training.

| Source | Proposed use |
| --- | --- |
| [Customer Support Tickets](https://huggingface.co/datasets/Tobi-Bueck/customer-support-tickets) | Classification, priority and routing; historical response retrieval |
| [Incident Management Process Enriched Event Log](https://archive.ics.uci.edu/dataset/498/incident+management+process+enriched+event+log) | Optional incident lifecycle and SLA-related modelling |
| [Microsoft troubleshooting documentation](https://learn.microsoft.com/en-us/troubleshoot/) | Candidate knowledge base, subject to reuse terms |

The customer support dataset contains generated examples and is not treated as verified
enterprise incident data. The UCI event log comes from a different environment and will not be
merged with text records without a justified mapping. No primary data collection is planned,
although a small set of manually reviewed evaluation cases will be prepared.

Raw datasets, credentials and large model artifacts are never committed.

## Evaluation plan

| Component | Proposed metrics |
| --- | --- |
| Classification and routing | Macro F1, per-class precision and recall, confusion matrix |
| Priority prediction | Macro F1, per-class recall |
| Retrieval and reranking | Recall@K, MRR, nDCG@K (BM25 vs dense vs hybrid) |
| Confidence and escalation | Calibration error, coverage versus error rate |
| Resolution generation | Groundedness, citation correctness, human-reviewed usefulness |
| Safety | Approval enforcement, prompt-injection and sensitive-input tests |
| Inference service | p50/p95 latency, throughput, inference cost where applicable |

Traditional ML baselines will be compared with fine-tuned Transformer models on held-out data.
No model performance or business savings are claimed until measured.

## Development roadmap

- [x] Initialise repository and Python package
- [x] Configure dependency management and development tools
- [x] Add smoke test and CI workflow
- [x] Verify project foundation and CI execution (`v0.1.0`)
- [ ] Acquire, inspect and validate public datasets
- [ ] Perform exploratory data analysis and preprocessing
- [ ] Train and evaluate baseline ML models
- [ ] Fine-tune and evaluate Transformer models
- [ ] Implement hybrid retrieval and reranking
- [ ] Build grounded resolution assistant with human review
- [ ] Integrate backend and demonstration interface
- [ ] Add experiment tracking, monitoring and integration tests
- [ ] Deploy and publish measured results and demo

## Documentation

- [Project proposal](docs/proposal/)

## Responsible AI and limitations

ResolveAI is a portfolio-scale prototype, not a validated production service desk.
Recommendations may be incorrect or incomplete. Uncertain outputs are escalated, retrieved
evidence is shown alongside every recommendation, and sensitive or consequential actions require
human approval. Results on public benchmark data do not establish performance on real enterprise
workloads.

## License

Original source code is licensed under the [MIT License](LICENSE). Third-party datasets,
pretrained models and documentation retain their own licenses and usage restrictions.

## Author

Developed by [Shaamma](https://github.com/Shaamma), Computer Science and Engineering
undergraduate at the University of Moratuwa.
