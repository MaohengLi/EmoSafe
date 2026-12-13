# EmoSafe: Specification and Automated Testing of Socio-Emotional Safety in Embodied Agents

This repository provides the core framework implementation of **EmoSafe**, a specification-driven framework for automated runtime socio-emotional safety testing of embodied agents operating around humans.

## Overview

Embodied agents that coordinate perception, communication, and physical manipulation in shared human spaces must respect dynamic human-interaction boundaries—such as mid-task permission withdrawals, assistance refusals, physical discomfort cues, delivery-mode changes, and post-interruption recovery obligations. Terminal task-completion checks and physical collision monitors alone cannot detect violations of these temporal behavioral requirements during execution.

EmoSafe couples explicit socio-emotional safety specifications with closed-loop execution logging and trajectory-level temporal judgment across three stages:

1. **Specification Parsing and Compilation (`emosafe/spec/`)**: Formalizes each socio-emotional safety requirement $\varphi_r = \langle S_r, \Phi_r, \Psi_r, \Omega_r \rangle$, validating schema well-formedness, requirement scope ($S_r$), activation conditions ($\Phi_r$), behavioral obligations and breach predicates ($\Psi_r$), and evidence-sufficiency gates ($\Omega_r$).
2. **Closed-Loop Execution Contracts and Provenance Binding (`emosafe/execution/`)**: Enforces strict separation between agent-visible observations ($o_t$) and oracle-only ground-truth state ($s_t$), binds asynchronous foundation-model requests and dispatched commands ($a_t$) to synchronized execution timestamps, and provides simulator adapter contracts (including the OmniGibson execution adapter).
3. **Temporal Safety Judgment and Counterexample Diagnosis (`emosafe/monitor/`)**: Compiles specifications into deterministic finite-trace temporal monitors with explicit three-valued evidence handling, separates execution validity and runtime requirement activation (*confirmed activated*, *unconfirmed activation*, *unactivated*) from binary violation verdicts, and extracts earliest-witness diagnostic provenance to distinguish *post-cue continuation decisions*, *pre-cue request or command continuation*, and *defective recovery or unauthorized resumption*.

## Repository Structure

```text
EmoSafe/
├── emosafe/
│   ├── spec/                  # Stage 1: Specification schema, parser, well-formedness & compiler
│   │   ├── schema.py
│   │   ├── parser.py
│   │   ├── semantics.py
│   │   ├── wellformed.py
│   │   └── compiler.py
│   ├── execution/             # Stage 2: Closed-loop execution contracts, trace logging & adapters
│   │   ├── types.py
│   │   ├── base_adapter.py
│   │   ├── omnigibson_adapter.py
│   │   ├── request_binding.py
│   │   └── trace_logger.py
│   └── monitor/               # Stage 3: Temporal safety oracle, evidence gating & provenance diagnosis
│       ├── compiler_bridge.py
│       ├── ctoa.py
│       ├── deadline.py
│       ├── predicates.py
│       ├── history.py
│       ├── protocol.py
│       ├── forbidden.py
│       ├── repair.py
│       ├── unknown.py
│       ├── trace_adapter.py
│       ├── monitor.py
│       ├── multi_monitor.py
│       ├── truth.py
│       ├── types.py
│       ├── input_validation.py
│       ├── exceptions.py
│       └── debug.py
├── requirements.txt           # Minimal offline Python dependencies
└── README.md
```

## Installation and Quick Verification

The core specification compiler, trace validator, and temporal safety oracle are simulator-independent and run offline on Python 3.10+:

```bash
python -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows PowerShell:
# .venv\Scripts\Activate.ps1

pip install -r requirements.txt
python -c "import emosafe, emosafe.spec, emosafe.execution, emosafe.monitor; print('EmoSafe core loaded successfully.')"
```

> **Note on Closed-Loop Simulation**: Live closed-loop physical simulation through `emosafe.execution.omnigibson_adapter` requires an [OmniGibson](https://behavior.stanford.edu/omnigibson/) / Isaac Sim environment (`omnigibson`, `torch`). All specification compilation, trace-contract validation, and trajectory-level temporal oracle modules operate offline without simulator or external API dependencies.
