# Action Gradients in the Brain

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)

Computational modeling framework investigating the distinct contributions of **Reward-Based Learning (RBL)** and **Error-Based Learning (EBL)** action gradient estimates to motor control and adaptation in healthy controls and cerebellar patients.

---

## 📌 Overview

This repository contains the simulation code and analysis scripts for modeling motor learning via action gradients.

- **Error-Based Learning (EBL):** Associated with cerebellar processing ($\beta = 1$), resulting in lower residual errors and fast adaptation.
- **Reward-Based Learning (RBL):** Associated with dopaminergic signaling ($\beta = 0$), capturing adaptation in cerebellar-impaired patients.

---

## 🚀 Getting Started

### Prerequisites

Ensure you have Python 3.8 or higher installed.

### Installation

**Clone the repository:**
   ```bash
git clone https://github.com/michele1993/ActionGradients.git
cd ActionGradients
```

## 📁 Repository & Experiment Structure

Every folder in this repository represents an independent experimental setup. To run any simulation, execute the corresponding `*_main.py` script inside that folder.

```text
ActionGradients/
├── <Experiment_1>/          # Experimental setup 1
│   ├── <Experiment_1>_main.py # Main execution script for Experiment 1
│   └── ...                  # Experiment-specific modules & helper functions
├── <Experiment_2>/          # Experimental setup 2
│   ├── <Experiment_2>_main.py # Main execution script for Experiment 2
│   └── ...
```

