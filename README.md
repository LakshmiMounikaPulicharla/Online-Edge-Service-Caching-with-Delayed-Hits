# Online Edge Service Caching with Delayed Hits

An implementation and experimental study of online edge service caching based on the research paper:

**"Edge Service Caching With Delayed Hits: Minimizing Latency and Reducing Cost"**
*IEEE Transactions on Cloud Computing, 2025*

The project explores online edge service caching under resource constraints, considering delayed cache hits, request forwarding, service latency, and download costs.

---

## 1. Project Overview

Edge computing brings computation and services closer to end users to reduce communication latency and improve service delivery.

However, edge nodes have limited storage and computational resources. Caching every requested service is therefore not feasible. An effective caching strategy must decide:

- Which services should be cached.
- When to serve a request from the cache.
- When to forward a request to another node or the cloud.
- How to handle delayed cache hits.
- How to balance service latency and download cost.

This project implements an online caching simulation and compares the proposed Online-DRL approach with the LL-RC baseline.

**Note:** DRL in this research context refers to the delayed-hit, request-forwarding, and latency considerations of the caching problem. It does not refer to Deep Reinforcement Learning.

## 2. Objectives

- Implement an online edge service caching simulation.
- Evaluate caching decisions under CPU, RAM, disk, and cache-capacity constraints.
- Study the impact of delayed cache hits.
- Analyze request forwarding and its effect on latency and cost.
- Compare Online-DRL with LL-RC.
- Evaluate performance under different network and workload parameters.
- Conduct 16 experiments using Google-style, SHARCNet-style, and synthetic datasets.

## 3. Algorithms

### Online-DRL

The project implements the Online-DRL caching approach described in the reference research paper.

The implementation evaluates caching decisions while accounting for service requests, resource availability, delayed hits, latency, and cost.

### LL-RC

LL-RC is implemented as a baseline caching strategy for comparison.

The simulation evaluates both approaches using common workload and resource parameters where applicable.

## 4. Technology Stack

| Component | Technology |
|---|---|
| Programming language | Python 3 |
| Numerical computation | NumPy |
| Data processing | Pandas |
| Visualization | Matplotlib |
| Input datasets | CSV |
| Version control | Git and GitHub |

## 5. Project Structure

```text
Online-Edge-Service-Caching-with-Delayed-Hits/
│
├── .gitignore
├── requirements.txt
├── README.md
│
└── edge_drl/
    │
    ├── data/
    │   ├── dataset0.csv
    │   ├── dataset1.csv
    │   ├── dataset2.csv
    │   ├── ...
    │   ├── dataset10.csv
    │   ├── sharcnet_1000.csv
    │   ├── sharcnet_full.csv
    │   ├── synthetic_rho1p2_xi3M.csv
    │   ├── synthetic_rho1p4_xi3M.csv
    │   ├── synthetic_rho1p6_xi3M.csv
    │   ├── synthetic_rho1p6_xi4M.csv
    │   ├── synthetic_rho1p6_xi5M.csv
    │   └── generate_datasets.py
    │
    ├── results/
    │   ├── figures/
    │   │   ├── exp1_vary_C.png
    │   │   ├── ...
    │   │   └── exp16_synthetic_vary_xi.png
    │   │
    │   └── logs/
    │       ├── exp1.csv
    │       ├── ...
    │       └── exp16.csv
    │
    └── src/
        ├── algorithms/
        │   ├── drl.py
        │   ├── landlord_rr.py
        │   └── llrc.py
        │
        ├── models/
        │   ├── cache.py
        │   ├── metrics.py
        │   ├── request.py
        │   └── service.py
        │
        ├── __init__.py
        ├── experiments.py
        ├── loader.py
        ├── main.py
        └── simulator.py
```

## 6. Dataset Description

The project contains three categories of datasets.

### 6.1 Google-style datasets

Eleven CSV files, `dataset0.csv` through `dataset10.csv`, are generated to approximate characteristics described for the Google Cluster Trace preprocessing in the reference paper.

The files contain:

- `service_id`
- `time`
- `cpu`
- `ram`
- `disk`

The datasets use generated service requests, grouped service occurrences, and generated resource profiles.

**Important:** These are generated Google-style datasets, not the original Google Cluster Trace files.

### 6.2 SHARCNet-style datasets

Two files are provided:

- `sharcnet_1000.csv`
- `sharcnet_full.csv`

The full generated dataset contains 41,347 requests. The smaller file contains the first 1,000 rows.

The generator creates service identifiers, Zipf-like service popularity, timestamps, and resource profiles.

**Important:** These are simulated SHARCNet-style datasets, not the original SHARCNet/GWA-T-1 archive.

### 6.3 Synthetic datasets

Synthetic workloads are generated using:

- Zipf-based service popularity.
- Poisson-based request inter-arrival patterns.
- Generated service resource profiles.

The datasets vary the Zipf parameter (`rho`) and request-arrival parameter (`xi`).

| Dataset | Rho | Xi |
|---|---:|---:|
| synthetic_rho1p2_xi3M.csv | 1.2 | 3M |
| synthetic_rho1p4_xi3M.csv | 1.4 | 3M |
| synthetic_rho1p6_xi3M.csv | 1.6 | 3M |
| synthetic_rho1p6_xi4M.csv | 1.6 | 4M |
| synthetic_rho1p6_xi5M.csv | 1.6 | 5M |

**Dataset provenance disclaimer:** The datasets included in this repository are generated or simulated approximations. They should not be interpreted as the original Google Cluster Trace or SHARCNet datasets, nor as exact reproductions of their statistical distributions. The original archives require separate access and processing.

## 7. Installation and Setup

### Prerequisites

- Python 3.12 or compatible Python 3 version.
- pip.
- Git.

### Step 1: Clone the repository

```bash
git clone https://github.com/<your-github-username>/Online-Edge-Service-Caching-with-Delayed-Hits.git
cd Online-Edge-Service-Caching-with-Delayed-Hits
```

Replace `<your-github-username>` with your GitHub username.

### Step 2: Create a virtual environment

```bash
python3 -m venv .venv
```

### Step 3: Activate the environment

Linux/macOS:

```bash
source .venv/bin/activate
```

Windows:

```bash
.venv\Scripts\activate
```

### Step 4: Install dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## 8. Running the Project

### 8.1 Run the main simulation

From the repository root:

```bash
cd edge_drl
python src/main.py
```

The main program:

1. Loads `dataset2.csv`.
2. Initializes the simulation parameters.
3. Runs Online-DRL.
4. Runs LL-RC.
5. Displays a comparison of the resulting metrics.

The default configuration includes:

| Parameter | Value |
|---|---:|
| Cache capacity (C) | 5 |
| CPU limit | 5.0 |
| RAM limit | 1.0 |
| Disk limit | 1.0 |
| Uplink bandwidth | 80 Mbps |
| Downlink bandwidth | 240 Mbps |
| Request size | 1000 |
| Theta | 1.0 |

### 8.2 Run an individual experiment

The experiment runner supports experiments numbered 1 through 16.

From `edge_drl/src/`:

```bash
python experiments.py --exp 3
```

Replace `3` with the required experiment number.

### 8.3 Run all experiments

```bash
python experiments.py --all
```

The experiment runner executes all 16 experiments and generates corresponding result figures and CSV logs.

## 9. Experimental Evaluation

The project includes 16 experiments designed to evaluate caching performance under different parameter configurations and workloads.

| Experiment | Evaluation |
|---|---|
| 1 | Vary cache capacity (C) using Google-style dataset2 |
| 2 | Vary time horizon (T) using concatenated Google-style datasets |
| 3 | Vary uplink bandwidth (U) |
| 4 | Vary downlink bandwidth (D) |
| 5 | Vary request size |
| 6 | Vary maximum resource limits |
| 7 | Vary theta for Online-DRL |
| 8 | Evaluate delayed hits against uplink and downlink speeds |
| 9 | Vary cache capacity using SHARCNet-style 1,000-row data |
| 10 | Vary uplink speed using SHARCNet-style data |
| 11 | Vary downlink speed using SHARCNet-style data |
| 12 | Vary request size using SHARCNet-style data |
| 13 | Vary maximum resource limits using SHARCNet-style data |
| 14 | Vary theta using the full SHARCNet-style dataset |
| 15 | Vary cache capacity and Zipf parameter (rho) using synthetic data |
| 16 | Vary cache capacity and request-arrival parameter (xi) using synthetic data |

### Results

Generated experiment outputs are stored in:

- `edge_drl/results/figures/` — experiment visualizations.
- `edge_drl/results/logs/` — experiment result CSV files.

The figures and logs allow the results of different parameter configurations to be examined.

### Example: Main simulation output

The following is an example from one execution of the default main simulation on `dataset2.csv`:

| Metric | Online-DRL | LL-RC |
|---|---:|---:|
| Total latency | 10,455,083.33 | 5,000,000.00 |
| Total cost | 20,535,833.33 | 21,237,500.00 |
| Hits | 4,915 | 4,960 |
| Delayed hits | 3 | 0 |
| Misses | 82 | 40 |

For this execution, Online-DRL had approximately 3.30% lower total cost but 109.10% higher total latency than LL-RC.

These values are an example from a single local run, not a general performance guarantee or a claim about the original paper's results. Results should be interpreted in the context of the generated workloads and simulation configuration.

## 10. Limitations

- The included Google-style and SHARCNet-style datasets are generated approximations rather than original research traces.
- Results obtained using generated datasets may differ from results obtained using the original datasets.
- The simulation results depend on the workload, resource limits, and network parameters.
- A single execution is not sufficient to establish general algorithm superiority.
- Reproduction of the original paper's experimental results requires access to the original datasets and matching preprocessing and experimental configurations.

## 11. Future Improvements

- Validate the implementation using the original research datasets.
- Perform repeated runs and statistical comparisons.
- Extend the evaluation to additional workload configurations.
- Investigate the latency and cost trade-offs under different resource constraints.
- Improve reproducibility through documented experiment configurations.

## 12. Reference

Deka, S., and Sukapuram, R.
**"Edge Service Caching With Delayed Hits: Minimizing Latency and Reducing Cost."**
IEEE Transactions on Cloud Computing, 2025.

This repository is an independent implementation and experimental study based on the referenced research work. It is not presented as an official implementation by the paper's authors.

---

## Author

Lakshmi Mounika

B.Tech, Computer Science and Engineering (Cyber Security)
Indian Institute of Information Technology Kottayam

---

## License

A license has not yet been specified. Please review the licensing requirements for the reference paper and any third-party materials before choosing a license for this repository.
