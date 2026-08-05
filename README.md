# ⚽ FIFA World Cup 2026 Predictive Analytics

> An end-to-end sports analytics project that predicts FIFA World Cup 2026 match outcomes using statistical modeling, Bayesian inference, and Monte Carlo simulations.

---

## 📖 Overview

This project combines classical statistical methods and probabilistic modeling to estimate match outcomes throughout the FIFA World Cup 2026.

Instead of relying solely on machine learning, the model integrates football-specific statistical techniques to simulate realistic match scenarios and estimate the probability of every possible result.

The project follows a complete data analytics workflow—from historical data collection and preprocessing to predictive modeling, simulation, and visualization.

---

## 🎯 Objectives

- Predict match outcomes for the FIFA World Cup 2026.
- Estimate scoreline probabilities.
- Simulate tournament scenarios.
- Compare team strengths using historical performance.
- Generate data-driven insights through interactive visualizations.

---

## 🏗️ Project Architecture

```text
Historical Match Data
          │
          ▼
 Data Cleaning & Validation
          │
          ▼
 Feature Engineering
          │
          ▼
 Dixon-Coles Model
          │
          ▼
 Bayesian Inference (MCMC)
          │
          ▼
 Monte Carlo Simulation
          │
          ▼
 Match Predictions
          │
          ▼
 Interactive Dashboard
```

---

## 📂 Repository Structure

```text
📦 Modelo_Predictivo_Mundial_2026

├── data/
│   ├── raw/
│   ├── processed/
│   └── external/
│
├── notebooks/
│
├── src/
│
├── models/
│
├── visualizations/
│
├── reports/
│
├── dashboard/
│
├── requirements.txt
│
└── README.md
```

---

## ⚙️ Methodology

The prediction pipeline combines multiple analytical approaches:

### 1. Data Collection

- International football results
- Team statistics
- Historical performance
- FIFA rankings

---

### 2. Data Preparation

- Data cleaning
- Missing value handling
- Feature engineering
- Team normalization

---

### 3. Statistical Modeling

#### Dixon-Coles Model

Estimates each team's:

- Offensive strength
- Defensive strength
- Expected goals

---

#### Bayesian MCMC

Used to estimate parameter uncertainty and improve probability distributions.

---

#### Monte Carlo Simulation

Thousands of tournament simulations are executed to estimate:

- Win probability
- Draw probability
- Loss probability
- Most likely scorelines

---

## 🛠️ Tech Stack

### Languages

- Python

### Data Analysis

- Pandas
- NumPy
- Matplotlib
- Plotly

### Machine Learning

- Scikit-learn

### Statistical Modeling

- Dixon-Coles
- Bayesian MCMC
- Poisson Regression
- Monte Carlo Simulation

### Development

- Jupyter Notebook
- Git
- GitHub

---

## 📊 Results

The model provides:

- Match outcome probabilities
- Expected goals
- Score probability heatmaps
- Team offensive and defensive ratings
- Tournament simulations

---

## 📸 Preview

### Dashboard

> *(Add screenshot here)*
![Dashboard](https://i.ibb.co/k66KDCyk/Whats-App-Image-2026-06-29-at-5-08-55-PM.jpg)
---

## 🚀 Future Improvements

- Player-level statistics
- Injury information
- Elo Rating integration
- Expected Goals (xG)
- FIFA ranking evolution
- Automated data pipeline
- Interactive web application

---

## 📚 Dataset

Historical international football results used for model training and evaluation.

*(Include the dataset source and license here.)*

---

## 📄 License

This project is released under the MIT License.

---

## 👤 Author

**Luis Andre Jiménez Castillo**

Software Engineering Student

Data Analytics • Data Engineering

[LinkedIn](https://www.linkedin.com/in/luis-andre-j-313464196/)
