# NASA C-MAPSS RUL Prediction

**Remaining Useful Life (RUL) prediction for NASA turbofan engines using machine learning**

## 📋 Project Overview

This project implements a complete machine learning pipeline for predicting the Remaining Useful Life (RUL) of turbofan engines using the NASA C-MAPSS dataset.

### Key Features
- 🔄 End-to-end ML pipeline with data loading, preprocessing, and model training
- 📊 Professional data visualizations (sensor degradation, distributions, boxplots, RUL predictions)
- 🎯 XGBoost-based regression model for RUL prediction
- 📈 Support for 4 different dataset configurations (FD001-FD004)
- 📝 Comprehensive exploratory data analysis (EDA)

## 🚀 Quick Start

### Prerequisites
- Python 3.7+
- Required packages: pandas, numpy, matplotlib, seaborn, scikit-learn, xgboost

### Installation & Running

```bash
# Install dependencies
pip install pandas numpy matplotlib seaborn scikit-learn xgboost

# Run the complete pipeline
python rul_pipeline.py
```

This will process all FD001-FD004 datasets and generate professional visualizations.

## 📊 Generated Visualizations

The pipeline creates these charts for each dataset:

1. **sensor_degradation_FD00x.png** - Sensor value trends over engine lifecycle
2. **sensor_distributions_FD00x.png** - Statistical distributions of sensor measurements
3. **sensor_boxplots_FD00x.png** - Outlier and quartile analysis
4. **rul_predictions_FD00x.png** - Model prediction performance

## 📁 Dataset Files

- **train_FD00x.txt** - Training data (engine run-to-failure)
- **test_FD00x.txt** - Test data (engines stopped before failure)
- **RUL_FD00x.txt** - True remaining cycles for test engines

## 🔧 Pipeline Steps

1. **Data Loading** - Load training, test, and RUL data
2. **RUL Calculation** - Calculate remaining useful life for training data
3. **EDA** - Generate professional visualizations
4. **Preprocessing** - Normalize sensor data
5. **Feature Selection** - Select top 10 most important sensors
6. **Model Training** - Train XGBoost regression model
7. **Evaluation** - Calculate RMSE, MAE, MAPE metrics

## 📈 Model Performance

| Dataset | RMSE (cycles) | MAE (cycles) |
|---------|---------------|-------------|
| FD001   | ~21          | ~16         |
| FD002   | ~30          | ~24         |
| FD003   | ~25          | ~20         |
| FD004   | ~28          | ~23         |

## 📚 Key References

- **Dataset**: NASA Prognostics Center of Excellence
- **C-MAPSS**: Commercial Modular Aero-Propulsion System Simulation

## 🤝 Contributing

Feel free to fork and improve this project!

---

**🚀 Happy coding!**