import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import MinMaxScaler
from sklearn.feature_selection import SelectKBest, f_regression, mutual_info_regression
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, mean_absolute_percentage_error
import warnings
warnings.filterwarnings('ignore')

# Set style for plots
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")
plt.ioff()  # Turn off interactive mode

def load_data(train_file, test_file, rul_file):
    """
    Load training, test, and RUL data.
    """
    # Column names
    cols = ['unit', 'cycle'] + [f'op{i}' for i in range(1,4)] + [f'sensor{i}' for i in range(1,22)]

    # Load training data
    train_df = pd.read_csv(train_file, sep=' ', header=None, names=cols, index_col=False)
    # Remove extra columns if any
    train_df = train_df.iloc[:, :26]

    # Load test data
    test_df = pd.read_csv(test_file, sep=' ', header=None, names=cols, index_col=False)
    test_df = test_df.iloc[:, :26]

    # Load RUL data
    rul_df = pd.read_csv(rul_file, sep=' ', header=None, names=['RUL'], index_col=False)

    return train_df, test_df, rul_df

def data_integrity_checks(df, name):
    """
    Perform data integrity checks.
    """
    print(f"\n=== Data Integrity Checks for {name} ===")

    # Check for null values
    null_counts = df.isnull().sum()
    print(f"Null values per column:\n{null_counts}")

    # Data types
    print(f"\nData types:\n{df.dtypes}")

    # Descriptive statistics
    print(f"\nDescriptive statistics:\n{df.describe()}")

    # Check for duplicates
    duplicates = df.duplicated().sum()
    print(f"\nNumber of duplicate rows: {duplicates}")

def calculate_rul(train_df):
    """
    Calculate Remaining Useful Life (RUL) for training data using piecewise linear degradation.
    """
    # Group by unit and find max cycle for each unit
    max_cycles = train_df.groupby('unit')['cycle'].max().reset_index()
    max_cycles.columns = ['unit', 'max_cycle']

    # Merge with train_df
    train_df = train_df.merge(max_cycles, on='unit')

    # Calculate RUL: min(125, max_cycle - cycle)
    train_df['RUL'] = train_df.apply(lambda row: min(125, row['max_cycle'] - row['cycle']), axis=1)

    # Drop max_cycle column
    train_df = train_df.drop('max_cycle', axis=1)

    return train_df

def exploratory_data_analysis(train_df, test_df, dataset):
    """
    Perform exploratory data analysis with professional visualizations.
    """
    print("\n=== Exploratory Data Analysis ===")

    # Set professional style with Polish support
    plt.style.use('seaborn-v0_8-whitegrid')
    plt.rcParams.update({
        'font.size': 12,
        'axes.labelsize': 14,
        'axes.titlesize': 16,
        'xtick.labelsize': 12,
        'ytick.labelsize': 12,
        'legend.fontsize': 12,
        'figure.titlesize': 18,
        'font.family': 'DejaVu Sans'  # Supports Polish characters
    })

    # Select key sensors for visualization (based on feature selection results)
    selected_sensors = ['sensor2', 'sensor3', 'sensor4', 'sensor7', 'sensor11', 'sensor12']

    # 1. Time Series Degradation Analysis
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    axes = axes.ravel()

    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b']

    for i, sensor in enumerate(selected_sensors):
        # Select engines based on dataset complexity
        if dataset in ['FD001', 'FD003']:
            # Single condition datasets - use first 3 engines
            sample_units = train_df['unit'].unique()[:3]
            legend_prefix = "Silnik"
        else:
            # Multi-condition datasets (FD002, FD004) - select engines from same operational condition
            # Group by primary operational setting and pick most common condition
            condition_counts = train_df.groupby('op1')['unit'].nunique()
            most_common_condition = condition_counts.idxmax()

            # Get engines operating under this condition
            condition_engines = train_df[train_df['op1'] == most_common_condition]['unit'].unique()
            sample_units = condition_engines[:3]  # First 3 engines from this condition
            legend_prefix = f"Silnik (War. Oper. {most_common_condition:.0f})"

        for j, unit in enumerate(sample_units):
            unit_data = train_df[train_df['unit'] == unit]

            if dataset in ['FD002', 'FD004']:
                # For multi-condition datasets, show relative change from baseline
                if len(unit_data) > 1:
                    baseline_value = unit_data[unit_data['cycle'] == unit_data['cycle'].min()][sensor].iloc[0]
                    if abs(baseline_value) > 1e-6:  # Avoid division by very small numbers
                        relative_change = ((unit_data[sensor] - baseline_value) / abs(baseline_value)) * 100
                        axes[i].plot(unit_data['cycle'], relative_change,
                                    label=f'{legend_prefix} {unit}', color=colors[j],
                                    linewidth=2, alpha=0.8)
                        if j == 0:  # Set ylabel only for first engine in subplot
                            axes[i].set_ylabel(f'{sensor.upper()} Zmiana (\%)', fontweight='bold')
                    else:
                        # Fallback to absolute values if baseline is too small
                        axes[i].plot(unit_data['cycle'], unit_data[sensor],
                                    label=f'{legend_prefix} {unit}', color=colors[j],
                                    linewidth=2, alpha=0.8)
                        if j == 0:
                            axes[i].set_ylabel(f'{sensor.upper()} Wartość', fontweight='bold')
                else:
                    axes[i].plot(unit_data['cycle'], unit_data[sensor],
                                label=f'{legend_prefix} {unit}', color=colors[j],
                                linewidth=2, alpha=0.8)
                    if j == 0:
                        axes[i].set_ylabel(f'{sensor.upper()} Wartość', fontweight='bold')
            else:
                # For single-condition datasets, use absolute values
                axes[i].plot(unit_data['cycle'], unit_data[sensor],
                            label=f'{legend_prefix} {unit}', color=colors[j],
                            linewidth=2, alpha=0.8)
                if j == 0:
                    axes[i].set_ylabel(f'{sensor.upper()} Wartość', fontweight='bold')

        axes[i].set_title(f'{sensor.upper()} Wzorce Degradacji\n(Zbiór danych: {dataset})',
                         fontweight='bold', pad=20)
        axes[i].set_xlabel('Cykle Operacyjne', fontweight='bold')
        axes[i].grid(True, alpha=0.3)
        axes[i].legend(frameon=True, fancybox=True, shadow=True)

    plt.suptitle(f'Krytyczne trendy degradacji czujników - {dataset}\n'
                f'Przedstawiające wzorce degradacji kluczowych czujników w różnych silnikach',
                fontsize=20, fontweight='bold', y=0.98)
    plt.tight_layout()
    plt.savefig(f'sensor_degradation_{dataset}.png', dpi=300, bbox_inches='tight')
    plt.close()

    # 2. Sensor Distribution Analysis with Statistics
    sensor_cols = [col for col in train_df.columns if col.startswith('sensor')]
    fig, axes = plt.subplots(7, 3, figsize=(18, 24))
    axes = axes.ravel()

    for i, sensor in enumerate(sensor_cols[:21]):
        data = train_df[sensor]
        n, bins, patches = axes[i].hist(data, bins=30, alpha=0.7,
                                      color='#1f77b4', edgecolor='black', linewidth=0.5)

        # Add statistical annotations
        mean_val = data.mean()
        std_val = data.std()
        axes[i].axvline(mean_val, color='red', linestyle='--', linewidth=2,
                       label=f'Średnia: {mean_val:.2f}')
        axes[i].axvline(mean_val + std_val, color='orange', linestyle=':', linewidth=2,
                       label=f'+1σ: {mean_val + std_val:.2f}')
        axes[i].axvline(mean_val - std_val, color='orange', linestyle=':', linewidth=2,
                       label=f'-1σ: {mean_val - std_val:.2f}')

        axes[i].set_title(f'{sensor.upper()} Rozkład\nμ={mean_val:.2f}, σ={std_val:.2f}',
                         fontweight='bold', fontsize=9)
        axes[i].set_xlabel(f'Wartość {sensor.upper()}', fontsize=8)
        axes[i].set_ylabel('Częstotliwość', fontsize=8)
        axes[i].grid(True, alpha=0.3)
        if i == 0:  # Only show legend for first plot
            axes[i].legend(fontsize=7, loc='upper right')

    plt.suptitle(f'Rozkłady danych czujników - {dataset}\n'
                f'Analiza statystyczna pomiarów czujników we wszystkich silnikach',
                fontsize=24, fontweight='bold', y=0.98)
    plt.tight_layout()
    plt.savefig(f'sensor_distributions_{dataset}.png', dpi=300, bbox_inches='tight')
    plt.close()

    # 3. Boxplot Analysis for Outlier Detection
    fig, axes = plt.subplots(7, 3, figsize=(18, 24))
    axes = axes.ravel()

    for i, sensor in enumerate(sensor_cols[:21]):
        bp = axes[i].boxplot(train_df[sensor], patch_artist=True,
                           boxprops=dict(facecolor='#1f77b4', alpha=0.7),
                           medianprops=dict(color='red', linewidth=2),
                           whiskerprops=dict(color='black', linewidth=1.5),
                           capprops=dict(color='black', linewidth=1.5),
                           flierprops=dict(marker='o', markerfacecolor='red',
                                         markersize=3, alpha=0.6))

        # Add statistical annotations
        data = train_df[sensor]
        q1, median, q3 = data.quantile([0.25, 0.5, 0.75])
        iqr = q3 - q1
        outliers = len(data[(data < q1 - 1.5*iqr) | (data > q3 + 1.5*iqr)])

        axes[i].set_title(f'{sensor.upper()} Analiza wartości odstających\n'
                         f'Mediana: {median:.2f}, IQR: {iqr:.2f}\n'
                         f'Wartości odstające: {outliers}',
                         fontweight='bold', fontsize=9)
        axes[i].set_ylabel(f'Wartość {sensor.upper()}', fontsize=8)
        axes[i].grid(True, alpha=0.3, axis='y')

    plt.suptitle(f'Analiza wartości odstających czujników - {dataset}\n'
                f'Wykresy pudełkowe pokazujące rozkład danych i wykrywanie wartości odstających dla każdego czujnika',
                fontsize=20, fontweight='bold', y=0.98)
    plt.tight_layout()
    plt.savefig(f'sensor_boxplots_{dataset}.png', dpi=300, bbox_inches='tight')
    plt.close()

def preprocess_data(train_df, test_df):
    """
    Preprocess the data: normalize sensor data.
    """
    print("\n=== Data Preprocessing ===")

    # Separate features and target
    sensor_cols = [col for col in train_df.columns if col.startswith('sensor')]
    op_cols = [col for col in train_df.columns if col.startswith('op')]

    # Features to normalize: operational settings and sensors
    features_to_normalize = op_cols + sensor_cols

    print(f"Normalizing the following features: {features_to_normalize}")
    print("Normalization explanation: We normalize the operational settings and sensor measurements")
    print("to bring them to a common scale (0-1) using MinMaxScaler. This prevents features with")
    print("larger ranges from dominating the model training.")

    # Initialize scaler
    scaler = MinMaxScaler()

    # Fit on training data
    scaler.fit(train_df[features_to_normalize])

    # Transform training data
    train_normalized = train_df.copy()
    train_normalized[features_to_normalize] = scaler.transform(train_df[features_to_normalize])

    # Transform test data
    test_normalized = test_df.copy()
    test_normalized[features_to_normalize] = scaler.transform(test_df[features_to_normalize])

    return train_normalized, test_normalized, scaler, features_to_normalize

def feature_selection(train_df, features, target, k=10):
    """
    Perform feature selection using SelectKBest.
    """
    print(f"\n=== Feature Selection (Top {k} features) ===")

    # Use f_regression for faster feature selection
    selector = SelectKBest(score_func=f_regression, k=k)
    X_selected = selector.fit_transform(train_df[features], train_df[target])

    # Get selected feature names
    selected_features = [features[i] for i in selector.get_support(indices=True)]
    selected_scores = selector.scores_[selector.get_support(indices=True)]

    print(f"Selected features: {selected_features}")
    print(f"Feature scores: {dict(zip(selected_features, selected_scores))}")

    # Update training data with selected features
    train_selected = train_df[selected_features + [target]].copy()

    return train_selected, selected_features

def train_model(train_df, selected_features, target):
    """
    Train a Random Forest regression model.
    """
    print("\n=== Model Training ===")

    # Prepare training data
    X_train = train_df[selected_features]
    y_train = train_df[target]

    # Train XGBoost
    model = XGBRegressor(n_estimators=50, random_state=42, n_jobs=1)
    model.fit(X_train, y_train)

    print("XGBoost model trained successfully.")
    print(f"Number of features: {len(selected_features)}")
    print(f"Training samples: {len(X_train)}")

    return model

def prepare_test_data(test_df, selected_features, rul_df):
    """
    Prepare test data for evaluation.
    For each unit in test data, take the last cycle's features and assign the corresponding RUL.
    """
    # Get the last cycle for each unit in test data
    test_last_cycle = test_df.groupby('unit').last().reset_index()

    # Add RUL from rul_df
    test_last_cycle['RUL'] = rul_df['RUL']

    # Select only the features used in training
    X_test = test_last_cycle[selected_features]
    y_test = test_last_cycle['RUL']

    return X_test, y_test

def evaluate_model(model, X_test, y_test, dataset):
    """
    Evaluate the model on test data.
    """
    print("\n=== Model Evaluation ===")

    # Make predictions
    y_pred = model.predict(X_test)

    # Calculate metrics
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)
    mape = mean_absolute_percentage_error(y_test, y_pred)

    print(f"RMSE: {rmse:.2f}")
    print(f"MAE: {mae:.2f}")
    print(f"MAPE: {mape:.2f}")

    # Professional scatter plot
    plt.style.use('seaborn-v0_8-whitegrid')
    plt.rcParams.update({
        'font.size': 14,
        'axes.labelsize': 16,
        'axes.titlesize': 18,
        'xtick.labelsize': 14,
        'ytick.labelsize': 14,
        'legend.fontsize': 14
    })

    fig, ax = plt.subplots(figsize=(12, 10))

    # Scatter plot
    scatter = ax.scatter(y_test, y_pred, alpha=0.7, s=60,
                        c=np.abs(y_test - y_pred), cmap='RdYlBu_r',
                        edgecolors='black', linewidth=0.5)

    # Perfect prediction line
    min_val = min(y_test.min(), y_pred.min())
    max_val = max(y_test.max(), y_pred.max())
    ax.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=3,
            label='Doskonałe przewidywanie', alpha=0.8)

    # Add colorbar
    cbar = plt.colorbar(scatter, ax=ax, shrink=0.8)
    cbar.set_label('Bezwzględny błąd (cykle)', fontweight='bold', fontsize=14)

    # Add metrics as text box
    errors = np.abs(y_test - y_pred)
    mean_error = errors.mean()
    large_errors = len(errors[errors > 50])  # Number of predictions with error > 50 cycles
    metrics_text = f'RMSE: {rmse:.2f}\nMAE: {mae:.2f}\nMAPE: {mape:.2f}\nŚredni błąd bezwzględny: {mean_error:.2f}\nLiczba dużych błędów (>50 cykli): {large_errors}'
    ax.text(0.05, 0.95, metrics_text, transform=ax.transAxes,
            fontsize=12, verticalalignment='top',
            bbox=dict(boxstyle='round,pad=0.5', facecolor='white',
                     edgecolor='black', alpha=0.8))

    ax.set_xlabel('Rzeczywista pozostała żywotność użytkowa (cykle)', fontweight='bold')
    ax.set_ylabel('Przewidywana pozostała żywotność użytkowa (cykle)', fontweight='bold')
    ax.set_title(f'Wydajność przewidywania RUL - {dataset}\n'
                f'Ewaluacja modelu XGBoost na zbiorze testowym',
                fontweight='bold', pad=20)
    ax.grid(True, alpha=0.3)
    ax.legend(frameon=True, fancybox=True, shadow=True)

    plt.tight_layout()
    plt.savefig(f'rul_predictions_{dataset}.png', dpi=300, bbox_inches='tight')
    plt.close()

    return rmse, mae, mape

def main():
    """
    Main pipeline execution for all FD datasets.
    """
    datasets = ['FD001', 'FD002', 'FD003', 'FD004']

    for dataset in datasets:
        print(f"\n{'='*60}")
        print(f"Processing Dataset: {dataset}")
        print(f"{'='*60}")

        # File paths
        train_file = f'train_{dataset}.txt'
        test_file = f'test_{dataset}.txt'
        rul_file = f'RUL_{dataset}.txt'

        try:
            # 1. Data Loading & Integrity Checks
            print("\n1. Loading Data...")
            train_df, test_df, rul_df = load_data(train_file, test_file, rul_file)

            data_integrity_checks(train_df, f"Training Data ({dataset})")
            data_integrity_checks(test_df, f"Test Data ({dataset})")

            # 2. Calculate RUL for training data
            print("\n2. Calculating RUL for Training Data...")
            train_df = calculate_rul(train_df)
            print(f"Training data shape after RUL calculation: {train_df.shape}")
            print(f"RUL statistics:\n{train_df['RUL'].describe()}")

            # 3. Exploratory Data Analysis
            print("\n3. Performing Exploratory Data Analysis...")
            exploratory_data_analysis(train_df, test_df, dataset)

            # 4. Preprocessing
            print("\n4. Data Preprocessing...")
            train_processed, test_processed, scaler, all_features = preprocess_data(train_df, test_df)

            # 5. Feature Selection
            print("\n5. Feature Selection...")
            train_selected, selected_features = feature_selection(train_processed, all_features, 'RUL', k=10)

            # 6. Model Training
            print("\n6. Model Training...")
            model = train_model(train_selected, selected_features, 'RUL')

            # 7. Prepare Test Data and Evaluate
            print("\n7. Model Evaluation...")
            X_test, y_test = prepare_test_data(test_processed, selected_features, rul_df)
            rmse, mae, mape = evaluate_model(model, X_test, y_test, dataset)

            print(f"\n{dataset} Results Summary:")
            print(f"RMSE: {rmse:.2f}")
            print(f"MAE: {mae:.2f}")
            print(f"MAPE: {mape:.2f}")

        except Exception as e:
            print(f"Error processing {dataset}: {str(e)}")
            continue

    print(f"\n{'='*60}")
    print("All datasets processed successfully!")
    print(f"{'='*60}")

if __name__ == "__main__":
    main()