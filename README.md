# UFC Fight Outcome Prediction

A machine learning and data analysis project that explores how fighter statistics relate to UFC fight outcomes. The project combines historical fight results with fighter profiles, investigates patterns in the data, and implements a decision tree and random forest classifier from scratch in Python to predict whether the red-corner fighter wins.

## Project Highlights

- Created a custom matchup dataset by cleaning and combining fighter profiles with historical fight results.
- Engineered numerical features representing the difference between opponents' physical attributes and performance statistics.
- Conducted exploratory data analysis using box plots, win-rate bar charts, and pair plots.
- Implemented a decision tree using Gini impurity without relying on scikit-learn's tree classifier.
- Built a custom random forest using bootstrap sampling, random feature subsets, and majority voting.
- Achieved approximately **64.7% accuracy** in the recorded test run with 100 trees.

## Technologies

- **Python** — data processing and model implementation
- **Pandas and NumPy** — data cleaning, feature engineering, and numerical computation
- **Matplotlib and Seaborn** — exploratory data visualization
- **scikit-learn** — train/test splitting
- **Jupyter Notebook** — development and experimentation

## Data and Feature Engineering

The project uses the fighter profiles in `Data/raw_fighter_details.csv` and fight results in `Data/stats_n_scorecards.csv`. The preprocessing notebook standardizes fighter names, converts physical measurements and percentages into numerical values, encodes fighting stance, and filters records with incomplete statistics. Draws and no contests are excluded.

For each matchup, the processed dataset represents the red-corner fighter's attributes minus the blue-corner fighter's attributes. Features include height, weight, reach, stance, striking rates, striking accuracy and defense, takedown statistics, and submission averages.

The target variable, `result`, represents a red-corner win (1) or loss (0).

## Methodology

1. **Data preparation:** Clean source CSV files, match opponents to their fighter profiles, calculate feature differences, and export the processed dataset.
2. **Exploratory data analysis:** Examine individual features and combinations of features to identify relationships with fight outcomes. No strong, obvious relationship emerged from the initial visualizations alone.
3. **Decision tree:** Evaluate candidate split thresholds across features, select the split with the lowest weighted Gini impurity, and recursively build branches.
4. **Random forest:** Train multiple custom trees using bootstrapped training samples and a randomly selected subset of four features per tree.
5. **Evaluation:** Use a 90/10 train/test split and combine tree predictions through majority voting to calculate classification accuracy.

## Results

The notebook records the following approximate accuracy across experiments with different numbers of trees and data splits:

| Number of trees | Approximate accuracy |
| ---: | ---: |
| 1 | 58% |
| 10 | 58% |
| 50 | 63.5% |
| 100 | **65%** |
| 200 | 63.5% |
| 500 | 64% |

The saved 100-tree run achieved 64.7% test accuracy. Increasing the number of trees beyond 100 did not consistently improve the recorded results.

### Decision Tree Visualization

![Custom decision tree visualization](Data/CustomDT.png)

## Repository Structure

```text
UFC_DataAnalysis/
├── Data/
│   ├── raw_fighter_details.csv
│   ├── stats_n_scorecards.csv
│   ├── custom_fighter_dataset.csv
│   └── CustomDT.png
├── fighter_dataset.ipynb      # Data preprocessing and feature engineering
├── data_visualization.ipynb   # Exploratory data analysis
├── decision_tree.ipynb        # Custom decision tree and random forest
└── requirements.txt
```

## Getting Started

Clone the repository and open its project directory:

```bash
git clone https://github.com/DeerajA/UFC_DataAnalysis.git
cd UFC_DataAnalysis
```

Create a Python virtual environment if needed, then install the packages used by the notebooks:

```bash
python -m venv .venv
# macOS/Linux:
source .venv/bin/activate
# Windows (PowerShell): .venv\Scripts\Activate.ps1
python -m pip install pandas numpy matplotlib seaborn scikit-learn notebook
jupyter notebook
```

Run the notebooks in this order:

1. [fighter_dataset.ipynb](fighter_dataset.ipynb)
2. [data_visualization.ipynb](data_visualization.ipynb)
3. [decision_tree.ipynb](decision_tree.ipynb)

The processed CSV is already included in the repository, so the visualization and modeling notebooks can also be explored directly.

## Limitations and Future Improvements

- The recorded accuracy is exploratory and may vary because forest sampling is randomized.
- Fighter-level statistics should be verified as available before each historical matchup to avoid potential data leakage.
- A chronological test split and additional metrics, such as precision, recall, and ROC-AUC, could provide a more rigorous evaluation.
- Future work could compare the custom implementation against standard machine learning models and incorporate additional pre-fight features.

## Author

Deeraj Anandraj — [GitHub](https://github.com/DeerajA)
