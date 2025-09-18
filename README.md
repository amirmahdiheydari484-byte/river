# River Flow Analysis Project

## Overview
This project provides a comprehensive analysis system for river flow prediction using deep learning models. It analyzes time series data with different periods (50, 30, and 40 years) and evaluates the impact of various features on flow predictions.

## Features
- **Multiple Deep Learning Models**: LSTM, GRU, CNN-LSTM, and Transformer architectures
- **Comprehensive Feature Analysis**: Feature importance ranking and effect analysis
- **Error Metrics**: R², RMSE, MAE, MBE, NSE, and additional metrics
- **Excel Integration**: Automatic generation of comprehensive Excel reports
- **Multi-sheet Analysis**: Processes multiple sheets in Excel files
- **Feature Ranking**: Identifies top 5 most important features and least important features

## Installation

1. Install required packages:
```bash
pip install -r requirements.txt
```

2. Make sure your Excel file (`gilan.m.xlsx`) is in the project directory.

## Usage

### Basic Usage
```python
from main_analysis import RiverFlowAnalysis

# Initialize analysis
analysis = RiverFlowAnalysis("gilan.m.xlsx", "results")

# Run complete analysis
results = analysis.run_complete_analysis()

# Print summary
analysis.print_analysis_summary()
```

### Command Line Usage
```bash
python main_analysis.py
```

## Project Structure

```
new-project/
├── requirements.txt          # Python dependencies
├── data_processor.py         # Data reading and preprocessing
├── deep_learning_model.py    # Deep learning models
├── feature_analyzer.py       # Feature importance analysis
├── metrics_calculator.py     # Error metrics calculation
├── excel_generator.py        # Excel report generation
├── main_analysis.py          # Main analysis script
├── README.md                 # This file
└── gilan.m.xlsx             # Your data file
```

## Output

The analysis generates:

1. **Comprehensive Excel Report** (`results/river_flow_analysis_report.xlsx`) with:
   - Summary sheet with overall results
   - Error metrics matrix for all flows
   - Feature importance analysis
   - Detailed analysis for each sheet

2. **Console Output** with:
   - Analysis progress
   - Best performing models
   - Average metrics across all flows

## Model Types

The system tests four different deep learning architectures:

1. **LSTM**: Long Short-Term Memory networks
2. **GRU**: Gated Recurrent Unit networks
3. **CNN-LSTM**: Convolutional Neural Network + LSTM hybrid
4. **Transformer**: Attention-based transformer model

## Error Metrics

The system calculates the following metrics:
- **R²**: Coefficient of Determination
- **RMSE**: Root Mean Square Error
- **MAE**: Mean Absolute Error
- **MBE**: Mean Bias Error
- **NSE**: Nash-Sutcliffe Efficiency

## Feature Analysis

For each flow, the system:
1. Calculates feature importance using multiple methods
2. Ranks features by importance
3. Identifies top 5 most important features
4. Identifies least important feature
5. Analyzes feature effects on flow predictions

## Data Requirements

Your Excel file should contain:
- Multiple sheets with time series data
- Flow columns (identified by keywords like 'دبی', 'flow', 'discharge')
- Feature columns (identified by keywords like 'بارش', 'precipitation', 'temperature')
- Numeric data for analysis

## Customization

You can customize the analysis by:
- Modifying model types in `main_analysis.py`
- Adjusting sequence length for time series
- Changing feature identification keywords in `data_processor.py`
- Adding new error metrics in `metrics_calculator.py`

## Troubleshooting

1. **Memory Issues**: Reduce sequence length or batch size
2. **Missing Data**: The system automatically handles missing values
3. **Excel Format**: Ensure your Excel file is in .xlsx format
4. **Dependencies**: Make sure all packages are installed correctly

## Support

For issues or questions, please check the console output for error messages and ensure your data format matches the expected structure.
