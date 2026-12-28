# Network-intrusion-project-1
An end-to-end ETL and Exploratory Data Analysis project using the CIC-IDS2017 dataset. Includes data extraction, Pydantic validation, data cleaning, duplicate detection, Parquet storage, SQLite database integration, and network traffic analysis using Python.
# Network Intrusion Detection System – ETL & Exploratory Data Analysis

## Project Overview

This project focuses on developing an ETL (Extract, Transform, Load) pipeline and performing Exploratory Data Analysis (EDA) on the CIC-IDS2017 network traffic dataset.

The main objective is to extract, validate, clean, transform, and analyze network traffic data to prepare a reliable dataset for network intrusion detection.

The project uses Python-based data engineering tools to process network traffic records containing both benign and malicious activities. Data quality checks, duplicate detection, feature analysis, and statistical visualizations are performed to understand the dataset and identify potential issues.

The processed dataset is stored in Parquet format and an SQLite database, making it suitable for further machine-learning development.

## Project Links

| Resource | Link |
|---|---|
| Live Demo | [https://network-intrusion-project-1.streamlit.app/] |
| GitHub Repository | [Project 1 Repository](https://github.com/Imanfatima-ai/Network-intrusion-project-1) |
| Dataset | [CIC-IDS2017 on Kaggle](https://www.kaggle.com/datasets/dhoogla/cicids2017) |

## Project Objectives

- Extract network traffic data from the CIC-IDS2017 dataset.
- Develop an ETL pipeline using Python.
- Validate data using Pydantic.
- Perform data cleaning and preprocessing.
- Identify missing values, invalid values, and duplicate records.
- Investigate conflicting records across attack categories.
- Perform Exploratory Data Analysis.
- Analyze network traffic and attack class distributions.
- Store processed data in Parquet and SQLite formats.
- Prepare a clean dataset for subsequent machine-learning projects.

## Dataset Information

*Dataset:* CIC-IDS2017

*Source:* Canadian Institute for Cybersecurity CIC-IDS2017 dataset, accessed through Kaggle.

*Kaggle Dataset:* dhoogla/cicids2017

The dataset contains network traffic records representing normal and malicious network activities.

### Attack Categories

- Benign
- Bot
- DDoS
- DoS GoldenEye
- DoS Hulk
- DoS Slowhttptest
- DoS slowloris
- FTP-Patator
- SSH-Patator
- PortScan
- Web Attack Brute Force
- Web Attack XSS
- Web Attack Sql Injection
- Infiltration
- Heartbleed

### Processed Dataset Summary

| Attribute | Value |
|---|---:|
| Total records | 2,313,244 |
| Total columns | 79 |
| Features | 77 |
| Label column | 1 |
| Source file column | 1 |
| Missing values after initial cleaning | 0 |
| Storage formats | Parquet and SQLite |

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Pandas | Data manipulation and cleaning |
| NumPy | Numerical operations |
| Pydantic | Data validation |
| Kaggle API | Dataset extraction |
| PyArrow / Parquet | Efficient data storage |
| SQLite | Database storage |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |

## ETL Pipeline

### 1. Extract
- Retrieved the CIC-IDS2017 dataset using the Kaggle API.
- Loaded the eight original Parquet files.
- Combined network traffic records for processing.

### 2. Transform
- Validated dataset structure and data types.
- Checked for missing and infinite values.
- Identified duplicate records.
- Investigated conflicting feature combinations with different labels.
- Performed data quality checks on numerical features.
- Investigated negative values and TCP window sentinel values.
- Prepared the cleaned dataset for downstream analysis.

### 3. Load
- Saved the cleaned dataset in Parquet format.
- Loaded processed data into an SQLite database.
- Organized the output files for reuse in subsequent machine-learning projects.

## Exploratory Data Analysis

EDA was performed to understand the structure and characteristics of network traffic data.

The analysis included:

- Dataset dimensions and data types.
- Attack class distribution.
- Benign versus malicious traffic distribution.
- Missing and infinite value analysis.
- Duplicate record analysis.
- Numerical feature distributions.
- Statistical summaries.
- Data quality investigations.

## Data Cleaning Results

The initial cleaned dataset contains:

- 2,313,244 records.
- 79 columns.
- No missing values or infinite values in the initial cleaned dataset.
- Duplicate and conflicting-record investigations.
- Additional numerical quality checks.

A separate quality-cleaned dataset was also generated. Selected negative numerical values were replaced with missing values for appropriate downstream preprocessing. TCP initial window values of -1 were investigated separately because they can represent sentinel values rather than ordinary numerical measurements.


## Project Structure

text
Network-Intrusion-Detection-ETL-EDA/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── notebooks/
├── src/
├── reports/
├── screenshots/
├── requirements.txt
├── .gitignore
└── README.md


## Installation and Usage

### 1. Clone the repository

bash
git clone YOUR_REPOSITORY_URL
cd Network-Intrusion-Detection-ETL-EDA


### 2. Create a virtual environment

bash
python -m venv .venv


Activate it on Windows:

powershell
.\.venv\Scripts\Activate.ps1


### 3. Install dependencies

bash
pip install -r requirements.txt


### 4. Download the dataset

Download the CIC-IDS2017 dataset from the Kaggle link provided above and place the files in the appropriate data/raw/ directory.

### 5. Run the project

Follow the notebook or Python source files in the repository to execute the ETL pipeline and exploratory data analysis.

## Final Outcome

The project successfully established an ETL and EDA workflow for processing the CIC-IDS2017 dataset.

The final cleaned dataset contains 2,313,244 records and 79 columns and is stored in Parquet format and SQLite for further use.

This project provides the data foundation for the subsequent Network Intrusion Detection machine-learning and deep-learning projects.

## Future Applications

The processed dataset can be used for:

- Traditional machine-learning classification.
- Deep-learning-based intrusion detection.
- Network attack classification.
- Model training and evaluation.
- Further cybersecurity research.
