# Patient-Population-Stratification-from-Health-Insurance-Claims-Data
This is a group effort in fulfillment of the UVA School of Data Science Capstone Project.

## Overview
Our project focuses on taking health insurance data and predicting the risk class of the patient to support clinical decision making. We worked with Sunstone Health and aimed to create a scalable risk prediction pipeline that can flag patients at elevated risk (including events such as cardiac arrest) so clinicians and care teams can intervene sooner with preventative monitoring and treatment. The output will be an interpretable risk score that supports decision-making for key stakeholders such as insurers, healthcare systems, self-insured employers, care management vendors, and life sciences organizations. The pipeline includes general data processing, feature engineering, model building, hyperparameter tuning, and test set evaluation. 

The full dataset is linked in the repo and named __. The dataset covers the history of 5500 patients’ visits over 2 years. The variables collected include birth year, Sunstone ID, claim number, ICD-10 diagnosis codes, HCPCS procedure codes, appointment date, total submitted charge, total provider allowed amount, and total amount paid. For this project, we filtered the dataset to just focus on and model 2 conditions: diabetes and myocardial infarction (MI).

Models/Graph Methods Used:
1. Logistic Regression (with regularization tuning)
2. XGBoost (with threshold tuning)
3. Graph Neural Network (GNN)
4. Knowledge Based Graphs

├── notebooks/
│   ├── Capstone_EDA.ipynb      # XGBoost training pipeline
│   └── Capstone_Model_Building.ipynb        # Logistic Regression training pipeline
├── data/                              # Input data (not included, see below)
    ├── Sunstone Data for UVA.csv
└── README.md

## Repository/code Structure
This Repo consists of three folders. The files for reference contains our data preprocessing and feature engineering steps. We have saved our work into pickle files that are loaded into the files located in files_to_run folder. The files_to_run folder consists of 3 independents jupiter notebooks that present EDA, ML modeling, and knowledge base work.

## How to Run

### Requirements

```bash
pip install xgboost scikit-learn pandas numpy matplotlib
```
Note: torch (PyTorch) is a large package (~2GB). If you only need the risk models, you can skip it.

### Steps

1. Clone the repository
```bash
git clone https://github.com/your-username/your-repo-name.git
cd your-repo-name
```

2. Place the data files in the `data/` directory (included in this repo).

3. Open and run the notebooks in order:
```
notebooks/Capstone_EDA.ipynb
notebooks/Capstone_Model_Building.ipynb
```

OR

### Requirements
```
pip install xgboost scikit-learn pandas numpy matplotlib seaborn networkx torch
```

1. Download and unzip the project folder
2. Open the notebooks in order:

```
notebooks/Capstone_EDA.ipynb
notebooks/Capstone_Model_Building.ipynb
```



## Data
De-identified patient claims data included in the repo. There are multiple rows per patient as it covers each patient's visits over the 2 years. When you run the code, it will automatically do the data preprocessing to group by sunstone ID. 

## Limitations/ Considerations
1. It is important to call out a limitation that the data was not already labelled. Therefore, we had to develop the risk scoring calculation itself and label the data before training the model. So, we don’t have a true standard of comparison or understanding if the risk score labels are truly accurate. We first calculated the risk of the patients using a risk score function we developed using features in the dataset and features added through feature engineering. Then, we set thresholds for each risk level (low, medium, high), separately for MI and diabetes, and adjusted based on the spread of patients across the levels (making it as realistic as possible) and the model was trained on this and then tested on unseen patients.

2. There is some limitation in terms of the data just covering a 2 year time period as many patients’ medical history may be indicative of issues earlier on, so the model may be performing well in certain scenarios as the issue has already been consistent / prevalent at the beginning of the 2 year time period that this data was collected. But, this is just something to note when looking at model results and does not affect the model performance.
   
3. Furthermore, we are focusing on diabetes and MI cases so the model won’t perform well on unseen data that does not fit in those 2 disease categories. In the case that a user wants to look at model performance and identification of high risk patients for breast cancer, the data would have to be filtered, then the model would have to be trained and then evaluated to identify high vs medium vs low risk patients. 



