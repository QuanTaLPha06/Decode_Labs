# DecodeLabs Data Science Projects

Weekly projects and coursework scripts for the DecodeLabs Data Science track.

## Branches

- `week-1`: Project 1 original state (Dec 17, 2026)
- `week-2`: Project 1 + Project 2 folder layout (Dec 17, 2026)
- `week-3`: Adds Week 3 unsupervised customer segmentation

## Projects

| Week | Topic | Folder |
|---|---|---|
| Week 1 | Data Cleaning, Missingness Handling, Feature Engineering | [Week_01_EDA_Feature_Engineering/](Week_01_EDA_Feature_Engineering/) |
| Week 2 | Imbalanced Fraud Classification (`SMOTE`, `RandomForest`, `LogisticRegression`) | [Week_02_Fraud_Detection/](Week_02_Fraud_Detection/) |
| Week 3 | Unsupervised Customer Segmentation (`StandardScaler`, `PCA`, `KMeans`) | [Week_03_Customer_Segmentation/](Week_03_Customer_Segmentation/) |

## Running Tests

```bash
pip install -r requirements.txt
python -m unittest discover -s Week_01_EDA_Feature_Engineering/tests -v
python -m unittest discover -s Week_02_Fraud_Detection/tests -v
python -m unittest discover -s Week_03_Customer_Segmentation/tests -v
```
