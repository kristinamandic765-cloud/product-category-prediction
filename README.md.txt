# Product Category Prediction

## Description
This project uses Machine Learning to predict product categories based on product titles.

The model is trained using the products.csv dataset, which contains product information and category labels.

## Dataset
The dataset contains approximately 35,000 product records and 10 product categories.

## Machine Learning Algorithms
Three algorithms were tested:
- Logistic Regression
- Random Forest
- Naive Bayes

## Model Performance

| Model | Accuracy |
|---|---:|
| Logistic Regression | 95.44% |
| Random Forest | 95.03% |
| Naive Bayes | 93.96% |

Logistic Regression was selected as the final model because it achieved the highest accuracy.

## Technologies Used
- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Joblib
- Google Colab

## Project Files
- `products.csv` - Dataset
- `product_category_prediction.ipynb` - Jupyter Notebook
- `product_category_model.pkl` - Trained model and TF-IDF vectorizer
- `train_model.py` - Script for training the model
- `predict_category.py` - Script for predicting product categories
- `README.txt` - Project documentation

## How to Run

### 1. Install dependencies
```bash
pip install pandas numpy scikit-learn matplotlib seaborn joblib
```

### 2. Train the model
```bash
python train_model.py
```

### 3. Predict product categories
```bash
python predict_category.py
```

Enter a product title when prompted. Type `exit` to stop the program.

## Example Predictions

- Apple iPhone 7 -> Mobile Phones
- Olympus E-M10 -> Digital Cameras
- Kenwood microwave -> Microwaves
- Bosch washing machine -> Washing Machines
- Bosch fridge freezer -> Fridge Freezers

## Results
The final Logistic Regression model achieved an accuracy of 95.44% on the test dataset.

The model successfully classified all six predefined example products.

## Author
Kristina Mandic