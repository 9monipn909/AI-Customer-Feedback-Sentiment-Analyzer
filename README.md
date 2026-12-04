# AI Customer Feedback Sentiment Analyzer

## Project Overview
This project uses Machine Learning and Natural Language Processing (NLP) to analyze customer feedback and classify it into three categories:

- Positive
- Negative
- Neutral

## Technologies Used
- Python
- Machine Learning
- Natural Language Processing (NLP)
- Pandas
- Scikit-learn
- TF-IDF
- Logistic Regression
- Streamlit

## Project Features
- Customer feedback text input
- Automatic sentiment prediction
- Prediction confidence score
- Simple interactive user interface

## How It Works
1. Customer feedback is collected as text.
2. The dataset is loaded using Pandas.
3. TF-IDF converts text into numerical features.
4. Logistic Regression trains the classification model.
5. The trained model predicts the sentiment of new feedback.
6. Streamlit displays the prediction.

## Project Structure

```text
AI-Customer-Feedback-Sentiment-Analyzer/
│
├── app.py
├── train_model.py
├── requirements.txt
├── README.md
└── data/
    └── feedback.csv
```

## How to Run

Install dependencies:

```bash
pip install -r requirements.txt
```

Train the model:

```bash
python train_model.py
```

Launch the application:

```bash
streamlit run app.py
```

## Future Improvements
- Use a larger real-world feedback dataset.
- Improve model accuracy.
- Add sentiment visualization.
- Store customer feedback history.
- Compare different machine learning algorithms.

## Author
Monika PN
