# ⭐ ReviewSense AI
### Intelligent Customer Review Analysis and Summarization System

ReviewSense AI is a machine learning-based application that analyzes customer product reviews and identifies whether they express positive or negative sentiment.

The application helps users and businesses understand customer opinions, identify product strengths and weaknesses, and obtain a summarized view of customer feedback.

## 🚀 Features

- **Sentiment Classification:** Classifies customer reviews as positive or negative.
- **Manual Review Analysis:** Allows users to enter multiple reviews.
- **CSV and Excel Upload:** Supports bulk analysis through CSV and XLSX files.
- **Sentiment Dashboard:** Displays positive and negative review counts and visualizations.
- **Customer Feedback Summary:** Displays representative positive and negative reviews.
- **Product Aspect Analysis:** Identifies aspects such as battery, camera, display, performance, price, delivery and quality.
- **Overall Customer Summary:** Provides an overall summary based on predicted sentiments and identified aspects.
- **Download Results:** Allows users to download analysis results as a CSV file.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Pandas | Data processing |
| NumPy | Numerical operations |
| Scikit-learn | Machine learning |
| TF-IDF | Text feature extraction |
| Logistic Regression | Sentiment classification |
| Streamlit | Web application and dashboard |
| Matplotlib | Data visualization |
| Joblib | Saving and loading the trained model |

## 🧠 Machine Learning Approach

The project uses a supervised machine learning approach.

**1. Dataset Preparation**

Product reviews are collected and prepared for training and testing.

**2. Text Preprocessing and Feature Extraction**

TF-IDF (Term Frequency–Inverse Document Frequency) converts review text into numerical features that the machine learning algorithm can process.

**3. Model Training**

Logistic Regression is trained using the extracted text features and sentiment labels.

**4. Model Evaluation**

The trained model is evaluated using accuracy, precision, recall, F1-score and a confusion matrix.

**5. Prediction**

The trained model predicts whether new customer reviews are positive or negative.

## 📊 Model Performance

The initial trained model achieved:

- Accuracy: **87.9%**
- Algorithm: Logistic Regression
- Feature Extraction: TF-IDF

Performance is based on the project's current test dataset. Results may vary on other datasets.

## 🏗️ Project Structure

```text
ReviewSense-AI/
│
├── dataset/
│   ├── product_train.csv
│   ├── product_test.csv
│   └── sample_reviews.csv
│
├── models/
│   └── sentiment_model.pkl
│
├── app.py
├── train_model.py
├── test_model.py
├── summarizer.py
├── README.md
└── requirements.txt
```

## ⚙️ Installation and Setup

**1. Clone the repository**

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd ReviewSense-AI
```

**2. Create a virtual environment**

```bash
python -m venv venv
```

**3. Activate the virtual environment**

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

**4. Install dependencies**

```bash
pip install -r requirements.txt
```

**5. Run the application**

```bash
streamlit run app.py
```

The application will open in your browser.

## 📌 Current Limitations

- Sentiment classification is limited to positive and negative categories.
- Product aspect detection uses keyword matching.
- Customer feedback and overall summaries use rule-based and extractive techniques rather than a generative language model.
- Prediction performance depends on the training dataset and the nature of incoming reviews.

## 🔮 Future Enhancements

- Add neutral sentiment classification.
- Implement advanced aspect-based sentiment analysis.
- Integrate an AI-based abstractive summarization model.
- Support multiple languages.
- Add interactive filtering and product comparison.
- Improve model performance using additional datasets and evaluation techniques.

## 👨‍💻 Project Information

**Project Name:** ReviewSense AI  
**Domain:** Artificial Intelligence and Machine Learning  
**Application Framework:** Streamlit  
**Language:** Python

---

*ReviewSense AI – Turning customer reviews into meaningful insights.*