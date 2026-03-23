# 💬 Spam Message Classifier

An end-to-end Machine Learning web application that detects spam text messages using Natural Language Processing (NLP).

## 🚀 Overview

This project implements a Naive Bayes machine learning model (`MultinomialNB`) trained on a dataset of real, human-labeled text messages. The text data is vectorized using `CountVectorizer` to convert English words into mathematical features. 

The trained model is then deployed using a lightweight **Flask** web server, allowing users to interact with the classifier in real-time through a clean, responsive UI built with Bootstrap.

## 🛠️ Tech Stack & Features
- **Backend:** Python, Flask
- **Machine Learning:** Scikit-Learn, Pandas, Numpy
- **Frontend:** HTML5, CSS3, Bootstrap 5
- **Concepts Applied:** Text Vectorization (NLP), Classification, Model Persistance (Pickle)
- **Accuracy:** ~98% on test data

## ⚙️ How to Run Locally

1. **Clone the repository:**
   ```bash
   git clone <your-repo-url>
   cd ml_project
   ```

2. **Create a Virtual Environment & Install Dependencies:**
   ```bash
   python -m venv venv
   # On Windows:
   .\venv\Scripts\Activate.ps1
   # On Mac/Linux:
   source venv/bin/activate
   
   pip install -r requirements.txt
   ```

3. **Train the Model:** *(Optional, the model is already pre-trained and saved as `.pkl`)*
   ```bash
   python train.py
   ```

4. **Start the Web Server:**
   ```bash
   python app.py
   ```
   Open your browser and navigate to `http://127.0.0.1:5000` to test the application!
