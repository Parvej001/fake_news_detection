# 📰 Fake News Detection using TensorFlow in Python  

## 📌 Overview  
Fake news can spread misinformation, mislead readers, and influence public opinion.  
This project builds a **deep learning model using TensorFlow** to classify news articles as **REAL** or **FAKE**.  

The model uses **LSTM with word embeddings (GloVe)** to capture context from text data.  
It achieves ~97% training accuracy and ~75% validation accuracy.  

---

## 🚀 Features  
- Preprocessing of dataset (cleaning + encoding labels).  
- Tokenization & padding of news titles/text.  
- Word embeddings using **GloVe (50d)**.  
- **LSTM + Conv1D** model for sequence classification.  
- Detects fake/real news from text input.  
- Easily extendable to integrate with news/media apps.  

---

## 🛠️ Tech Stack  
- **Language**: Python 3.x  
- **Libraries**: NumPy, Pandas, Scikit-learn, TensorFlow/Keras  
- **Embedding**: GloVe 6B (50-dimensional)  

---

## 📂 Dataset  
The dataset contains:  
- `title` → News headline  
- `text` → News content  
- `label` → REAL / FAKE  

Example structure:  

| title                        | text                   | label |  
|------------------------------|------------------------|-------|  
| "COVID cases rise globally"  | "...article content..." | REAL  |  
| "Aliens captured in France"  | "...article content..." | FAKE  |  

Dataset can be downloaded from [Fake News Dataset](https://www.kaggle.com/c/fake-news).  

---

## ⚙️ Installation  

Clone the repo and install dependencies:  

```bash
git clone https://github.com/your-username/fake-news-detection.git
cd fake-news-detection
pip install -r requirements.txt


📊 Model Architecture

Embedding Layer – Pre-trained GloVe embeddings

Conv1D + MaxPooling1D – Extract local patterns

LSTM (64 units) – Capture sequential dependencies

Dense Layer – Output layer with sigmoid activation

🚦 Usage
1. Train the Model
python train.py

2. Sample Prediction
X = "Karry to go to France in gesture of sympathy"

sequences = tokenizer1.texts_to_sequences([X])
sequences = pad_sequences(sequences, maxlen=max_length, padding=padding_type, truncating=trunc_type)

if model.predict(sequences, verbose=0)[0][0] >= 0.5:
    print("This news is True")
else:
    print("This news is False")

📈 Results

Training Accuracy: ~97%

Validation Accuracy: ~75%

Further improvements possible with:

Hyperparameter tuning

Attention mechanisms

Larger/cleaner datasets

🧩 Future Work

Integrate with news websites to auto-flag fake news.

Build a browser extension for real-time fake news detection.

Use transformer models (BERT, RoBERTa) for higher accuracy.

📚 References

TensorFlow Documentation

Keras Tokenizer & Sequences

Stanford GloVe Embeddings


Output:
![alt text](image.png)

![alt text](image-1.png)

![alt text](image-2.png)