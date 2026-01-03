import re

import nltk
import numpy as np
import pandas as pd
from datasets import load_dataset
from gensim.models import Word2Vec
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from tqdm import tqdm

# Initialize progress bars for Pandas operations
tqdm.pandas()

# Download necessary tokenizer data (quietly)
nltk.download("punkt", quiet=True)
nltk.download("punkt_tab", quiet=True)

# ---------------------------------------------------------
# 1. LOAD DATA (IMDB VERSION)
# ---------------------------------------------------------
print("--- Loading IMDB Dataset ---")
# Load the dataset from Hugging Face
dataset = load_dataset("imdb")

# Convert the 'train' split to a Pandas DataFrame
# We take a sample (e.g., 5000 rows) to keep training fast for testing.
# Remove .head(5000) to use the full 25k dataset.
df = pd.DataFrame(dataset["train"])

# Rename columns to match your existing pipeline
# IMDB has 'text' and 'label' (0=Negative, 1=Positive)
df = df.rename(columns={"text": "text"})

# Map labels for readability (Optional, but helps validation)
label_map = {0: "negative_review", 1: "positive_review"}
df["label"] = df["label"].map(label_map)

print(f"Loaded {len(df)} rows.")


# ---------------------------------------------------------
# 2. PREPROCESSING & CLEANING
# ---------------------------------------------------------
def clean_review_text(text):
    """
    Standardizes text for the machine spirit.
    Handles 40k quirks like 'God-Emperor' by splitting dashes to preserve both words.
    """
    # 1. Lowercase for uniformity
    text = str(text).lower()

    # 2. Remove HTML tags (artifact cleaning)
    text = re.sub(r"<.*?>", "", text)

    # 3. Replace dashes with spaces (Vital for Word2Vec on small data)
    # "god-emperor" -> "god emperor". The model knows 'god' and 'emperor', but not 'god-emperor'.
    text = text.replace("-", " ")

    # 4. Remove punctuation, keeping only alphanumeric and spaces
    text = re.sub(r"[^a-z0-9\s]", "", text)

    # 5. Collapse extra whitespace
    text = re.sub(r"\s+", " ", text).strip()

    return text


print("Cleaning intercept logs...")
df["text"] = df["text"].progress_apply(clean_review_text)


# ---------------------------------------------------------
# 3. SPLIT DATA
# ---------------------------------------------------------
def split_train_test(df, test_size=0.3, shuffle_state=True):
    X_train, X_test, Y_train, Y_test = train_test_split(
        df[["text"]],
        df["label"],
        shuffle=shuffle_state,
        test_size=test_size,
        random_state=42,
    )
    print("\nTraining Data Distribution:")
    print(Y_train.value_counts())

    # Reset indices to avoid misalignment errors later
    X_train = X_train.reset_index()
    X_test = X_test.reset_index()
    Y_train = Y_train.to_frame().reset_index()
    Y_test = Y_test.to_frame().reset_index()

    return X_train, X_test, Y_train, Y_test


X_train, X_test, Y_train, Y_test = split_train_test(df)


# ---------------------------------------------------------
# 4. TOKENIZATION
# ---------------------------------------------------------
def tokenize_sentence(text: str) -> list:
    """
    Splits text into a list of sentences, each containing a list of words.
    Returns: [['word1', 'word2'], ['word3', 'word4']]
    """
    sentences = [nltk.word_tokenize(sent) for sent in nltk.sent_tokenize(text)]
    return sentences


print("Tokenizing sentences...")
X_train["tokenized_text"] = X_train["text"].progress_apply(tokenize_sentence)
X_test["tokenized_text"] = X_test["text"].progress_apply(tokenize_sentence)


# Helper to flatten data for Word2Vec training
def create_nested_list_of_tokenized_sentences(df: pd.DataFrame) -> list:
    df_exploded = df.explode("tokenized_text")
    df_exploded.reset_index(drop=True, inplace=True)
    sentences_text = list(df_exploded["tokenized_text"])
    return sentences_text


sentences_text = create_nested_list_of_tokenized_sentences(X_train)
print(f"Training Word2Vec on {len(sentences_text)} sentences.")

# ---------------------------------------------------------
# 5. EMBEDDING TRAINING (IMDB CONFIG)
# ---------------------------------------------------------
# IMDB sentences are longer and vocabulary is huge (English language).
# We need a bigger brain (vector_size) and stronger filters (min_count).
model = Word2Vec(
    sentences=sentences_text,  # No need to multiply * 10 for IMDB, data is sufficient
    vector_size=100,  # INCREASE: 10 -> 100 (English is complex)
    window=5,  # INCREASE: 3 -> 5 (Context matters more)
    min_count=5,  # INCREASE: 1 -> 5 (Ignore typos and rare names)
    epochs=10,  # DECREASE: 50 -> 10 (Data is large, 50 takes too long)
    sg=1,
    seed=42,
    workers=4,  # ADD: Use multicore processing for speed
)

# Sanity Check
try:
    print(f"Most similar to 'emperor': {model.wv.most_similar('emperor')[0]}")
except KeyError:
    print("Warning: 'emperor' not found in vocabulary.")


# ---------------------------------------------------------
# 6. VECTORIZATION (Averaging)
# ---------------------------------------------------------
def calculate_avg_review_embedding(tokenized_sentences: list) -> np.ndarray:
    """
    Converts a message (list of sentences) into a single vector.
    Logic: Sum(Vector(Word)) / Count(Words)
    """
    vectors = []
    word2vec_model_vocab = set(model.wv.index_to_key)  # Set for O(1) speed
    vector_dims = model.vector_size

    for word_sentence in tokenized_sentences:
        word_count = 0
        single_sentence_embedding = np.zeros(vector_dims)

        for word in word_sentence:
            if word in word2vec_model_vocab:
                single_sentence_embedding = single_sentence_embedding + model.wv[word]
                word_count = word_count + 1

        if word_count != 0:
            single_sentence_embedding = single_sentence_embedding / word_count
        vectors.append(single_sentence_embedding)

    if len(vectors) == 0:
        return np.zeros(vector_dims)

    return sum(vectors) / len(vectors)


print("Vectorizing input data...")
X_train["avg_word_embedding"] = X_train["tokenized_text"].progress_apply(
    calculate_avg_review_embedding
)
X_test["avg_word_embedding"] = X_test["tokenized_text"].progress_apply(
    calculate_avg_review_embedding
)

# ---------------------------------------------------------
# 7. NEURAL NETWORK TRAINING (MLP)
# ---------------------------------------------------------
print("Training Classifier...")
clf = MLPClassifier(random_state=42, max_iter=700, hidden_layer_sizes=(100, 50))

# We use np.stack to ensure the format is (n_samples, n_features)
clf.fit(np.stack(X_train["avg_word_embedding"].to_numpy()), Y_train["label"])

# ---------------------------------------------------------
# 8. EVALUATION
# ---------------------------------------------------------
Y_pred = clf.predict(np.stack(X_test["avg_word_embedding"].to_numpy()))
score = clf.score(np.stack(X_test["avg_word_embedding"].to_numpy()), Y_test["label"])

print("\n" + "=" * 40)
print(f"MODEL ACCURACY: {score * 100:.2f}%")
print("=" * 40)

print("\nDetailed Report:")
print(classification_report(Y_test["label"], Y_pred))

tn, fp, fn, tp = confusion_matrix(Y_test["label"], Y_pred).ravel()
print(f"True Loyalists: {tn} | False Heretics (False Pos): {fp}")
print(f"True Heretics:  {tp} | Missed Heretics (False Neg): {fn}")


# ---------------------------------------------------------
# 9. LIVE FIRE TESTING (Validation)
# ---------------------------------------------------------
def predict_vox_intercept(raw_text):
    """
    Takes a raw string, runs the full pipeline, and returns the prediction.
    """
    # 1. Clean
    clean_text = clean_review_text(raw_text)
    # 2. Tokenize
    tokens = tokenize_sentence(clean_text)
    # 3. Vectorize
    vector = calculate_avg_review_embedding(tokens)
    # 4. Predict (reshape to 1 sample, n features)
    prediction = clf.predict([vector])
    return prediction[0]


print("\n" + "=" * 40)
print("LIVE VOX INTERCEPT ANALYSIS")
print("=" * 40)

test_cases = [
    "Fun trip to the movies. Cleves close to the book. Acting is good- especially given the source material.",
    "Action! Twisted ending but the best! Superb acting..just a sit on the edge of your seat movie",
    "I really enjoyed this movie! I have read all three books in the series and was very excited to see it come to life. I liked that a lot of the movie was accurate to the books, with a few changes to add shock value of course.",
    "The Housemaid paints in very broad strokes...however, if you wait it out, it gets into a much more horror-adjacent, nasty phase which feels like a decent payoff for all the waiting around and second-guessing where it's all going.",
    "The film stages inequality, but doesn't question it. The camera and the script reproduce the codes of the domestic thriller without dismantling its mechanisms.",
    "The worst thing about The Housemaid is that it's violent at times, but cloying at others. We'll never know if Sweeney's performance is the way it is because of the Bridesmaids director's choices or the script",
]

for msg in test_cases:
    prediction = predict_vox_intercept(msg)
    # Format output for readability
    status = "[POSITIVE]" if prediction == "positive_review" else "[ NEGATIVE ]"
    print(f"{status} : {msg}")
