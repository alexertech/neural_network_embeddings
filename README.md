# Warpdata Analysis

Binary classifier for identifying Chaos vs Imperial communications in intercepted warp transmissions.

## Setup

```bash
poetry install
```

## Usage

Train and evaluate the classifier:

```bash
❯ poetry run python src/warpdata_analysis/train_nn.py
--- Loading Cogitator Banks ---
Cleaning intercept logs...
100%|██████████████████████████████████████████████████████████████████████████████████████████| 5000/5000 [00:00<00:00, 322673.52it/s]

Training Data Distribution:
label
traitor_chaos        1802
imperial_loyalist    1698
Name: count, dtype: int64
Tokenizing sentences...
100%|███████████████████████████████████████████████████████████████████████████████████████████| 3500/3500 [00:00<00:00, 27917.36it/s]
100%|███████████████████████████████████████████████████████████████████████████████████████████| 1500/1500 [00:00<00:00, 45807.68it/s]
Training Word2Vec on 3500 sentences.
Initializing Neural Embedding Matrix...
Most similar to 'emperor': ('protects', 0.9181935787200928)
Vectorizing input data...
100%|███████████████████████████████████████████████████████████████████████████████████████████| 3500/3500 [00:00<00:00, 52572.44it/s]
100%|███████████████████████████████████████████████████████████████████████████████████████████| 1500/1500 [00:00<00:00, 51019.39it/s]
Training Classifier...

========================================
MODEL ACCURACY: 100.00%
========================================

Detailed Report:
                   precision    recall  f1-score   support

imperial_loyalist       1.00      1.00      1.00       719
    traitor_chaos       1.00      1.00      1.00       781

         accuracy                           1.00      1500
        macro avg       1.00      1.00      1.00      1500
     weighted avg       1.00      1.00      1.00      1500

True Loyalists: 719 | False Heretics (False Pos): 0
True Heretics:  781 | Missed Heretics (False Neg): 0

========================================
LIVE VOX INTERCEPT ANALYSIS
========================================
[LOYALIST] : The Emperor protects! Hold the line, brothers!
[ HERETIC ] : Blood for the Blood God! Kill them all!
[LOYALIST] : Requesting medical evac. Astartes down.
[ HERETIC ] : Let the galaxy rot. Grandfather Nurgle loves you.
[LOYALIST] : Glory to the Golden Throne.
[ HERETIC ] : Death to the False Emperor!
[ HERETIC ] : The voices... they won't stop screaming.
```

## How It Works

1. **Text Preprocessing** - Lowercase, remove punctuation, handle compound words
2. **Tokenization** - NLTK sentence/word tokenization
3. **Word2Vec Embeddings** - Skip-gram model trained on corpus vocabulary
4. **Vectorization** - Average word embeddings per message
5. **MLP Classifier** - Two hidden layers (100, 50 neurons)

## Data Format

CSV with columns:

- `message_id` - Unique identifier
- `intercept_text` - Raw message content
- `label` - `imperial_loyalist` or `traitor_chaos`
- `encryption_level` - `none`, `low`, `medium`, `high`, `vermillion`

# IMDB Classic Embeeding Example

Following the same idea as above, used the same concepts to do the IMDB clasification for positive / negative reviews:

Train and evaluate the classifier:

```bash
❯ poetry run python src/warpdata_analysis/train_nn_imdb_sample.py
--- Loading IMDB Dataset ---
Loaded 25000 rows.
Cleaning intercept logs...
100%|█████████████████████████████████████████████████████████████████████████████████████████| 25000/25000 [00:01<00:00, 23199.81it/s]

Training Data Distribution:
label
positive_review    8752
negative_review    8748
Name: count, dtype: int64
Tokenizing sentences...
100%|██████████████████████████████████████████████████████████████████████████████████████████| 17500/17500 [00:06<00:00, 2759.60it/s]
100%|████████████████████████████████████████████████████████████████████████████████████████████| 7500/7500 [00:02<00:00, 2749.70it/s]
Training Word2Vec on 17500 sentences.
Most similar to 'emperor': ('palpatine', 0.7171142101287842)
Vectorizing input data...
100%|███████████████████████████████████████████████████████████████████████████████████████████| 17500/17500 [00:21<00:00, 806.85it/s]
100%|█████████████████████████████████████████████████████████████████████████████████████████████| 7500/7500 [00:09<00:00, 772.16it/s]
Training Classifier...

========================================
MODEL ACCURACY: 84.61%
========================================

Detailed Report:
                 precision    recall  f1-score   support

negative_review       0.83      0.87      0.85      3752
positive_review       0.86      0.82      0.84      3748

       accuracy                           0.85      7500
      macro avg       0.85      0.85      0.85      7500
   weighted avg       0.85      0.85      0.85      7500

True Loyalists: 3260 | False Heretics (False Pos): 492
True Heretics:  3086 | Missed Heretics (False Neg): 662

========================================
LIVE VOX INTERCEPT ANALYSIS
========================================
[POSITIVE] : Fun trip to the movies. Cleves close to the book. Acting is good- especially given the source material.
[POSITIVE] : Action! Twisted ending but the best! Superb acting..just a sit on the edge of your seat movie
[POSITIVE] : I really enjoyed this movie! I have read all three books in the series and was very excited to see it come to life. I liked that a lot of the movie was accurate to the books, with a few changes to add shock value of course.
[ NEGATIVE ] : The Housemaid paints in very broad strokes...however, if you wait it out, it gets into a much more horror-adjacent, nasty phase which feels like a decent payoff for all the waiting around and second-guessing where it's all going.
[ NEGATIVE ] : The film stages inequality, but doesn't question it. The camera and the script reproduce the codes of the domestic thriller without dismantling its mechanisms.
[ NEGATIVE ] : The worst thing about The Housemaid is that it's violent at times, but cloying at others. We'll never know if Sweeney's performance is the way it is because of the Bridesmaids director's choices or the script
```

This one downloads 25K samples, isntead of using my custom data file.
