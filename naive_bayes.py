import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import confusion_matrix
from sklearn.metrics import accuracy_score
from nltk.corpus import stopwords
import nltk
import spacy
import re
import time


def get_stopwords(lang="english"):
    try:

        return stopwords.words(lang)
    except LookupError:
        try:
            nltk.download("stopwords", quiet=True)
            return stopwords.words(lang)
        except:
            return []

def remove_stopwords(text):
    words = text.split()
    stop_words=get_stopwords("english")
    filtered = [w for w in words if w.lower() not in stop_words]
    return " ".join(filtered)

if __name__ == '__main__':
    start = time.perf_counter()
    df = pd.read_csv("car-reviews.csv")
    nlp = spacy.load("en_core_web_sm")

    # texts=df["Review"].tolist()
    labels=df["Sentiment"].tolist()
    # Preprocessing
    # Redundant formatting removal
    texts = []
    # stemming
    for text in df["Review"]:
        review = re.sub(r"[^\w\s]", "", remove_stopwords(text).lower())
        doc = nlp(review)
        stemmed = " ".join(token.lemma_ for token in doc)
        texts.append(stemmed)
    # print(texts[1])
    X_80_train, X_20_test, y_train_labels, y_test_labels = train_test_split(
        texts,
        labels,
        test_size=0.2, # this splits data 20%-80%
        random_state=42,
        stratify=labels #same proportion of classes in both splits. for ex: the proportion of Neg in test
                        # is the same as the proportion of neg in training
    )
    # python -m spacy download en_core_web_sm
    # Preprocessing
    # Redundant token removal
    # stop_words = get_stopwords("english")
    vectorizer = CountVectorizer()#stop_words=stop_words)
    #train the model:
    # 1- training text converted to numbers and stored in X_train_vec. y_train contains the correct labels:
    X_train_vec = vectorizer.fit_transform(X_80_train)
    # 2.a - Instantiate the model
    # what about words that only appear in one class of the training data reviews, but not the other?
    # alpha=1.0 is for Laplace smoothing
    model = MultinomialNB(alpha=5)
    # 2.b run the model to:
    #           1- Count Words Per Class
    #           2- Calculate Probabilities
    #           3- Calculate Class Probabilities
    model.fit(X_train_vec, y_train_labels)
    # end of training
    X_test_vec = vectorizer.transform(X_20_test)
    # 3 predict using the trained model
    y_pred = model.predict(X_test_vec)
    conf_mat = [['TN', 'FP'], ['FN', 'TP']]
    # print(model.feature_log_prob_)
    print(conf_mat)
    print(confusion_matrix(y_test_labels, y_pred,labels = ["Neg", "Pos"]))
    print(accuracy_score(y_test_labels, y_pred)*100)

    end = time.perf_counter()
    print(f"Processing time: {end - start:.4f} seconds")
    #the confusion matrix will take 3 arrays, y_test is the array to be predicted.
    # y_pred

    #Unseen words are silently ignored, and the code will not crash. Because CountVectorizer:
            # Uses fixed vocabulary
            # Ignores unknown tokens
            # Produces sparse vector
    # print(conf_mat)
    # print(confusion_matrix(y_test, y_pred,labels = ["Neg", "Pos"]))
    # print("act  ",labels)
    # print("pred ",y_pred.tolist())
    # print("-----")
    # ConfusionMatrixDisplay.from_predictions(labels, y_pred)
    # plt.show()
    # print(confusion_matrix(labels, y_pred.tolist()))
    # print(model.predict(test))


