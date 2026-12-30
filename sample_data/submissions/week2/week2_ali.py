from sklearn.feature_extraction.text import CountVectorizer
from transformers import pipeline
docs = ["text words document", "word counts"]
X = CountVectorizer().fit_transform(docs)
