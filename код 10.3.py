import re
import string
import numpy as np
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from nltk.tokenize import TweetTokenizer

_stemmer = PorterStemmer()
_stopwords = set(stopwords.words('english'))
_tokenizer = TweetTokenizer(preserve_case=False, strip_handles=True, reduce_len=True)


def process_tweet(text):
    """Токенізація, видалення стоп-слів і пунктуації, стемінг.
    Вхід: рядок. Вихід: список основ слів."""
    text = re.sub(r'\$\w*', '', text)
    text = re.sub(r'^RT[\s]+', '', text)
    text = re.sub(r'https?://[^\s\n\r]+', '', text)
    text = re.sub(r'#', '', text)
    tokens = _tokenizer.tokenize(text)
    clean = []
    for word in tokens:
        if word not in _stopwords and word not in string.punctuation:
            clean.append(_stemmer.stem(word))
    return clean


def build_freqs(texts, ys):
    """Словник (слово, мітка класу) -> кількість входжень."""
    yslist = np.squeeze(ys).tolist()
    freqs = {}
    for y, text in zip(yslist, texts):
        for word in process_tweet(text):
            pair = (word, y)
            freqs[pair] = freqs.get(pair, 0) + 1
    return freqs
