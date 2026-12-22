import re, string
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

for pkg in ["punkt", "punkt_tab", "stopwords", "wordnet"]:
    nltk.download(pkg, quiet=True)

STOP = set(stopwords.words("english"))
LEMMA = WordNetLemmatizer()

def steps(text):
    """Har preprocessing step ka output wapas karta hai."""
    lower = text.lower()
    regex = re.sub(r"http\S+|www\.\S+|\S+@\S+|<.*?>|\d+", " ", lower)
    no_punct = regex.translate(str.maketrans(string.punctuation, " " * len(string.punctuation)))
    tokens = word_tokenize(no_punct)
    no_stop = [t for t in tokens if t not in STOP and len(t) > 1]
    lemmas = [LEMMA.lemmatize(t) for t in no_stop]
    return {"Lowercase": lower, "Regex cleaning": regex, "Punctuation removal": no_punct,
            "Tokenization": tokens, "Stop-word removal": no_stop, "Lemmatization": lemmas}

def clean(text):
    return " ".join(steps(text)["Lemmatization"])
