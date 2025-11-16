import data
import nltk
import requests
from database.db import DB
from shared.url import url
nltk.data.path.append('D:/ir/nltk/nltk_data')
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('averaged_perceptron_tagger')
import re
import html
import contractions
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.corpus import wordnet
from nltk.stem import WordNetLemmatizer
#import spacy
#spacy_nlp = spacy.load("en_core_web_sm")#must delete



def receive_response(response):
    if response.status_code == 200:
            return response.json()
    else:
        print("Error:", response.text)
        return None

db=DB()



class PreprocessingService:
    def __init__(self):
        #self.spacy_nlp = spacy.load("en_core_web_sm")#must open
        #self.lemmatizer = WordNetLemmatizer()#must open
        pass

    def tokenizing_with_datasetName(self,dataset_name: str) -> list: 
        corpus=db.getAllUnprocessed(dataset_name)
        corpus={row[0]: row[1] for row in corpus}
        return self.preprocess_dataset(corpus,dataset_name)

    def preprocess_dataset(self,corpus,dataset_name: str):
        preprocessed_documents = []

        for _id, text in corpus.items():
            tokens = self.preprocess_text(text)
            preprocessed_text = ' '.join(tokens)  #convert list of tokens to string
            preprocessed_documents.append(preprocessed_text)
            db.update_processed_text(dataset_name,_id,preprocessed_text)

        return preprocessed_documents

    def preprocess_text(self,text: str) -> list: #try removing stopwords, stemming
        text = self.text_normalization(text)
        tokens = self.text_tokenization(text)
        tokens = self.text_lemmatization(tokens) 
        tokens = self.text_stopword_removal(tokens)
        return tokens

    def text_normalization(self,text: str) -> str:
        text = text.lower() #lowercase
        text = contractions.fix(text) #expand contractions (e.g., "don't" → "do not")
        text = re.sub(r'[^a-z0-9\s]', ' ', text) #remove special characters (keep letters, digits, spaces)
        text = re.sub(r'\s+', ' ', text).strip() #collapse multiple spaces
        return text

    def text_tokenization(self,text: str) -> list:
        text = word_tokenize(text)
        return text

    def text_stopword_removal(self,tokens: list) -> list:
        #load the English stopword list
        stop_words = set(stopwords.words('english')).union({'example', 'use', 'etc'})
        return [token for token in tokens if token.lower() not in stop_words]

    def text_lemmatization(self,tokens: list) -> list: #stemming/lemmatization
        lemmatizer = WordNetLemmatizer()
        pos_tags = nltk.pos_tag(tokens)
        lemmatized_tokens = [
            lemmatizer.lemmatize(token, self.get_wordnet_pos(pos))
            for token, pos in pos_tags
        ]
        return lemmatized_tokens

    def get_wordnet_pos(self,treebank_tag):
        #helper to map POS tags from nltk.pos_tag to wordnet POS
        if treebank_tag.startswith('J'):
            return wordnet.ADJ
        elif treebank_tag.startswith('V'):
            return wordnet.VERB
        elif treebank_tag.startswith('N'):
            return wordnet.NOUN
        elif treebank_tag.startswith('R'):
            return wordnet.ADV
        else:
            return wordnet.NOUN  #default to noun if unknown

    def print_doc(self,doc_id: int, processed_doc: str):
        print(f"\nDocument ID: {doc_id}")
        print("processed_doc: ", processed_doc)
        return


