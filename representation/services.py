import joblib
import nltk
from scipy.sparse import save_npz
from database.db import DB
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
from sklearn.feature_extraction.text import TfidfVectorizer
from sentence_transformers import SentenceTransformer
from torch import cosine_similarity
import requests
from shared.url import url
import numpy as np
from preprocessing.services import PreprocessingService
from storage.storage import Storage



preprocessingService = PreprocessingService()

def receive_response(response):
    if response.status_code == 200:
            return response.json()
    else:
        print("Error:", response.text)
        return None
    
storage=Storage()
db=DB()



class RepresentationService:
    def __init__(self):
        self.vectorizer=None
        self.bert_model=None
        pass

    def generate_vectorizer(self):
        tokenizer=preprocessingService.preprocess_text
        vectorizer = TfidfVectorizer(
            tokenizer=tokenizer,
            lowercase=False,
            preprocessor=None,
            token_pattern=None
        )
        storage.save_joblib(vectorizer,"vectorizer")
        self.vectorizer=vectorizer
        return

    def generate_BERT_model(self):
        model = SentenceTransformer('all-MiniLM-L6-v2')
        self.bert_model=model
        return

    def generate_TFIDF_matrix_dataset(self,dataset_name): #TF-IDF + Vector Space Model (VSM)
        vectorizer=self.get_vectorizer()

        dataset=db.getAllUnprocessed(dataset_name)
        dataset = {row[0]: row[1] for row in dataset}  
        dataset = list(dataset.values())

        tfidf_matrix = vectorizer.fit_transform(dataset)

        storage.save_npz(tfidf_matrix,f"{dataset_name}_tfidf_matrix")
        return

    def generate_embedding_BERT_vectors_dataset(self,dataset_name): #Embedding-Based (BERT)
        preprocessed_texts = db.getAllProcessed(dataset_name)
        preprocessed_texts = {row[0]: row[1] for row in preprocessed_texts}
        preprocessed_texts = list(preprocessed_texts.values())

        model = self.bert_model
        doc_vectors = model.encode(preprocessed_texts, show_progress_bar=True)

        storage.save_joblib(doc_vectors,f"{dataset_name}_bert_embeddings")
        return

    def generate_TFIDF_matrix_query(self,query): 
        vectorizer=self.get_vectorizer()
        query_matrix = vectorizer.transform([query])  #shape: (1 × vocab)

        return query_matrix

    def generate_embedding_BERT_vectors_query(self,preprocessed_query): 
        bert_model = self.bert_model
        query_vector_bert = bert_model.encode([preprocessed_query])

        return query_vector_bert

    def print_matrix(self,tfidf_matrix): 
        print("TF-IDF matrix created successfully")
        print("Shape:", tfidf_matrix.shape)  #(num_docs,num_terms)
        dense_matrix = tfidf_matrix.toarray()
        print(dense_matrix)
        return

    def print_BERT(self,doc_vectors):
        print(f"Number of documents encoded: {len(doc_vectors)}")
        print(f"Shape of first vector: {doc_vectors[0].shape}")
        print("First document vector (truncated):")
        print(doc_vectors[0][:10])  #print only first 10 numbers
        return

    def get_vectorizer(self):
        return storage.get_joblib_from_file('C:\\Users\\USER\\Desktop\\IRpro\\irpro\\vectorizer.joblib')    
    
    def get_BERT_model(self):
        return SentenceTransformer('all-MiniLM-L6-v2')
    
    def get_TFIDF_matrix(self,dataset_name):
        return storage.get_npz_from_file(f'C:\\Users\\USER\\Desktop\\IRpro\\irpro\\{dataset_name}_tfidf_matrix.npz')    

    def get_BERT_vectors(self,dataset_name):
        return storage.get_joblib_from_file(f'C:\\Users\\USER\\Desktop\\IRpro\\irpro\\{dataset_name}_bert_embeddings.joblib')    


