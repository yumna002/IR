import data
import faiss
import joblib
import nltk
import numpy as np
import requests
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
from collections import defaultdict
from representation.services import RepresentationService
from database.db import DB
from scipy.sparse import load_npz
from storage.storage import Storage



def receive_response(response):
    if response.status_code == 200:
            return response.json()
    else:
        print("Error:", response.text)
        return None

representationService= RepresentationService()
db=DB()
storage=Storage()



class IndexingService:
    def __init__(self):
        pass

    def build_inverted_index_tfidf_custom_ids(self, dataset_name):
        vectorizer=representationService.get_vectorizer()

        doc_ids=db.getAllUnprocessed(dataset_name)
        doc_ids = {row[0]: row[1] for row in doc_ids}
        doc_ids = list(doc_ids.keys())
        
        tfidf_matrix=representationService.get_TFIDF_matrix(dataset_name)

        inverted_index = defaultdict(list)
        terms = vectorizer.get_feature_names_out()

        for term_idx, term in enumerate(terms):
            column = tfidf_matrix[:, term_idx]
            for row_idx in column.nonzero()[0]:
                score = column[row_idx, 0]
                real_doc_id = doc_ids[row_idx]
                inverted_index[term].append((real_doc_id, float(score)))
        
        storage.save_joblib(inverted_index,f"{dataset_name}_custom_inverted_index")
        return

    def print_inverted_index(self,inverted_index):
        for term, postings in list(inverted_index.items())[:5]:  #first 5 terms
            print(f"Term: {term}")
            for doc_id, score in postings:
                print(f"  Doc ID: {doc_id} → TF-IDF: {score:.4f}")
            print("-" * 40)
        return

    def get_candidate_vectors(self,tokens,inverted_index,doc_id_to_index,tfidf_matrix):
        candidate_doc_ids = set()

        for term in tokens:
            if term in inverted_index:
                postings = inverted_index[term]
                for doc_id, _ in postings:
                    candidate_doc_ids.add(doc_id)

        print(f"Found {len(candidate_doc_ids)} candidate documents")

        candidate_indices = [doc_id_to_index[doc_id] for doc_id in candidate_doc_ids]
        candidate_vectors = tfidf_matrix[candidate_indices, :]  #shape: (k × vocab)

        return {
            "candidate_vectors":candidate_vectors,
            "candidate_indices":candidate_indices
        }

    def get_inverted_index(self,dataset_name):
        return storage.get_joblib_from_file(f'C:\\Users\\USER\\Desktop\\IRpro\\irpro\\{dataset_name}_custom_inverted_index.joblib')    

    def build_vector_store(self, dataset_name):
        docs = db.getAllProcessed(dataset_name)
        docs = {row[0]: row[1] for row in docs}

        doc_ids = list(docs.keys())
        doc_texts = list(docs.values())

        #generate BERT embeddings
        doc_vectors = representationService.get_BERT_vectors(dataset_name)
        #doc_vectors = np.array(doc_vectors)

        #FAISS requires float32
        doc_vectors = np.array(doc_vectors).astype('float32')

        #build FAISS index
        dim = doc_vectors.shape[1]
        index = faiss.IndexFlatIP(dim)  #inner product (cosine if normalized)
        faiss.normalize_L2(doc_vectors)  #normalize for cosine similarity

        index.add(doc_vectors)
        
        #save index and doc IDs
        storage.save_index(index,dataset_name)
        return


