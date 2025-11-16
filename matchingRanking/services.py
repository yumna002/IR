from typing import Union
import faiss
from fastapi import FastAPI, Request, HTTPException
from typing import Dict
import pickle
import json
import base64
from fastapi.middleware.cors import CORSMiddleware
import nest_asyncio
from sklearn.metrics.pairwise import cosine_similarity
import uvicorn
from pyngrok import ngrok
import joblib
from scipy.sparse import save_npz
import re
import html
import contractions
import requests
from database.db import DB
from shared.url import url
import numpy as np
from storage.storage import Storage



def receive_response(response):
    if response.status_code == 200:
            return response.json()
    else:
        print("Error:", response.text)
        return None
    
storage=Storage()
db=DB()



class MatchingRankingService:
    def __init__(self):
        pass

    def get_TFIDF_score(self,query_vector,docs_vectors): #tfidf_score = cosine similarity between query_tfidf and doc_tfidf
        tfidf_score = cosine_similarity(query_vector, docs_vectors)[0]
        return tfidf_score

    def get_BERT_score(self,query_vector,candidate_vectors): #bert_score = cosine similarity between query_bert and doc_bert
        bert_score = cosine_similarity(query_vector, candidate_vectors)[0]
        return bert_score

    def get_hybrid_parallel_score(self,tfidf_score,bert_score): #fusion Methods
        alpha=0.6 #60% TF-IDF, 40% BERT (tune this)
        hybrid_scores = alpha * tfidf_score + (1 - alpha) * bert_score
        return hybrid_scores

    def get_top_docs(self,hybrid_scores,candidate_indices,index_to_doc_id,corpus):
        top_k = 10

        top_indices = np.argsort(-hybrid_scores)[:top_k]
        top_doc_ids = [index_to_doc_id[candidate_indices[i]] for i in top_indices]

        #top_contents = [corpus[doc_id] for doc_id in top_doc_ids]
        print(f"\nTop {len(top_doc_ids)} Search Results for Query:\n")

        top_docs = []

        for idx, doc_id in enumerate(top_doc_ids):
            top_docs.append({
                "rank": idx + 1,
                "doc_id": doc_id,
                "score": float(hybrid_scores[top_indices[idx]]),
                "content": corpus[doc_id]  
            })
        
        return top_docs
    
    def get_top_docs_vector_store(self, query_vec, dataset_name):
        top_k=10
        index = storage.get_index(dataset_name)
        
        docs = db.getAllProcessed(dataset_name)
        docs = {row[0]: row[1] for row in docs}
        doc_ids = list(docs.keys())

        query_vec = np.array(query_vec)
        query_vec = np.array(query_vec).astype('float32')
        
        faiss.normalize_L2(query_vec)
        D, I = index.search(query_vec, top_k)

        results = []
        for rank, idx in enumerate(I[0]):
            results.append({
                "rank": rank + 1,
                "doc_id": doc_ids[idx],
                "score": float(D[0][rank])
            })

        return results


