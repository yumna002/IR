import io
from typing import Union
from fastapi import FastAPI, Request, HTTPException
from typing import Dict
import pickle
import json
import base64
from fastapi.middleware.cors import CORSMiddleware
import joblib
import nest_asyncio
import requests
from sklearn.metrics.pairwise import cosine_similarity
import uvicorn
from pyngrok import ngrok
from database.db import DB
from indexing.services import IndexingService
from preprocessing.services import PreprocessingService
from representation.services import RepresentationService
from matchingRanking.services import MatchingRankingService
from shared.url import url
from scipy.sparse import vstack
import numpy as np
from sentence_transformers import SentenceTransformer
from scipy.sparse import load_npz



def receive_response(response):
    if response.status_code == 200:
            return response.json()
    else:
        print("Error:", response.text)
        return None

def decode_from_base64(data):
    binary_data = base64.b64decode(data)
    return joblib.load(io.BytesIO(binary_data))
    
indexingService=IndexingService()
db=DB()
preprocessingService=PreprocessingService()
representationService=RepresentationService()
matchingRankingService=MatchingRankingService()



class GatewayService:
    def __init__(self):
        self.bert_model =representationService.get_BERT_model()
        self.vectorizer=representationService.get_vectorizer()

        self.corpus=None
        self.tfidf_matrix=None
        self.bert_embedding=None
        self.inverted_index=None
        self.doc_ids=None
        self.index_to_doc_id=None
        self.doc_id_to_index=None
        
        self.corpus1=None
        self.tfidf_matrix1=None
        self.bert_embedding1=None
        self.inverted_index1=None
        self.doc_ids1=None
        self.index_to_doc_id1=None
        self.doc_id_to_index1=None

        self.corpus2=None
        self.tfidf_matrix2=None
        self.bert_embedding2=None
        self.inverted_index2=None
        self.doc_ids2=None
        self.index_to_doc_id2=None
        self.doc_id_to_index2=None
        pass

    def intialize_datasets(self,path:str,dataset_name:str):
        corpus = {}

        with open(path, 'r', encoding='utf-8') as f:
            for line in f:
                doc = json.loads(line)
                corpus[doc['_id']] = doc['text']
                db.insert_document(dataset_name,doc['_id'],doc['text'])
        
        preprocessingService.tokenizing_with_datasetName(dataset_name)
        return corpus
    
    def intialize_queries(self,path:str,queries_name:str):
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                obj = json.loads(line)
                query_id = obj["_id"]
                text = obj["text"]
                db.insert_query(queries_name,query_id,text)       

                preprocessed_query=self.query_preprocessing(text)
                preprocessed_query=preprocessed_query["query_cleaned"]
                db.update_query(queries_name,query_id,preprocessed_query)
        return 

    def load_vars1(self):
        dataset_name="dataset1"
        res = {
            "corpus": None,
            "tfidf_matrix": None,
            "bert_embedding": None,
            "inverted_index": None,
            "doc_ids": None,
            "index_to_doc_id": None,
            "doc_id_to_index": None
        }

        response = receive_response(requests.post(url['db']+"getAllUnprocessed",json={"dataset_name": dataset_name}))
        corpus=response.get("dataset")
        #corpus=db.getAllUnprocessed(dataset_name)
        #corpus = {row[0]: row[1] for row in corpus}
        self.corpus1=corpus
        res["corpus"]=corpus
        
        response = receive_response(requests.post(url['representation']+"load_tfidf", json={"dataset_name": dataset_name}))
        matrix = decode_from_base64(response["tfidf_matrix"])
        print('matrix')
        print(matrix)
        #matrix=representationService.get_TFIDF_matrix(dataset_name)
        self.tfidf_matrix1=matrix
        res["tfidf_matrix"]=matrix

        response = receive_response(requests.post(url['representation']+"load_bert_embedding", json={"dataset_name": dataset_name}))
        bert_embedding = decode_from_base64(response["bert_embedding"])
        #bert_embedding=representationService.get_BERT_vectors(dataset_name)
        self.bert_embedding1=bert_embedding
        res["bert_embedding"]=bert_embedding

        response = receive_response(requests.post(url['indexing']+"load_inverted_index", json={"dataset_name": dataset_name}))
        index = decode_from_base64(response["inverted_index"])
        #index=indexingService.get_inverted_index(dataset_name)
        self.inverted_index1=index
        res["inverted_index"]=index

        response = receive_response(requests.post(url['db']+"getAllUnprocessed",json={"dataset_name": dataset_name}))
        doc_ids=response.get("dataset")
        #doc_ids=db.getAllUnprocessed(dataset_name)
        #doc_ids = {row[0]: row[1] for row in doc_ids}
        doc_ids = list(doc_ids.keys())
        self.doc_ids1=doc_ids
        res["doc_ids"]=doc_ids

        res["index_to_doc_id"] = {i: res["doc_ids"][i] for i in range(len(res["doc_ids"]))}
        self.index_to_doc_id1=res["index_to_doc_id"]

        res["doc_id_to_index"] = {doc_id: idx for idx, doc_id in enumerate(res["doc_ids"])}
        self.doc_id_to_index1=res["doc_id_to_index"]

        return res
    
    def load_vars2(self):
        dataset_name="dataset2"
        res = {
            "corpus": None,
            "tfidf_matrix": None,
            "bert_embedding": None,
            "inverted_index": None,
            "doc_ids": None,
            "index_to_doc_id": None,
            "doc_id_to_index": None
        }

        corpus=db.getAllUnprocessed(dataset_name)
        corpus = {row[0]: row[1] for row in corpus}
        self.corpus2=corpus
        
        matrix=representationService.get_TFIDF_matrix(dataset_name)
        self.tfidf_matrix2=matrix
        
        bert_embedding=representationService.get_BERT_vectors(dataset_name)
        self.bert_embedding2=bert_embedding

        index=indexingService.get_inverted_index(dataset_name)
        self.inverted_index2=index
        
        doc_ids=db.getAllUnprocessed(dataset_name)
        doc_ids = {row[0]: row[1] for row in doc_ids}
        doc_ids = list(doc_ids.keys())
        self.doc_ids2=doc_ids
        
        res["index_to_doc_id"] = {i: res["doc_ids"][i] for i in range(len(res["doc_ids"]))}
        self.index_to_doc_id2=res["index_to_doc_id"]
        
        res["doc_id_to_index"] = {doc_id: idx for idx, doc_id in enumerate(res["doc_ids"])}
        self.doc_id_to_index2=res["doc_id_to_index"]
        
        return res
    
    def init_vars(self,dataset_name):
        if dataset_name == "dataset1":
            self.corpus=self.corpus1
            self.tfidf_matrix=self.tfidf_matrix1
            self.bert_embedding=self.bert_embedding1
            self.inverted_index=self.inverted_index1
            self.doc_ids=self.doc_ids1
            self.index_to_doc_id=self.index_to_doc_id1
            self.doc_id_to_index=self.doc_id_to_index1
        else:
            self.corpus=self.corpus2
            self.tfidf_matrix=self.tfidf_matrix2
            self.bert_embedding=self.bert_embedding2
            self.inverted_index=self.inverted_index2
            self.doc_ids=self.doc_ids2
            self.index_to_doc_id=self.index_to_doc_id2
            self.doc_id_to_index=self.doc_id_to_index2

    def query_handling(self,query:str, dataset_name:str, method:str):
        self.init_vars(dataset_name)

        res=self.query_preprocessing(query)
        query_cleaned=res["query_cleaned"]
        tokens=res["tokens"]

        res = self.query_presentation(query,query_cleaned)
        query_matrix=res['query_matrix']
        query_vector_bert=res['query_vector_bert']

        response_data=[]

        if method == "vector_store":
            top_docs = matchingRankingService.get_top_docs_vector_store(query_vector_bert, dataset_name)
            for doc in top_docs:
                doc["content"] = self.corpus[doc["doc_id"]]
            response_data=top_docs
        else:
            res=indexingService.get_candidate_vectors(tokens,self.inverted_index,self.doc_id_to_index,self.tfidf_matrix)
            candidate_vectors=res['candidate_vectors']
            candidate_indices=res['candidate_indices']

            if candidate_vectors.shape[0] == 0:
                print("No candidate documents found, returning empty results")
                return []

            tfidf_scores = matchingRankingService.get_TFIDF_score(query_matrix, candidate_vectors)

            bert_scores = matchingRankingService.get_BERT_score(query_vector_bert,self.bert_embedding[np.array(candidate_indices, dtype=int)])        

            hybrid_scores= matchingRankingService.get_hybrid_parallel_score(tfidf_scores,bert_scores)

            response_data=matchingRankingService.get_top_docs(hybrid_scores,candidate_indices,self.index_to_doc_id,self.corpus)        
            
        return response_data

    def query_preprocessing(self,query:str):     
        tokens = preprocessingService.preprocess_text(query)        
        query_cleaned = " ".join(tokens)
        return {
            "query_cleaned":query_cleaned,
            "tokens":tokens
        }

    def query_presentation(self,query:str,query_cleaned:str):
        query_matrix = self.vectorizer.transform([query])  #shape: (1 × vocab)
        query_vector_bert = self.bert_model.encode([query_cleaned])
        return {
            "query_matrix":query_matrix,
            "query_vector_bert":query_vector_bert
        }


