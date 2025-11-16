import io
from typing import Optional, Union
from fastapi import FastAPI, Request, HTTPException
from typing import Dict
import pickle
import json
import base64
from fastapi.middleware.cors import CORSMiddleware
import joblib
import nest_asyncio
import uvicorn
from pyngrok import ngrok
import nltk
from representation.services import RepresentationService
nltk.data.path.append('D:/ir/nltk/nltk_data')
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')
import re
import html
import contractions
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.corpus import wordnet
from nltk.stem import WordNetLemmatizer
from pydantic import BaseModel



app = FastAPI()
representationService = RepresentationService()

class Request(BaseModel):
    dataset_name: Optional[str] = None
    path: Optional[str] = None
    type: Optional[str] = None
    query: Optional[str] = None

def encode_to_base64(obj):
    buffer = io.BytesIO()
    joblib.dump(obj, buffer)
    return base64.b64encode(buffer.getvalue()).decode('utf-8')



#=========================== MIDDLEWARE TO ALLOW CORS ===============================#
#add a middleware to allow CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:8080"],  #allows all origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

#=========================== INITIALIZE IR SYSTEM AT FIRST ===============================#
@app.on_event("startup")
async def startup_event():
    try:
        #representationService.generate_vectorizer()
        representationService.generate_BERT_model()

        representationService.generate_TFIDF_matrix_dataset("dataset1")
        representationService.generate_TFIDF_matrix_dataset("dataset2")
        
        representationService.generate_embedding_BERT_vectors_dataset("dataset1")
        representationService.generate_embedding_BERT_vectors_dataset("dataset2")
        
        print("representation system has been initialized")
    except Exception as e:
        return {"error in initializing":str(e)}

#=========================== TRY API ===============================#
@app.get("/try")
async def tryFunc():
    try:
        return 'hi'
    except Exception as e:
        return {"error in try api":str(e)}



#===========================  API ===============================#
@app.post("/generate_TFIDF")
async def generate_TFIDF(request:Request):
    try:
        if request.type=="query":
            matrix=representationService.generate_TFIDF_matrix_query(request.query)
            return{"matrix":matrix}
        else:
            matrix=representationService.generate_TFIDF_matrix_dataset(request.dataset_name)
            return{}
    except Exception as e:
        return {"error in generate_TFIDF api":str(e)}


@app.post("/generate_embedding_BERT")
async def generate_embedding_BERT(request:Request):
    try:
        if request.type=="query":
            vectors=representationService.generate_embedding_BERT_vectors_query(request.query)
            return{"vectors":vectors}
        else:
            vectors=representationService.generate_embedding_BERT_vectors_dataset(request.dataset_name)
            return{}
    except Exception as e:
        return {"error in generate_embedding_BERT api":str(e)}


@app.post("/load_tfidf")
async def load_tfidf(req: Request):
    try:
        matrix = representationService.get_TFIDF_matrix(req.dataset_name)
        return {"tfidf_matrix": encode_to_base64(matrix)}
    except Exception as e:
        return {"error in load_tfidf api":str(e)}


@app.post("/load_bert_embedding")
async def load_bert_embedding(req: Request):
    try:
        vectors = representationService.get_BERT_vectors(req.dataset_name)
        return {"bert_embedding": encode_to_base64(vectors)}
    except Exception as e:
        return {"error in load_bert_embedding api":str(e)}


