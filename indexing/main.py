import io
from typing import Any, Optional, Union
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
from indexing.services import IndexingService
nltk.data.path.append('D:/ir/nltk/nltk_data')
import re
import html
import contractions
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.corpus import wordnet
from nltk.stem import WordNetLemmatizer
from pydantic import BaseModel



app = FastAPI()
indexingService = IndexingService()

class Request(BaseModel):
    dataset_name: Optional[str] = None
    text: Optional[str] = None
    tokens: Optional[Any] = None
    inverted_index: Optional[Any] = None
    doc_id_to_index: Optional[Any] = None
    tfidf_matrix: Optional[Any] = None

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
        indexingService.build_inverted_index_tfidf_custom_ids("dataset1")
        indexingService.build_inverted_index_tfidf_custom_ids("dataset2")
        
        indexingService.build_vector_store("dataset1")
        indexingService.build_vector_store("dataset2")

        print("indexing system has been initialized")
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
@app.post("/load_inverted_index")
async def load_inverted_index(req: Request):
    try:
        index = indexingService.get_inverted_index(req.dataset_name)
        return {"inverted_index": encode_to_base64(index)}
    except Exception as e:
        return {"error in load_inverted_index api":str(e)}
    
    