from typing import Optional, Union
from fastapi import FastAPI, Request, HTTPException
from typing import Dict
import pickle
import json
import base64
from fastapi.middleware.cors import CORSMiddleware
import nest_asyncio
import uvicorn
from pyngrok import ngrok
import nltk
from preprocessing.services import PreprocessingService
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
preprocessingService = PreprocessingService()

class Request(BaseModel):
    dataset_name: Optional[str] = None
    text: Optional[str] = None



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
        print("preprocessing system has been initialized")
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
@app.get("/getTokenizer")
async def getTokenizer():
    try:
        tokenizer=preprocessingService.preprocess_text
        return { "tokenizer":tokenizer }
    except Exception as e:
        return {"error in gettokenizer api":str(e)}


@app.post("/preprocessDataset")
async def preprocessDataset(request:Request):
    try:
        preprocessed_documents=preprocessingService.tokenizing_with_datasetName(request.dataset_name)
        return { "preprocessed_documents":preprocessed_documents }
    except Exception as e:
        return {"error in preprocessDataset api":str(e)}


@app.post("/preprocessText")
async def preprocessText(request:Request):
    try:
        processed_text=preprocessingService.preprocess_text(request.text)
        return { "processed_text":processed_text }
    except Exception as e:
        return {"error in preprocessText api":str(e)}


