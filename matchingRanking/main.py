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
from matchingRanking.services import MatchingRankingService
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
matchingRankingService = MatchingRankingService()

class Request(BaseModel):
    dataset_name: Optional[str] = None
    tfidf_score: Optional[float] = None
    bert_score: Optional[float] = None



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
        print("matchingRanking system has been initialized")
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
@app.post("/get_TFIDF_score")
async def get_TFIDF_score(request:Request):
    try:
        score=matchingRankingService.get_TFIDF_score(request.docs,request.query)
        return{"score":score}
    except Exception as e:
        return {"error in get_TFIDF_score api":str(e)}


@app.post("/get_BERT_score")
async def get_BERT_score(request:Request):
    try:
        score=matchingRankingService.get_BERT_score(request.docs,request.query)
        return{"score":score}
    except Exception as e:
        return {"error in get_BERT_score api":str(e)}


@app.get("/get_hybrid_score")
async def get_hybrid_score(request:Request):
    try:
        score=matchingRankingService.get_hybrid_parallel_score(request.tfidf_score,request.bert_score)
        return {"score":score}
    except Exception as e:
        return {"error in get_hybrid_score api":str(e)}


