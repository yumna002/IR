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
from evaluation.services import EvaluationService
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
evaluationService = EvaluationService()

class Request(BaseModel):
    dataset_name: Optional[str] = None
    queries_name: Optional[str] = None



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
        evaluationService.load_qrels(r'D:\ir\datasets\beir-version\qrels\test.tsv',"qrels1")
        evaluationService.load_qrels(r'D:\ir\datasets\quora\qrels\test.tsv',"qrels2")

        results1=evaluationService.run_system_on_all_queries("queries1","dataset1")
        results2=evaluationService.run_system_on_all_queries("queries2","dataset2")

        print("evaluation system has been initialized")
    except Exception as e:
        return {"error in initializing":str(e)}

#=========================== TRY API ===============================#
@app.post("/try")
async def tryFunc(request:Request):
    try:
        print('hi')
    except Exception as e:
        return {"error in try api":str(e)}



#===========================  API ===============================#
@app.post("/get_evaluation_score")
async def get_evaluation_score(request:Request):
    try:
        res=evaluationService.get_scores(request.queries_name)
        print('finish map score')
        return {'result':res}
    except Exception as e:
        return {"error in get_evaluation_score api":str(e)}


