from typing import Optional, Union
from fastapi import FastAPI, Request, HTTPException
from typing import Dict
import pickle
import json
import base64
from fastapi.middleware.cors import CORSMiddleware
#import ir_datasets
import nest_asyncio
import uvicorn
from pyngrok import ngrok
import nltk
from representation.services import RepresentationService
nltk.data.path.append('D:/ir/nltk/nltk_data')
import re
import html
import contractions
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.corpus import wordnet
from nltk.stem import WordNetLemmatizer
from pydantic import BaseModel
from gateway.services import GatewayService



app = FastAPI()
gatewayService = GatewayService()
representationService=RepresentationService()

class Request(BaseModel):
    dataset_name: Optional[str] = None
    query: Optional[str] = None
    method: Optional[str] = None



#=========================== MIDDLEWARE TO ALLOW CORS ===============================#
#add a middleware to allow CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  #allows all origins
    allow_credentials=True,
    allow_methods=["*"],  
    allow_headers=["*"],  
)

#=========================== INITIALIZE IR SYSTEM AT FIRST ===============================#
@app.on_event("startup")
async def startup_event():
    try:
        curpos1=gatewayService.intialize_datasets('D:/ir/datasets/beir-version/corpus.jsonl',"dataset1")
        curpos2=gatewayService.intialize_datasets('D:/ir/datasets/quora/corpus.jsonl',"dataset2")
        
        gatewayService.intialize_queries('D:/ir/datasets/beir-version/queries.jsonl',"queries1")
        gatewayService.intialize_queries('D:/ir/datasets/quora/queries.jsonl',"queries2")

        gatewayService.load_vars1()
        gatewayService.load_vars2()

        print("gateway system has been initialized")
    except Exception as e:
        return {"error in initializing":str(e)}

#=========================== TRY API ===============================#
@app.post("/try")
async def tryFunc():
    try:
        print('hi')
    except Exception as e:
        return {"error in try api":str(e)}



#===========================  API ===============================#
@app.post("/query_handling")
async def query_handling(request:Request):
    try:
        res=gatewayService.query_handling(request.query,request.dataset_name,request.method)
        print('finish query handling request')
        return {'results':res}
    except Exception as e:
        return {"error in query_handling api":str(e)}


