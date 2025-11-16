from typing import Any, Optional
from fastapi import FastAPI
import joblib
from pydantic import BaseModel
import scipy.sparse
from storage.storage import Storage
from typing import Optional, Union
from fastapi import FastAPI, Request, HTTPException
from typing import Dict
import pickle
import json
import base64
from fastapi.middleware.cors import CORSMiddleware
import nest_asyncio
import uvicorn



app = FastAPI()
storage = Storage()

class Request(BaseModel):
    dataset_name: Optional[str] = None
    name: Optional[str] = None
    data: Optional[Any]= None
    path: Optional[str] = None
    type: Optional[str] = None
    query: Optional[str] = None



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
        print("storage system has been initialized")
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
@app.post("/save_joblib")
async def save_joblib(request:Request):
    try:
        storage.save_joblib(request.data,request.name)
        return {}
    except Exception as e:
        return {"error in save_joblib api":str(e)}


@app.post("/save_npz")
async def save_npz(request:Request):
    try:
        storage.save_npz(request.data,request.name)
        return {}
    except Exception as e:
        return {"error in save_npz api":str(e)}


@app.post("/get_joblib_from_file")
async def get_joblib_from_file(request:Request):
    try:
        res=storage.get_joblib_from_file(request.path)
        return{"res":res}
    except Exception as e:
        return {"error in get_joblib_from_file api":str(e)}


@app.post("/get_npz_from_file")
async def get_npz_from_file(request:Request):
    try:
        res=storage.get_npz_from_file(request.path)
        return{"res":res}
    except Exception as e:
        return {"error in get_npz_from_file api":str(e)}


