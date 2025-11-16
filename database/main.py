from typing import Optional
from fastapi import FastAPI
from pydantic import BaseModel
from database.db import DB
from fastapi.middleware.cors import CORSMiddleware



app = FastAPI()
db= DB()

class Request(BaseModel):
    dataset_name: Optional[str] = None
    table: Optional[str] = None
    doc_id: Optional[str] = None
    unprocessed_doc: Optional[str] = None
    processed_text: Optional[str] = None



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
        #db.drop_tables()
        #db.create_tables()

        print("DB system has been initialized")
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
@app.post("/getDataset") #this return key,value pair (_id,text) #this is the same as getAllUnprocessed
async def getDataset(request:Request):
    try:
        #res=db.getAll(request.dataset_name)
        res=db.getAllUnprocessed(request.dataset_name)
        res = {row[0]: row[1] for row in res}
        return {"dataset": res}
    except Exception as e:
        return {"error in getDataset api":str(e)}
    

@app.post("/getAllUnprocessed")
async def getAllUnprocessed(request:Request):
    try:
        res=db.getAllUnprocessed(request.dataset_name)
        res = {row[0]: row[1] for row in res}
        #res = list(res.values())
        return {"res": res}
    except Exception as e:
        return {"error in getAllUnprocessed api":str(e)}


@app.post("/getAllProcessed")
async def getAllProcessed(request:Request):
    try:
        res=db.getAllProcessed(request.dataset_name)
        res = {row[0]: row[1] for row in res}
        #res = list(res.values())
        return {"res": res}
    except Exception as e:
        return {"error in getAllProcessed api":str(e)}


@app.post("/insertDocument")
async def insertDocument(request:Request):
    try:
        res=db.insert_document(request.table,request.doc_id,request.unprocessed_doc)
        return {}
    except Exception as e:
        return {"error in insertDocument api":str(e)}


@app.post("/updateDocument")
async def updateDocument(request:Request):
    try:
        res=db.update_processed_text(request.table,request.doc_id,request.processed_text)
        return {}
    except Exception as e:
        return {"error in updateDocument api":str(e)}


@app.post("/get_doc_ids")
async def get_doc_ids(request:Request):
    try:
        doc_ids=db.getAllUnprocessed(request.dataset_name)
        doc_ids = {row[0]: row[1] for row in doc_ids}
        doc_ids = list(doc_ids.keys())
        return {"doc_ids": doc_ids}
    except Exception as e:
        return {"error in get_doc_ids api":str(e)}


