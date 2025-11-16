import faiss
import joblib
import scipy.sparse
import numpy as np
from scipy.sparse import load_npz



def receive_response(response):
    if response.status_code == 200:
            return response.json()
    else:
        print("Error:", response.text)
        return None



class Storage:
    def __init__(self):
        pass

    def save_joblib(self,data,name):
        joblib.dump(data, f"{name}.joblib")
        return
    
    def save_npz(self,data,name):
        scipy.sparse.save_npz(f"{name}.npz", data)
        return

    def get_joblib_from_file(self,path):
        res = joblib.load(path)
        return res

    def get_npz_from_file(self,path):
        res = load_npz(path)
        return res

    def save_index(self, index, dataset_name):
        faiss.write_index(index, f"{dataset_name}_faiss.index")
        return
    
    def get_index(self, dataset_name):
        return faiss.read_index(f"{dataset_name}_faiss.index")


