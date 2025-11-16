import pymysql
from pymysql import Error
import os
from dotenv import load_dotenv



def receive_response(response):
    if response.status_code == 200:
        return response.json()
    else:
        print("Error:", response.text)
        return None



class DB:
    def __init__(self):
        load_dotenv()  # Load variables from .env
        
        self.config = {
            'host': os.getenv("DB_HOST"),
            'port': int(os.getenv("DB_PORT")),
            'user': os.getenv("DB_USER"),
            'password': os.getenv("DB_PASSWORD"),
            'database': os.getenv("DB_NAME"),
            'charset': os.getenv("DB_CHARSET"),
            'cursorclass': pymysql.cursors.Cursor
        }

    def get_connection(self):
        return pymysql.connect(**self.config)

    def do(self, query, values=None, fetch=False):
        conn = self.get_connection()
        cursor = conn.cursor()

        try:
            if values is not None:
                cursor.execute(query, values)
            else:
                cursor.execute(query)

            result = None
            if fetch:
                result = cursor.fetchall()

            conn.commit()
            return result

        except Error as e:
            print("SQL do Error:", e)
            return None

        finally:
            cursor.close()
            conn.close()

    def insert_document(self,table: str,doc_id: str,text: str = None,processed_text: str = None,tfidf_score: float = None,bert_score: float = None,hybrid_score: float = None):
        query = f"""
            INSERT INTO {table} 
            (doc_id, text, processed_text, tfidf_score, bert_score, hybrid_score)
            VALUES (%s, %s, %s, %s, %s, %s)
            ON DUPLICATE KEY UPDATE 
                tfidf_score = VALUES(tfidf_score),
                bert_score = VALUES(bert_score),
                hybrid_score = VALUES(hybrid_score);
        """
        values = (
            doc_id, text, processed_text,
            tfidf_score, bert_score, hybrid_score
        )
        self.do(query, values)
        return

    def drop_tables(self):
        self.do("DROP TABLE IF EXISTS dataset1;")
        self.do("DROP TABLE IF EXISTS dataset2;")
        self.do("DROP TABLE IF EXISTS queries1;")
        self.do("DROP TABLE IF EXISTS queries2;")
        return

    def create_tables(self):
        query1 = """
            CREATE TABLE IF NOT EXISTS dataset1 (
                doc_id VARCHAR(255) PRIMARY KEY,
                text TEXT,
                processed_text TEXT,
                tfidf_score FLOAT,
                bert_score FLOAT,
                hybrid_score FLOAT
            );
        """
        self.do(query1)
        query2 = """
            CREATE TABLE IF NOT EXISTS dataset2 (
                doc_id VARCHAR(255) PRIMARY KEY,
                text TEXT,
                processed_text TEXT,
                tfidf_score FLOAT,
                bert_score FLOAT,
                hybrid_score FLOAT
            );
        """
        self.do(query2)
        query3 = """
            CREATE TABLE queries1 (
                query_id VARCHAR(255) PRIMARY KEY,
                text TEXT,
                preprocessed TEXT
            );
        """
        self.do(query3)
        query4 = """
            CREATE TABLE queries2 (
                query_id VARCHAR(255) PRIMARY KEY,
                text TEXT,
                preprocessed TEXT
            );
        """
        self.do(query4)
        return

    def getAll(self, dataset_name: str):
        query = f"SELECT * FROM {dataset_name};"
        return self.do(query, fetch=True)
    
    def getAllUnprocessed(self, dataset_name: str):
        query = f"SELECT doc_id,text FROM {dataset_name};"
        return self.do(query, fetch=True)
    
    def getAllProcessed(self, dataset_name: str):
        query = f"SELECT doc_id,processed_text FROM {dataset_name};"
        return self.do(query, fetch=True)

    def update_processed_text(self, table: str, doc_id: str, processed_text: str):
        query = f"""
            UPDATE {table}
            SET processed_text = %s
            WHERE doc_id = %s;
        """
        values = (processed_text, doc_id)
        self.do(query, values)
        return
    
    def insert_query(self, table: str, query_id: str, text: str = None, processed: str = None):
        query = f"""
        INSERT INTO {table} (query_id, text, preprocessed)
        VALUES (%s, %s, %s)
        ON DUPLICATE KEY UPDATE 
            text = VALUES(text),
            preprocessed = VALUES(preprocessed);
        """
        values = (query_id, text, processed)
        self.do(query, values)
        return

    def update_query(self, table: str, query_id: str, processed: str):
        query = f"""
        UPDATE {table}
        SET preprocessed = %s
        WHERE query_id = %s;
        """
        values = (processed, query_id)
        self.do(query, values)
        return

    def getAllQueries(self, table: str):
        query = f"SELECT * FROM {table};"
        return self.do(query, fetch=True)


