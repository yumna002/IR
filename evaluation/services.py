from ir_measures import *
from ir_measures import ScoredDoc, Qrel, calc_aggregate
from database.db import DB
from gateway.services import GatewayService



gatewayService = GatewayService()
gatewayService.load_vars1()
db = DB()



class EvaluationService:
    def __init__(self):
        self.qrels1 = None
        self.results1 = None
        self.qrels2 = None
        self.results2 = None

    def load_qrels(self, path, qrels_name):
        qrels = []
        with open(path, encoding="utf-8") as f:
            for line in f:
                query_id, doc_id, relevance = line.strip().split('\t')
                if doc_id == "corpus-id":
                    continue  #skip header line
                qrels.append(Qrel(query_id=query_id, doc_id=doc_id, relevance=int(relevance)))

        if qrels_name == "qrels1":
            self.qrels1 = qrels
        else:
            self.qrels2 = qrels

        print('First Qrel Sample:', qrels[0])
        return qrels

    def run_system_on_all_queries(self, queries_name, dataset_name):
        rows = db.getAllQueries(queries_name)
        queries = {row[0]: row[1] for row in rows if row[1] is not None}

        results = []

        for query_id, query_text in queries.items():
            try:
                ranked_docs = gatewayService.query_handling(query_text, dataset_name)

                for doc in ranked_docs:
                    results.append(
                        ScoredDoc(
                            query_id=query_id,
                            doc_id=doc["doc_id"],
                            score=doc["score"]
                        )
                    )

            except Exception as e:
                print(f"Error on query {query_id}: {e}")

        if dataset_name == "dataset1":
            self.results1 = results
        else:
            self.results2 = results

        print(f"Total scored results: {len(results)}")
        print("Sample result:", results[0])
        return results

    def get_scores(self, queries_name):
        if queries_name == "queries1":
            qrels = self.qrels1
            results = self.results1
        else:
            qrels = self.qrels2
            results = self.results2

        print("Evaluating with ir_measures...")
        measures = [AP, R@10, P@10, RR, NDCG@10]

        scores = calc_aggregate(measures, qrels, results)

        print("\nEvaluation Scores:")
        for metric, value in scores.items():
            print(f"{metric}: {value:.4f}")

        return scores


