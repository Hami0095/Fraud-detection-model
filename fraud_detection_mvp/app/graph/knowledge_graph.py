from neo4j import GraphDatabase


class KnowledgeGraph:
    def __init__(self, uri="bolt://localhost:7687", user="neo4j", pwd="password"):
        self.driver = GraphDatabase.driver(uri, auth=(user, pwd))

    def create_transaction(self, tx_id, sender, receiver, amount):
        with self.driver.session() as session:
            session.run("""
                MERGE (s:Account {id: $sender})
                MERGE (r:Account {id: $receiver})
                CREATE (t:Transaction {id: $tx_id, amount: $amount})
                MERGE (s)-[:SENT]->(t)
                MERGE (t)-[:RECEIVED_BY]->(r)
            """, tx_id=tx_id, sender=sender, receiver=receiver, amount=amount)
