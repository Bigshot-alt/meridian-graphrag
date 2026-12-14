"""The Cypher queries printed in Chapter 3, with the rows they must return.

The book's text is generated from this file, and test_graph.py runs every
query against the loaded graph, so the printed results cannot drift.
"""

QUERIES = {
    "1": {
        "cypher": """
MATCH (:Service {service_id: 'S08'})-[:DEPENDS_ON]->(d:Service)
RETURN d.service_id AS id, d.name AS service
ORDER BY id
""",
        "columns": ["id", "service"],
        "rows": [["S07", "Notification Service"], ["S09", "Inventory API"]],
    },
    "2": {
        "cypher": """
MATCH (s:Service)-[:DEPENDS_ON]->(:Service {service_id: 'S04'})
RETURN s.service_id AS id, s.name AS service
ORDER BY id
""",
        "columns": ["id", "service"],
        "rows": [["S02", "Customer Portal"], ["S11", "Reporting Service"]],
    },
    "3": {
        "cypher": """
MATCH (s:Service)-[:OWNED_BY]->(t:Team)
WHERE s.service_id IN ['S05', 'S06']
MATCH (p:Person {person_id: s.owner_id})
RETURN s.name AS service, t.name AS team, p.name AS owner
ORDER BY service
""",
        "columns": ["service", "team", "owner"],
        "rows": [
            ["Billing Service", "Finance Systems", "Priya Nair"],
            ["Payment Service", "Finance Systems", "Priya Nair"],
        ],
    },
    "4": {
        "cypher": """
MATCH (s:Service)-[:DEPENDS_ON]->{1,4}(:Service {service_id: 'S09'})
RETURN DISTINCT s.service_id AS id, s.name AS service
ORDER BY id
""",
        "columns": ["id", "service"],
        "rows": [
            ["S01", "API Gateway"], ["S02", "Customer Portal"],
            ["S04", "Order Service"], ["S08", "Dispatch Service"],
            ["S11", "Reporting Service"], ["S12", "Admin Console"],
        ],
    },
    "5": {
        "cypher": """
MATCH p = SHORTEST 1
  (:Service {service_id: 'S12'})-[:DEPENDS_ON]->+(:Service {service_id: 'S09'})
RETURN [n IN nodes(p) | n.service_id] AS path, length(p) AS hops
""",
        "columns": ["path", "hops"],
        "rows": [[["S12", "S11", "S04", "S08", "S09"], 4]],
    },
    "6": {
        "cypher": """
MATCH (:Incident {incident_id: 'IN01'})-[:INVOLVED_CUSTOMER]->(c:Customer)
RETURN c.customer_id AS id, c.name AS customer, c.sla_tier AS tier
ORDER BY id
""",
        "columns": ["id", "customer", "tier"],
        "rows": [
            ["C01", "Northstar Retail", "Platinum"],
            ["C02", "BluePeak Logistics", "Gold"],
            ["C03", "Cedar Analytics", "Silver"],
        ],
    },
    "7": {
        "cypher": """
MATCH (d:Document {type: 'Runbook', status: 'Current'})
      -[:DESCRIBES]->(:Service {service_id: 'S09'})
WHERE d.published_at <= date('2026-10-01')
OPTIONAL MATCH (d)-[:SUPERSEDES]->(old:Document)
RETURN d.document_id AS runbook, d.title AS title,
       old.document_id AS replaces
""",
        "columns": ["runbook", "title", "replaces"],
        "rows": [["D01", "Inventory API Recovery", "D05"]],
    },
    "8": {
        "cypher": """
MATCH (f:Fact {subject_id: 'S08', object_id: 'S09'})
      -[:SUPPORTED_BY]->(c:Chunk)
RETURN f.source_id AS document, c.chunk_id AS chunk
ORDER BY chunk
""",
        "columns": ["document", "chunk"],
        "rows": [
            ["D02", "D02-C001"], ["D13", "D13-C002"],
            ["D13", "D13-C003"], ["D15", "D15-C002"],
        ],
    },
}

NODE_COUNTS = {
    "Chunk": 83, "Customer": 4, "Document": 25, "Fact": 22,
    "Incident": 3, "Person": 6, "Service": 12, "Team": 6,
}
LINK_COUNTS = {
    "AFFECTED": 10, "DEPENDS_ON": 13, "DESCRIBES": 21,
    "INVOLVED_CUSTOMER": 3, "MEMBER_OF": 6, "ON_CALL_FOR": 6,
    "OWNED_BY": 12, "SUPERSEDES": 1, "SUPPORTED_BY": 23, "USES": 4,
}
