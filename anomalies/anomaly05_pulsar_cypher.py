"""Anomaly 05 - Pulsar Cypher (Squadron Colby, Group 06).

Graph hygiene for the ship knowledge graph:
  1. DETECT  direct LifeSupport-Propulsion edges that bypass the Bridge_Gateway (illegal coupling)
  2. PRUNE   those edges (DELETE) and re-route them through the gateway (MERGE)
  3. RELINK  orphan Note nodes left without any edge to their subsystem (MERGE)
  4. MEASURE edge counts and modularity before / after

The Cypher below is what runs on Neo4j; the Python part executes the same logic on an
in-memory networkx graph so the result can be verified without a database.
Run:  python anomaly05_pulsar_cypher.py
"""
import networkx as nx
from networkx.algorithms.community import modularity

CYPHER_DETECT = """
// a direct LifeSupport-Propulsion edge has no Bridge_Gateway between its endpoints
MATCH (a:LifeSupport)-[r:LINKS]-(b:Propulsion)
RETURN a.id AS life_support, b.id AS propulsion, type(r) AS edge
"""

CYPHER_PRUNE_AND_REROUTE = """
MATCH (a:LifeSupport)-[r:LINKS]-(b:Propulsion)
MATCH (g:Bridge_Gateway {id: 'BG-1'})
DELETE r
MERGE (a)-[:LINKS]->(g)
MERGE (g)-[:LINKS]->(b)
"""

CYPHER_RELINK_ORPHANS = """
MATCH (n:Note) WHERE NOT (n)--()
MATCH (s {id: n.subsystem})
MERGE (n)-[:ANNOTATES]->(s)
RETURN count(n) AS relinked
"""


def build_graph():
    g = nx.Graph()
    ls = [f"LS-{i}" for i in range(4)]
    pr = [f"PR-{i}" for i in range(4)]
    for n in ls:
        g.add_node(n, label="LifeSupport")
    for n in pr:
        g.add_node(n, label="Propulsion")
    g.add_node("BG-1", label="Bridge_Gateway")
    # healthy intra-subsystem wiring
    for grp in (ls, pr):
        for i in range(len(grp)):
            for j in range(i + 1, len(grp)):
                g.add_edge(grp[i], grp[j], type="LINKS")
    g.add_edge("LS-0", "BG-1", type="LINKS")
    g.add_edge("BG-1", "PR-0", type="LINKS")
    # anomalies: direct bypass edges
    for a, b in [("LS-1", "PR-2"), ("LS-2", "PR-1"), ("LS-3", "PR-3"), ("LS-1", "PR-3")]:
        g.add_edge(a, b, type="LINKS")
    # orphan notes (lost their edges in an earlier purge)
    g.add_node("NOTE-O2", label="Note", subsystem="LS-2")
    g.add_node("NOTE-thrust", label="Note", subsystem="PR-1")
    return g


def detect_bypass(g):
    return [(u, v) for u, v in g.edges
            if {g.nodes[u]["label"], g.nodes[v]["label"]} == {"LifeSupport", "Propulsion"}]


def prune_and_reroute(g, bypass):
    for u, v in bypass:
        g.remove_edge(u, v)                                     # DELETE r
        a, b = (u, v) if g.nodes[u]["label"] == "LifeSupport" else (v, u)
        g.add_edge(a, "BG-1", type="LINKS")                     # MERGE (a)->(g)
        g.add_edge("BG-1", b, type="LINKS")                     # MERGE (g)->(b)


def relink_orphans(g):
    orphans = [n for n in g.nodes if g.nodes[n]["label"] == "Note" and g.degree(n) == 0]
    for n in orphans:
        g.add_edge(n, g.nodes[n]["subsystem"], type="ANNOTATES")
    return orphans


def stats(g):
    comms = [{n for n in g if n.startswith("LS") or g.nodes[n].get("subsystem", "").startswith("LS")},
             {n for n in g if n.startswith("PR") or g.nodes[n].get("subsystem", "").startswith("PR")},
             {"BG-1"}]
    sub = g.subgraph(n for n in g if g.degree(n) > 0)
    comms = [c & set(sub) for c in comms if c & set(sub)]
    return {"nodes": g.number_of_nodes(), "edges": g.number_of_edges(),
            "bypass_edges": len(detect_bypass(g)),
            "orphans": sum(1 for n in g if g.degree(n) == 0),
            "modularity": round(modularity(sub, comms), 3)}


if __name__ == "__main__":
    g = build_graph()
    before = stats(g)
    bypass = detect_bypass(g)
    print("Cypher DETECT ->", bypass)
    prune_and_reroute(g, bypass)
    orphans = relink_orphans(g)
    print("Cypher RELINK ->", orphans)
    after = stats(g)
    print(f"{'metric':>13} {'before':>8} {'after':>8}")
    for k in before:
        print(f"{k:>13} {before[k]:>8} {after[k]:>8}")
    assert after["bypass_edges"] == 0 and after["orphans"] == 0
    assert after["modularity"] > before["modularity"]
    print(f"RESULT: {len(bypass)} LifeSupport-Propulsion bypass edges deleted and re-routed via "
          f"Bridge_Gateway, {len(orphans)} orphan notes relinked, modularity "
          f"{before['modularity']} -> {after['modularity']}.")
