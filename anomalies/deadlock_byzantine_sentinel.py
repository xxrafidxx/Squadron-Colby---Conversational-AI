"""Anomaly 11 - Deadlock & Byzantine Sentinel (Squadron Colby, Group 06).

Multi-agent crew: agents hold and wait for shared resources (airlock, reactor bus, comms...).
  1. Build the wait_graph: edge A -> B means "agent A waits for a resource held by agent B".
     The graph is built from the authoritative lock table, NOT from what agents claim
     (Byzantine guard: an agent whose self-reported waits disagree with the lock table is flagged).
  2. Detect every deadlock cycle with a 3-colour DFS: WHITE = unvisited, GRAY = on the current
     DFS stack, BLACK = finished. An edge into a GRAY node is a back-edge = a cycle.
  3. Resolve: pre-empt the lowest-priority edge in the cycle (the waiting agent with the lowest
     priority releases its request), then re-check until the graph is acyclic.
  4. Escalate every resolution to the Supervisor with a structured report.
Run:  python deadlock_byzantine_sentinel.py
"""
import json

WHITE, GRAY, BLACK = 0, 1, 2


def build_wait_graph(holds, waits):
    """holds: resource -> agent holding it; waits: agent -> set of resources it requests."""
    wait_graph = {a: set() for a in set(holds.values()) | set(waits)}
    for agent, resources in waits.items():
        for r in resources:
            owner = holds.get(r)
            if owner and owner != agent:
                wait_graph[agent].add(owner)
    return wait_graph


def byzantine_check(wait_graph, reported):
    """Agents whose self-reported wait set differs from the lock-table truth."""
    return sorted(a for a, claim in reported.items() if set(claim) != wait_graph.get(a, set()))


def find_cycle(wait_graph):
    """3-colour DFS. Returns the first cycle found (list of agents) or None."""
    color = {n: WHITE for n in wait_graph}
    parent = {}

    def dfs(u):
        color[u] = GRAY
        for v in sorted(wait_graph[u]):
            if color[v] == GRAY:                         # back-edge u -> v : cycle
                cycle, x = [u], u
                while x != v:
                    x = parent[x]
                    cycle.append(x)
                return cycle[::-1]
            if color[v] == WHITE:
                parent[v] = u
                c = dfs(v)
                if c:
                    return c
        color[u] = BLACK
        return None

    for n in sorted(wait_graph):
        if color[n] == WHITE:
            c = dfs(n)
            if c:
                return c
    return None


def resolve_deadlocks(wait_graph, priority, waits, holds):
    supervisor_reports = []
    while (cycle := find_cycle(wait_graph)) is not None:
        edges = [(cycle[i], cycle[(i + 1) % len(cycle)]) for i in range(len(cycle))]
        victim, holder = min(edges, key=lambda e: priority[e[0]])     # lowest-priority waiter
        wait_graph[victim].discard(holder)
        dropped = sorted(r for r in waits[victim] if holds.get(r) == holder)
        waits[victim] -= set(dropped)
        supervisor_reports.append({
            "escalate_to": "Supervisor",
            "event": "deadlock",
            "cycle": cycle + [cycle[0]],
            "preempted_edge": f"{victim} -> {holder}",
            "victim_priority": priority[victim],
            "released_requests": dropped,
            "action": f"{victim} backs off and retries after {holder} releases",
        })
    return supervisor_reports


if __name__ == "__main__":
    holds = {"airlock": "Pilot", "reactor_bus": "Engineer", "comms": "Medic",
             "nav_core": "Navigator", "cargo_arm": "Cargo"}
    waits = {"Pilot": {"reactor_bus"}, "Engineer": {"comms"}, "Medic": {"airlock"},   # cycle 1 (3 agents)
             "Navigator": {"cargo_arm"}, "Cargo": {"nav_core"},                       # cycle 2 (2 agents)
             "Scout": {"airlock"}}                                                    # just waiting, no cycle
    priority = {"Pilot": 5, "Engineer": 4, "Medic": 2, "Navigator": 3, "Cargo": 1, "Scout": 1}
    reported = {"Pilot": ["Engineer"], "Engineer": ["Medic"], "Medic": [],            # Medic hides its wait
                "Navigator": ["Cargo"], "Cargo": ["Navigator"], "Scout": ["Pilot"]}

    wait_graph = build_wait_graph(holds, waits)
    print("wait_graph:", {k: sorted(v) for k, v in sorted(wait_graph.items())})
    liars = byzantine_check(wait_graph, reported)
    print("Byzantine (report != lock table):", liars)

    reports = resolve_deadlocks(wait_graph, priority, waits, holds)
    for r in reports:
        print(json.dumps(r))
    assert liars == ["Medic"]
    assert len(reports) == 2 and find_cycle(wait_graph) is None
    assert sorted(r["preempted_edge"] for r in reports) == ["Cargo -> Navigator", "Medic -> Pilot"]
    print(f"\nRESULT: {len(reports)} deadlock cycles found by gray back-edge DFS; lowest-priority edge "
          f"pre-empted in each; wait_graph now acyclic; {len(reports)} Supervisor escalations; "
          f"Byzantine agent {liars[0]} flagged.")
