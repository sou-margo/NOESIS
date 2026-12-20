
import pandas as pd
import networkx as nx
import re
from pathlib import Path
from collections import defaultdict

# ==========================================
# 1. CONFIGURATION
# ==========================================

INPUT_FILE = "data/processed/noesis_expanded.csv"
OUTPUT_DIR = Path("data/processed")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ==========================================
# 2. LOAD DATA
# ==========================================

df = pd.read_csv(INPUT_FILE)

print("=" * 55)
print("NOESIS KNOWLEDGE GRAPH CONSTRUCTION")
print("=" * 55)

print(f"\nLoaded papers: {len(df)}")

# ==========================================
# 3. INITIALIZE GRAPH
# ==========================================

G = nx.MultiDiGraph(
    name="NOESIS Knowledge Graph",
    description="Research papers, topics, fields and domains"
)

def clean(value):
    if pd.isna(value):
        return ""
    return str(value).strip()

def make_node_id(node_type, value):
    return f"{node_type}:{clean(value).casefold()}"

# Track which domains each topic appears in
topic_domains = defaultdict(set)
topic_papers = defaultdict(set)

# ==========================================
# 4. CREATE PAPER AND METADATA NODES
# ==========================================

for _, row in df.iterrows():

    paper_id = clean(row["id"])

    if not paper_id:
        continue

    paper_node = f"paper:{paper_id}"

    G.add_node(
        paper_node,
        node_type="paper",
        label=clean(row["title"]),
        year=int(row["publication_year"])
        if pd.notna(row["publication_year"]) else -1,
        doi=clean(row["doi"]),
        publication_type=clean(row["publication_type"])
    )

    # --------------------------------------
    # Topics
    # --------------------------------------

    raw_topics = clean(row["topics"])

    topics = [
        topic.strip()
        for topic in raw_topics.split(";")
        if topic.strip()
    ]

    # Ensure the primary topic is included
    primary_topic = clean(row["primary_topic"])

    if primary_topic and primary_topic not in topics:
        topics.append(primary_topic)

    # Remove repeated topics within this paper
    topics = list(dict.fromkeys(topics))

    for topic in topics:

        topic_node = make_node_id("topic", topic)

        G.add_node(
            topic_node,
            node_type="topic",
            label=topic
        )

        G.add_edge(
            paper_node,
            topic_node,
            relation="HAS_TOPIC"
        )

        topic_papers[topic_node].add(paper_node)

    # --------------------------------------
    # Research field
    # --------------------------------------

    field = clean(row["primary_field"])

    if field:

        field_node = make_node_id("field", field)

        G.add_node(
            field_node,
            node_type="field",
            label=field
        )

        G.add_edge(
            paper_node,
            field_node,
            relation="BELONGS_TO_FIELD"
        )

    # --------------------------------------
    # Research domain
    # --------------------------------------

    domain = clean(row["primary_domain"])

    if domain:

        domain_node = make_node_id("domain", domain)

        G.add_node(
            domain_node,
            node_type="domain",
            label=domain
        )

        G.add_edge(
            paper_node,
            domain_node,
            relation="BELONGS_TO_DOMAIN"
        )

        for topic in topics:
            topic_node = make_node_id("topic", topic)
            topic_domains[topic_node].add(domain)
    # --------------------------------------
    # Field-to-domain relationship
    # --------------------------------------

    if field and domain:

        field_node = make_node_id("field", field)
        domain_node = make_node_id("domain", domain)

        if not G.has_edge(field_node, domain_node):

            G.add_edge(
                field_node,
                domain_node,
                relation="PART_OF"
            )

# ==========================================
# 5. GRAPH STATISTICS
# ==========================================

node_types = defaultdict(int)
edge_types = defaultdict(int)

for _, data in G.nodes(data=True):
    node_types[data["node_type"]] += 1

for _, _, data in G.edges(data=True):
    edge_types[data["relation"]] += 1

print("\nNODE COUNTS")

for node_type, count in sorted(node_types.items()):
    print(f"{node_type}: {count}")

print("\nRELATIONSHIP COUNTS")

for relation, count in sorted(edge_types.items()):
    print(f"{relation}: {count}")

print(f"\nTotal nodes: {G.number_of_nodes()}")
print(f"Total edges: {G.number_of_edges()}")

# ==========================================
# 6. FIND CROSS-DOMAIN TOPICS
# ==========================================

cross_domain_topics = []

for topic_node, domains in topic_domains.items():

    if len(domains) >= 2:

        cross_domain_topics.append({
            "topic": G.nodes[topic_node]["label"],
            "number_of_domains": len(domains),
            "domains": "; ".join(sorted(domains)),
            "number_of_papers": len(topic_papers[topic_node])
        })

cross_domain_df = pd.DataFrame(cross_domain_topics)

if not cross_domain_df.empty:
    cross_domain_df = cross_domain_df.sort_values(
        by=["number_of_domains", "number_of_papers"],
        ascending=False
    )

cross_domain_df.to_csv(
    OUTPUT_DIR / "cross_domain_topics.csv",
    index=False
)

print("\nCROSS-DOMAIN TOPICS")
print(f"Topics appearing in multiple domains: {len(cross_domain_df)}")

if not cross_domain_df.empty:
    print(
        cross_domain_df.head(15).to_string(index=False)
    )

# ==========================================
# 7. EXPORT GRAPH
# ==========================================

nx.write_graphml(
    G,
    OUTPUT_DIR / "noesis_knowledge_graph.graphml"
)

# Export nodes
nodes = []

for node_id, data in G.nodes(data=True):

    nodes.append({
        "node_id": node_id,
        **data
    })

pd.DataFrame(nodes).to_csv(
    OUTPUT_DIR / "knowledge_graph_nodes.csv",
    index=False
)

# Export edges
edges = []

for source, target, data in G.edges(data=True):

    edges.append({
        "source": source,
        "target": target,
        **data
    })

pd.DataFrame(edges).to_csv(
    OUTPUT_DIR / "knowledge_graph_edges.csv",
    index=False
)

# ==========================================
# 8. FINAL REPORT
# ==========================================

print("\n" + "=" * 55)
print("GRAPH CONSTRUCTION COMPLETE")
print("=" * 55)

print(f"Graph nodes: {G.number_of_nodes()}")
print(f"Graph edges: {G.number_of_edges()}")

print("\nSaved files:")
print("- data/processed/noesis_knowledge_graph.graphml")
print("- data/processed/knowledge_graph_nodes.csv")
print("- data/processed/knowledge_graph_edges.csv")
print("- data/processed/cross_domain_topics.csv")

print("\nNOESIS knowledge graph is ready.")
