import json

from pyvis.network import Network

COLORS = {"person": "#4a90d9", "company": "#5cb85c", "concept": "#f0ad4e"}

# Tuned force-directed layout: strong repulsion + long springs spread nodes
# out so labels and edges stop overlapping, then physics freezes once the
# layout stabilizes so the graph sits still instead of drifting. Repulsion and
# spring length scale with node count so denser graphs push themselves apart
# harder instead of collapsing into an unreadable clump.
def _options(n_nodes: int) -> dict:
    n = max(n_nodes, 1)
    spring_length = min(140 + 22 * n, 700)
    gravity = -(8000 + 2600 * n)
    return {
        "nodes": {
            "shape": "dot",
            "borderWidth": 2,
            "color": {"border": "#ffffff", "highlight": {"border": "#333333"}},
            "font": {
                "size": 15,
                "face": "Helvetica, Arial, sans-serif",
                "color": "#222222",
                "strokeWidth": 5,
                "strokeColor": "#fbfcfd",
                "vadjust": -4,
            },
            "margin": 12,
            "scaling": {"label": {"enabled": False}},
        },
        "edges": {
            "color": {"color": "#c0c4cc", "highlight": "#606266", "opacity": 0.8},
            "arrows": {"to": {"enabled": True, "scaleFactor": 0.6}},
            "smooth": {"type": "continuous", "roundness": 0.35},
            "font": {
                "size": 12,
                "face": "Helvetica, Arial, sans-serif",
                "color": "#8a8f99",
                "strokeWidth": 5,
                "strokeColor": "#fbfcfd",
                "align": "horizontal",
            },
            "width": 1.5,
        },
        "physics": {
            "enabled": True,
            "solver": "barnesHut",
            "barnesHut": {
                "gravitationalConstant": gravity,
                "centralGravity": 0.15,
                "springLength": spring_length,
                "springConstant": 0.02,
                "damping": 0.9,
                "avoidOverlap": 1,
            },
            "stabilization": {"enabled": True, "iterations": 1000, "fit": True},
            "minVelocity": 0.75,
        },
        "interaction": {
            "hover": True,
            "dragNodes": True,
            "navigationButtons": True,
            "tooltipDelay": 120,
        },
    }


def build_graph_html(graph_store, height: str = "600px") -> str:
    net = Network(
        height=height,
        width="100%",
        directed=True,
        notebook=False,
        bgcolor="#fbfcfd",
    )
    net.set_options("var options = " + json.dumps(_options(len(graph_store.node_names()))))

    for node in graph_store.all_nodes():
        color = COLORS.get(node["type"], "#999999")
        net.add_node(
            node["name"],
            label=node["name"],
            color={"background": color, "border": "#ffffff"},
            size=14 + 4 * node["degree"],
            title=f"{node['type']} · degree {node['degree']}",
        )
    for edge in graph_store.all_edges():
        net.add_edge(edge["source"], edge["target"], label=edge["relation"])
    return _with_legend(net.generate_html())


_LEGEND = """
<div style="position:absolute;top:12px;left:12px;z-index:999;
     background:rgba(255,255,255,0.92);border:1px solid #e4e7ed;border-radius:8px;
     padding:10px 12px;font:13px Helvetica,Arial,sans-serif;color:#333;
     box-shadow:0 1px 4px rgba(0,0,0,0.08);">
  <div style="font-weight:600;margin-bottom:6px;">Entity types</div>
  <div style="display:flex;align-items:center;margin:3px 0;">
    <span style="width:12px;height:12px;border-radius:50%;background:#4a90d9;
          display:inline-block;margin-right:8px;"></span>Person</div>
  <div style="display:flex;align-items:center;margin:3px 0;">
    <span style="width:12px;height:12px;border-radius:50%;background:#5cb85c;
          display:inline-block;margin-right:8px;"></span>Company</div>
  <div style="display:flex;align-items:center;margin:3px 0;">
    <span style="width:12px;height:12px;border-radius:50%;background:#f0ad4e;
          display:inline-block;margin-right:8px;"></span>Concept</div>
  <div style="margin-top:6px;color:#909399;font-size:11px;">Node size = connections</div>
</div>
"""


def _with_legend(html: str) -> str:
    # Inject a fixed-position legend over the network canvas. pyvis wraps the
    # graph in <div class="card">…; anchoring inside <body> keeps it on top.
    marker = "<body>"
    if marker in html:
        return html.replace(marker, marker + _LEGEND, 1)
    return _LEGEND + html
