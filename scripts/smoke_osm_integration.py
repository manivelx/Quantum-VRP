"""Opt-in OpenStreetMap/Overpass integration smoke test for FluxRoute."""
from __future__ import annotations

import sys
from pathlib import Path

# Running this file by path puts scripts/ on sys.path, not the repository root.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from graph.osm_loader import load_city_graph


def main() -> None:
    # Use a known point and radius rather than a Nominatim place polygon.
    # Some administrative geometries contain no routable nodes even when
    # the surrounding road network is available.
    graph = load_city_graph(
        "Kothrud, Pune, Maharashtra, India",
        center_point=(18.5074, 73.8077),
        dist=1500,
    )
    nodes = graph.number_of_nodes()
    edges = graph.number_of_edges()
    if nodes < 2 or edges < 1:
        raise SystemExit(f"OSM returned an unusable graph: {nodes} nodes, {edges} edges")

    edge_data = [data for _, _, data in graph.edges(data=True)]
    if not any("speed_kph" in data for data in edge_data):
        raise SystemExit("OSMnx did not attach speed_kph attributes")
    if not any("travel_time" in data for data in edge_data):
        raise SystemExit("OSMnx did not attach travel_time attributes")

    print(f"OSM integration OK: {nodes} nodes, {edges} directed edges")


if __name__ == "__main__":
    main()
