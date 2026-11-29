"""Opt-in OpenStreetMap/Overpass integration smoke test for FluxRoute."""
from __future__ import annotations

from graph.osm_loader import load_city_graph


def main() -> None:
    graph = load_city_graph("Kothrud, Pune, Maharashtra, India")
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
