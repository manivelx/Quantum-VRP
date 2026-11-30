import osmnx as ox


def load_city_graph(
    place_name: str,
    *,
    center_point: tuple[float, float] | None = None,
    dist: int = 1500,
):
    """Load a drivable OSM road network.

    By default, resolve place_name as an OSM place boundary. Callers with
    known coordinates can pass center_point (latitude, longitude) and a
    search radius in metres to avoid relying on Nominatim boundary geometry.
    """
    print(f"Loading road network for: {place_name}")

    if center_point is None:
        graph = ox.graph_from_place(
            place_name,
            network_type="drive",
            simplify=True,
        )
    else:
        graph = ox.graph_from_point(
            center_point,
            dist=dist,
            network_type="drive",
            simplify=True,
        )

    graph = ox.add_edge_speeds(graph, fallback=30)
    graph = ox.add_edge_travel_times(graph)

    print(
        f"Graph loaded: "
        f"{graph.number_of_nodes():,} nodes, "
        f"{graph.number_of_edges():,} edges"
    )
    return graph
