import streamlit as st
import heapq
import networkx as nx
import matplotlib.pyplot as plt


ROMANIA_MAP = {
    'Arad': {'Zerind': 75, 'Timisoara': 118, 'Sibiu': 140},
    'Zerind': {'Arad': 75, 'Oradea': 71},
    'Oradea': {'Zerind': 71, 'Sibiu': 151},
    'Timisoara': {'Arad': 118, 'Lugoj': 111},
    'Lugoj': {'Timisoara': 111, 'Mehadia': 70},
    'Mehadia': {'Lugoj': 70, 'Dobreta': 75},
    'Dobreta': {'Mehadia': 75, 'Craiova': 120},
    'Sibiu': {'Arad': 140, 'Oradea': 151, 'Fagaras': 99, 'Rimnicu Vilcea': 80},
    'Fagaras': {'Sibiu': 99, 'Bucharest': 211},
    'Rimnicu Vilcea': {'Sibiu': 80, 'Pitesti': 97, 'Craiova': 146},
    'Pitesti': {'Rimnicu Vilcea': 97, 'Craiova': 138, 'Bucharest': 101},
    'Craiova': {'Dobreta': 120, 'Rimnicu Vilcea': 146, 'Pitesti': 138},
    'Bucharest': {'Fagaras': 211, 'Pitesti': 101, 'Giurgiu': 90, 'Urziceni': 85},
    'Giurgiu': {'Bucharest': 90},
    'Urziceni': {'Bucharest': 85, 'Hirsova': 98, 'Vaslui': 142},
    'Hirsova': {'Urziceni': 98, 'Eforie': 86},
    'Eforie': {'Hirsova': 86},
    'Vaslui': {'Urziceni': 142, 'Iasi': 92},
    'Iasi': {'Vaslui': 92, 'Neamt': 87},
    'Neamt': {'Iasi': 87}
}

HEURISTICS = {
    'Arad': 366, 'Bucharest': 0, 'Craiova': 160, 'Dobreta': 242, 'Eforie': 161,
    'Fagaras': 176, 'Giurgiu': 77, 'Hirsova': 151, 'Iasi': 226, 'Lugoj': 244,
    'Mehadia': 241, 'Neamt': 234, 'Oradea': 380, 'Pitesti': 10, 
    'Rimnicu Vilcea': 193, 'Sibiu': 253, 'Timisoara': 329, 'Urziceni': 80,
    'Vaslui': 199, 'Zerind': 374
}

ALL_CITIES = sorted(ROMANIA_MAP.keys())

def uniform_cost_search(graph, start, goal):
    """Implements UCS."""
    priority_queue = [(0, start, [start])]
    cost_so_far = {start: 0}
    
    while priority_queue:
        cost, current_city, path = heapq.heappop(priority_queue)

        if current_city == goal:
            return path, cost

        for neighbor, distance in graph.get(current_city, {}).items():
            new_cost = cost + distance
            
            if neighbor not in cost_so_far or new_cost < cost_so_far[neighbor]:
                cost_so_far[neighbor] = new_cost
                new_path = path + [neighbor]
                heapq.heappush(priority_queue, (new_cost, neighbor, new_path))
                
    return None, 0

def depth_limited_search(graph, current, goal, limit, path_cost):
    """Helper function for IDS."""
    if current == goal:
        return [current], path_cost
    
    if limit == 0:
        return 'cutoff', 0

    is_cutoff = False
    
    for neighbor, distance in graph.get(current, {}).items():
        new_path_cost = path_cost + distance
        result, cost = depth_limited_search(graph, neighbor, goal, limit - 1, new_path_cost)
        
        if result == 'cutoff':
            is_cutoff = True
        elif result is not None:
            return [current] + result, cost

    if is_cutoff:
        return 'cutoff', 0
    else:
        return None, 0

def iterative_deepening_search(graph, start, goal):
    """Implements IDS."""
    for depth in range(15):
        result, cost = depth_limited_search(graph, start, goal, depth, 0)
        
        if result != 'cutoff' and result is not None:
            if cost > 0:
                 return result, cost
            else:
                 total_cost = 0
                 for i in range(len(result) - 1):
                     city_a = result[i]
                     city_b = result[i+1]
                     total_cost += graph[city_a][city_b]
                 return result, total_cost
        
        if result is None:
            return None, 0
    
    return None, 0

def a_star_search(graph, start, goal, heuristics):
    """Implements A* Search."""
    start_h_cost = heuristics.get(start, 0)
    priority_queue = [(start_h_cost, 0, start, [start])]
    g_cost_so_far = {start: 0}
    
    while priority_queue:
        f_cost, g_cost, current_city, path = heapq.heappop(priority_queue)

        if current_city == goal:
            return path, g_cost

        if g_cost > g_cost_so_far.get(current_city, float('inf')):
            continue

        for neighbor, distance in graph.get(current_city, {}).items():
            new_g_cost = g_cost + distance
            
            if new_g_cost < g_cost_so_far.get(neighbor, float('inf')):
                g_cost_so_far[neighbor] = new_g_cost
                
                h_cost = heuristics.get(neighbor, 0)
                new_f_cost = new_g_cost + h_cost
                
                new_path = path + [neighbor]
                
                heapq.heappush(priority_queue, (new_f_cost, new_g_cost, neighbor, new_path))
                
    return None, 0

def draw_graph_and_path(graph, path, start, goal):
    """Draws the Romania map graph and highlights the calculated path."""
    G = nx.Graph(graph)
    
    pos = {
        'Arad': (1, 5), 'Zerind': (0, 5.5), 'Oradea': (0.5, 7), 'Timisoara': (1, 4),
        'Lugoj': (2, 3), 'Mehadia': (2.5, 2), 'Dobreta': (2, 1), 'Sibiu': (3, 6),
        'Fagaras': (5, 6), 'Rimnicu Vilcea': (4, 4), 'Pitesti': (5.5, 3), 
        'Craiova': (3.5, 1), 'Bucharest': (7, 3), 'Giurgiu': (6.5, 1.5), 
        'Urziceni': (8, 3.5), 'Hirsova': (9.5, 3.5), 'Eforie': (10, 2.5), 
        'Vaslui': (9, 5), 'Iasi': (8.5, 6), 'Neamt': (8, 7)
    }

    node_colors = ['#1f78b4' for _ in G.nodes()]
    node_sizes = [300 for _ in G.nodes()]

    edge_colors = ['#cccccc' for _ in G.edges()]
    edge_widths = [1.0 for _ in G.edges()]

    if path:
        for i, node in enumerate(G.nodes()):
            if node in path:
                if node == start:
                    node_colors[i] = '#006400' 
                elif node == goal:
                    node_colors[i] = '#8B0000' 
                else:
                    node_colors[i] = '#32CD32' 
            
        path_edges = list(zip(path[:-1], path[1:]))
        for i, edge in enumerate(G.edges()):
            if edge in path_edges or (edge[1], edge[0]) in path_edges:
                edge_colors[i] = '#FF0000'  
                edge_widths[i] = 3.0

    plt.figure(figsize=(12, 8))
    nx.draw(G, pos, with_labels=True, node_color=node_colors, node_size=node_sizes, 
            font_size=8, font_weight='bold', edge_color=edge_colors, width=edge_widths)

    edge_labels = nx.get_edge_attributes(G, 'weight')
    
    weighted_edge_labels = {}
    for city1, neighbors in ROMANIA_MAP.items():
        for city2, distance in neighbors.items():
            if (city1, city2) not in weighted_edge_labels and (city2, city1) not in weighted_edge_labels:
                weighted_edge_labels[(city1, city2)] = distance

    nx.draw_networkx_edge_labels(G, pos, edge_labels=weighted_edge_labels, font_color='blue', font_size=7)

    plt.title("Romania Map Pathfinding Visualization", fontsize=16)
    st.pyplot(plt)

def main():
    st.set_page_config(layout="wide", page_title="Romania AI Search")

    st.title("Artificial Intelligence Search Algorithms (Romania Map)")
    st.markdown("Use this interactive tool to compare Uniform Cost Search (UCS), Iterative Deepening Search (IDS), and A* Search on the Romania road map.")

    st.sidebar.header("Search Parameters")
    
    start_city = st.sidebar.selectbox("Start City", ALL_CITIES, index=ALL_CITIES.index('Arad'))
    goal_city = st.sidebar.selectbox("Goal City", ALL_CITIES, index=ALL_CITIES.index('Bucharest'))
    
    algorithm_options = {
        "Uniform Cost Search (UCS)": uniform_cost_search,
        "Iterative Deepening Search (IDS)": iterative_deepening_search,
        "A* Search": a_star_search
    }
    
    selected_algorithm_name = st.sidebar.selectbox(
        "Select Algorithm", 
        list(algorithm_options.keys())
    )

    col1, col2 = st.columns([2, 1])

    path = None
    cost = 0
    algorithm_func = algorithm_options[selected_algorithm_name]

    if st.sidebar.button("Run Search"):
        with st.spinner(f"Running {selected_algorithm_name}..."):
            if selected_algorithm_name == "A* Search":
                path, cost = algorithm_func(ROMANIA_MAP, start_city, goal_city, HEURISTICS)
            else:
                path, cost = algorithm_func(ROMANIA_MAP, start_city, goal_city)

        with col1:
            st.header("Map Visualization")
            draw_graph_and_path(ROMANIA_MAP, path, start_city, goal_city)

        with col2:
            st.header("Search Results")
            if path:
                st.success(f"**Algorithm:** {selected_algorithm_name}")
                st.info(f"**Path Found:** {' → '.join(path)}")
                st.metric("Total Path Cost", f"{cost} km")
                
                if selected_algorithm_name == "A* Search":
                    st.subheader("Heuristic Value h(n) to Bucharest")
                    st.dataframe(HEURISTICS, use_container_width=True)
            else:
                st.error("No path found between the selected cities.")
    else:
        with col1:
            st.header("Romania Map Graph")
            st.markdown("Select your parameters on the left and click **Run Search**.")
            draw_graph_and_path(ROMANIA_MAP, [], start_city, goal_city) 
        
        with col2:
            st.header("Search Results")
            st.info("Awaiting input and search execution.")

if __name__ == '__main__':
    main()
