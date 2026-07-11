"""
Centrality & Community Detection Interactive Dashboard
=======================================================
Memetracker Dataset (2009-04) — Neo4j GDS Analysis Results

Run: streamlit run dashboard.py
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import networkx as nx
import numpy as np
import os
import streamlit.components.v1 as components
import json
from pyvis.network import Network

# ============================================================
# PAGE CONFIG
# ============================================================
st.set_page_config(
    page_title="Graph Centrality Dashboard",
    page_icon="🔗",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ============================================================
# CUSTOM CSS
# ============================================================
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    /* Global */
    .stApp {
        font-family: 'Inter', sans-serif;
    }

    /* Header styling */
    .main-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem 2.5rem;
        border-radius: 16px;
        margin-bottom: 1.5rem;
        color: white;
        box-shadow: 0 8px 32px rgba(102, 126, 234, 0.3);
    }
    .main-header h1 {
        margin: 0;
        font-size: 2rem;
        font-weight: 700;
        letter-spacing: -0.5px;
    }
    .main-header p {
        margin: 0.5rem 0 0 0;
        opacity: 0.85;
        font-size: 1rem;
    }

    /* Metric cards */
    .metric-card {
        background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
        padding: 1.2rem;
        border-radius: 12px;
        text-align: center;
        box-shadow: 0 2px 12px rgba(0,0,0,0.06);
        transition: transform 0.2s;
    }
    .metric-card:hover {
        transform: translateY(-2px);
    }
    .metric-value {
        font-size: 1.3rem;
        font-weight: 700;
        color: #333;
        line-height: 1.2;
        white-space: nowrap;
        overflow: hidden;
        text-overflow: ellipsis;
        padding: 0 2px;
    }
    .metric-label {
        font-size: 0.85rem;
        color: #666;
        margin-top: 0.3rem;
    }

    /* Algorithm section headers */
    .algo-header {
        background: linear-gradient(90deg, #f093fb 0%, #f5576c 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 700;
        font-size: 1.5rem;
    }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1a1a2e 0%, #16213e 100%);
    }
    [data-testid="stSidebar"] * {
        color: #e0e0e0 !important;
    }

    /* Hide streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}

    /* Tab styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px;
        padding: 8px 20px;
    }
</style>
""", unsafe_allow_html=True)

# ============================================================
# COLOR PALETTE
# ============================================================
ALGO_COLORS = {
    'betweenness': '#FF6B6B',
    'bridges': '#FF8E53',
    'closeness': '#FFC947',
    'degree': '#4ECDC4',
    'eigenvector': '#45B7D1',
    'pagerank': '#96CEB4',
    'louvain': '#A78BFA',
}

COMMUNITY_PALETTE = px.colors.qualitative.Set3 + px.colors.qualitative.Pastel


# ============================================================
# DATA LOADING
# ============================================================
@st.cache_data
def load_centrality():
    path = os.path.join("results", "centrality_results.csv")
    if os.path.exists(path):
        return pd.read_csv(path)
    return None

@st.cache_data
def load_bridges():
    path = os.path.join("results", "bridges_results.csv")
    if os.path.exists(path):
        return pd.read_csv(path)
    return None

@st.cache_data
def load_edges():
    for p in [os.path.join("results", "edges.csv"), "neo4j_edges.csv"]:
        if os.path.exists(p):
            return pd.read_csv(p)
    return None


# ============================================================
# HEADER
# ============================================================
st.markdown("""
<div class="main-header">
    <h1>🔗 Graph Centrality & Community Detection Dashboard</h1>
    <p>Memetracker Dataset (April 2009) — Analyzed with Neo4j Graph Data Science</p>
</div>
""", unsafe_allow_html=True)

# Load data
centrality_df = load_centrality()
bridges_df = load_bridges()
edges_df = load_edges()

if centrality_df is None:
    st.error("❌ ไม่พบไฟล์ `results/centrality_results.csv` — กรุณา export ผลลัพธ์จาก Neo4j ก่อน")
    st.stop()

# ============================================================
# SIDEBAR
# ============================================================
with st.sidebar:
    st.markdown("## ⚙️ Settings")
    
    top_n = st.slider("🔝 Top N websites", min_value=5, max_value=50, value=20, step=5)
    
    st.markdown("---")
    st.markdown("## 📊 Dataset Info")
    
    n_nodes = len(centrality_df)
    n_edges = len(edges_df) if edges_df is not None else "N/A"
    n_bridges = len(bridges_df) if bridges_df is not None else "N/A"
    n_communities = centrality_df['communityId'].nunique() if 'communityId' in centrality_df.columns else "N/A"
    
    st.metric("Nodes", f"{n_nodes:,}")
    st.metric("Edges", f"{n_edges:,}" if isinstance(n_edges, int) else n_edges)
    st.metric("Bridge Edges", f"{n_bridges:,}" if isinstance(n_bridges, int) else n_bridges)
    st.metric("Communities", f"{n_communities:,}" if isinstance(n_communities, int) else n_communities)
    
    st.markdown("---")
    st.markdown("## 🎨 Algorithms")
    st.markdown("""
    1. **Betweenness** — Bridge importance
    2. **Bridges** — Critical edges
    3. **Closeness** — Proximity to all
    4. **Degree** — Connection count
    5. **Eigenvector** — Influential neighbors
    6. **PageRank** — Transitive importance
    7. **Louvain** — Community detection
    """)


# ============================================================
# OVERVIEW METRICS
# ============================================================
st.markdown("## 📈 Overview")

cols = st.columns(5)
metrics = [
    ("betweenness", "Top Betweenness", ALGO_COLORS['betweenness']),
    ("closeness", "Top Closeness", ALGO_COLORS['closeness']),
    ("degree", "Top Degree", ALGO_COLORS['degree']),
    ("eigenvector", "Top Eigenvector", ALGO_COLORS['eigenvector']),
    ("pagerank", "Top PageRank", ALGO_COLORS['pagerank']),
]

for col, (metric, label, color) in zip(cols, metrics):
    if metric in centrality_df.columns:
        top_website = centrality_df.nlargest(1, metric).iloc[0]
        with col:
            st.markdown(f"""
            <div class="metric-card" title="{top_website['website']}">
                <div class="metric-value" style="color: {color};">{top_website['website']}</div>
                <div class="metric-label">{label}: {top_website[metric]:.2f}</div>
            </div>
            """, unsafe_allow_html=True)

st.markdown("")

# ============================================================
# TABS
# ============================================================
tab1, tab2, tab3, tab4, tab5, tab6, tab7, tab8 = st.tabs([
    "📊 Betweenness",
    "🌉 Bridges",
    "📍 Closeness",
    "🔗 Degree",
    "⚡ Eigenvector",
    "🏆 PageRank",
    "🎨 Louvain",
    "📋 Compare All",
])

# ============================================================
# TAB 1: BETWEENNESS
# ============================================================
with tab1:
    st.markdown("### Betweenness Centrality")
    st.markdown("> Measures how often a node lies on the shortest path between other nodes. High betweenness = key bridge/connector.")
    
    if 'betweenness' in centrality_df.columns:
        top_data = centrality_df.nlargest(top_n, 'betweenness')
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            fig = px.bar(
                top_data, x='betweenness', y='website',
                orientation='h', color='betweenness',
                color_continuous_scale='Reds',
                title=f'Top {top_n} Websites by Betweenness Centrality',
            )
            fig.update_layout(
                yaxis={'categoryorder': 'total ascending'},
                height=max(400, top_n * 28),
                showlegend=False,
                font=dict(family="Inter"),
                plot_bgcolor='rgba(0,0,0,0)',
            )
            fig.update_traces(marker_line_width=0)
            st.plotly_chart(fig, use_container_width=True)
            st.caption("🔴 **Legend**: Darker red indicates higher betweenness score.")
        
        with col2:
            st.markdown("#### 🏆 Top 10")
            display_df = top_data.head(10)[['website', 'betweenness']].reset_index(drop=True)
            display_df.index += 1
            display_df['betweenness'] = display_df['betweenness'].apply(lambda x: f"{x:,.1f}")
            st.dataframe(display_df, use_container_width=True)
            
            st.markdown("#### 📊 Distribution")
            fig_hist = px.histogram(
                centrality_df, x='betweenness', nbins=50,
                color_discrete_sequence=[ALGO_COLORS['betweenness']],
            )
            fig_hist.update_layout(
                height=250,
                showlegend=False,
                xaxis_title="Betweenness Score",
                yaxis_title="Count",
                font=dict(family="Inter"),
            )
            st.plotly_chart(fig_hist, use_container_width=True)

# ============================================================
# TAB 2: BRIDGES
# ============================================================
with tab2:
    st.markdown("### Bridges (Critical Edges)")
    st.markdown("> Edges whose removal would disconnect the graph. These are structural vulnerabilities.")
    
    if bridges_df is not None and not bridges_df.empty:
        # Pre-compute top bridge nodes to ensure the graph and table match
        all_bridge_nodes = pd.concat([bridges_df['source'], bridges_df['target']])
        top_bridge_nodes = all_bridge_nodes.value_counts().head(15).reset_index()
        top_bridge_nodes.columns = ['website', 'bridge_count']
        
        top_5_bridge_websites = top_bridge_nodes['website'].head(5).tolist()
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            # Build network for bridge visualization: sample up to 40 edges per top node
            relevant_bridges_list = []
            for site in top_5_bridge_websites:
                site_bridges = bridges_df[
                    (bridges_df['source'] == site) | 
                    (bridges_df['target'] == site)
                ].head(40) 
                relevant_bridges_list.append(site_bridges)
            relevant_bridges = pd.concat(relevant_bridges_list).drop_duplicates()
            
            bridge_nodes = set(relevant_bridges['source']).union(set(relevant_bridges['target']))
            bridge_edge_set = set(zip(relevant_bridges['source'], relevant_bridges['target']))
            
            G = nx.Graph()
            for s, t in bridge_edge_set:
                G.add_edge(s, t)
            
            if edges_df is not None:
                relevant = edges_df[
                    (edges_df['source'].isin(bridge_nodes)) |
                    (edges_df['target'].isin(bridge_nodes))
                ].head(150)
                for _, row in relevant.iterrows():
                    G.add_edge(row['source'], row['target'])
            
            # Pre-compute layout positions with NetworkX (no animation)
            pos = nx.spring_layout(G, k=2, iterations=80, seed=42)
            scale = 500  # scale to pixel range for vis.js
            
            # PyVis Interactive Network Graph
            net = Network(height="600px", width="100%", bgcolor="#ffffff", font_color="#333333", notebook=False)
            
            # Add nodes with FIXED x,y positions
            for node in G.nodes():
                color = '#FF8E53' if node in bridge_nodes else '#45B7D1'
                size = 20 if node in bridge_nodes else 10
                x_pos = float(pos[node][0] * scale)
                y_pos = float(pos[node][1] * scale)
                net.add_node(node, label=node, title=f"Website: {node}",
                             color=color, size=size, x=x_pos, y=y_pos,
                             physics=False)
                
            # Add edges
            for u, v in G.edges():
                if (u, v) in bridge_edge_set or (v, u) in bridge_edge_set:
                    net.add_edge(u, v, color="#FF6B6B", width=4, title="Bridge Edge")
                else:
                    net.add_edge(u, v, color="#e2e8f0", width=1)
                    
            # Physics OFF — static layout, still interactive (drag/zoom/hover)
            options = {
                "nodes": {
                    "font": {"size": 11, "face": "Inter", "color": "#1a1a2e"},
                    "borderWidth": 1.5,
                    "color": {"border": "#ffffff"}
                },
                "edges": {
                    "smooth": {"type": "continuous"}
                },
                "physics": {
                    "enabled": False
                },
                "interaction": {
                    "hover": True,
                    "navigationButtons": True,
                    "zoomView": True,
                    "dragView": True,
                    "dragNodes": True
                }
            }
            net.set_options(json.dumps(options))
            
            try:
                net.save_graph("temp_bridges.html")
                with open("temp_bridges.html", "r", encoding="utf-8") as f:
                    html_content = f.read()
                os.remove("temp_bridges.html")
                components.html(html_content, height=620)
                st.caption("🔴 **Red Edges**: Critical bridge edges. 🟠 **Orange Nodes**: Bridge nodes. 🔵 **Blue Nodes**: Neighbor nodes.")
            except Exception as e:
                st.error(f"Error rendering PyVis network: {e}")
        
        with col2:
            st.markdown(f"#### Total Bridges: {len(bridges_df):,}")
            
            st.markdown("#### Nodes with Most Bridges")
            st.dataframe(top_bridge_nodes, use_container_width=True)
    else:
        st.warning("No bridges data found.")

# ============================================================
# TAB 3: CLOSENESS
# ============================================================
with tab3:
    st.markdown("### Closeness Centrality")
    st.markdown("> Measures how close a node is to all other nodes. High closeness = can quickly reach the entire network.")
    
    if 'closeness' in centrality_df.columns:
        top_data = centrality_df.nlargest(top_n, 'closeness')
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            fig = px.bar(
                top_data, x='closeness', y='website',
                orientation='h', color='closeness',
                color_continuous_scale='YlOrRd',
                title=f'Top {top_n} Websites by Closeness Centrality',
            )
            fig.update_layout(
                yaxis={'categoryorder': 'total ascending'},
                height=max(400, top_n * 28),
                showlegend=False,
                font=dict(family="Inter"),
                plot_bgcolor='rgba(0,0,0,0)',
            )
            st.plotly_chart(fig, use_container_width=True)
            st.caption("🟡 **Legend**: Darker/Warmer colors indicate higher closeness score.")
        
        with col2:
            st.markdown("#### 🏆 Top 10")
            display_df = top_data.head(10)[['website', 'closeness']].reset_index(drop=True)
            display_df.index += 1
            display_df['closeness'] = display_df['closeness'].apply(lambda x: f"{x:.6f}")
            st.dataframe(display_df, use_container_width=True)
            
            st.markdown("#### 📊 Distribution")
            fig_hist = px.histogram(
                centrality_df, x='closeness', nbins=50,
                color_discrete_sequence=[ALGO_COLORS['closeness']],
            )
            fig_hist.update_layout(height=250, showlegend=False, font=dict(family="Inter"))
            st.plotly_chart(fig_hist, use_container_width=True)

# ============================================================
# TAB 4: DEGREE
# ============================================================
with tab4:
    st.markdown("### Degree Centrality")
    st.markdown("> Simply counts the number of connections. High degree = highly connected hub.")
    
    if 'degree' in centrality_df.columns:
        top_data = centrality_df.nlargest(top_n, 'degree')
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            fig = px.bar(
                top_data, x='degree', y='website',
                orientation='h', color='degree',
                color_continuous_scale='Teal',
                title=f'Top {top_n} Websites by Degree Centrality',
            )
            fig.update_layout(
                yaxis={'categoryorder': 'total ascending'},
                height=max(400, top_n * 28),
                showlegend=False,
                font=dict(family="Inter"),
                plot_bgcolor='rgba(0,0,0,0)',
            )
            st.plotly_chart(fig, use_container_width=True)
            st.caption("🟢 **Legend**: Darker colors indicate higher degree (more connections).")
        
        with col2:
            st.markdown("#### 🏆 Top 10")
            display_df = top_data.head(10)[['website', 'degree']].reset_index(drop=True)
            display_df.index += 1
            display_df['degree'] = display_df['degree'].apply(lambda x: f"{x:.0f}")
            st.dataframe(display_df, use_container_width=True)
            
            st.markdown("#### 📊 Degree Distribution (Log)")
            fig_hist = px.histogram(
                centrality_df, x='degree', nbins=80,
                color_discrete_sequence=[ALGO_COLORS['degree']],
                log_y=True,
            )
            fig_hist.update_layout(
                height=250, showlegend=False, font=dict(family="Inter"),
                xaxis_title="Degree", yaxis_title="Count (log)",
            )
            st.plotly_chart(fig_hist, use_container_width=True)

# ============================================================
# TAB 5: EIGENVECTOR
# ============================================================
with tab5:
    st.markdown("### Eigenvector Centrality")
    st.markdown("> A node is important if its neighbors are important. Similar to PageRank but for undirected graphs.")
    
    if 'eigenvector' in centrality_df.columns:
        top_data = centrality_df.nlargest(top_n, 'eigenvector')
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            fig = px.bar(
                top_data, x='eigenvector', y='website',
                orientation='h', color='eigenvector',
                color_continuous_scale='ice',
                title=f'Top {top_n} Websites by Eigenvector Centrality',
            )
            fig.update_layout(
                yaxis={'categoryorder': 'total ascending'},
                height=max(400, top_n * 28),
                showlegend=False,
                font=dict(family="Inter"),
                plot_bgcolor='rgba(0,0,0,0)',
            )
            st.plotly_chart(fig, use_container_width=True)
            st.caption("🔵 **Legend**: Darker colors indicate higher eigenvector score.")
        
        with col2:
            st.markdown("#### 🏆 Top 10")
            display_df = top_data.head(10)[['website', 'eigenvector']].reset_index(drop=True)
            display_df.index += 1
            display_df['eigenvector'] = display_df['eigenvector'].apply(lambda x: f"{x:.6f}")
            st.dataframe(display_df, use_container_width=True)
            
            st.markdown("#### 📊 Distribution")
            fig_hist = px.histogram(
                centrality_df, x='eigenvector', nbins=50,
                color_discrete_sequence=[ALGO_COLORS['eigenvector']],
            )
            fig_hist.update_layout(height=250, showlegend=False, font=dict(family="Inter"))
            st.plotly_chart(fig_hist, use_container_width=True)

# ============================================================
# TAB 6: PAGERANK
# ============================================================
with tab6:
    st.markdown("### PageRank")
    st.markdown("> Google's famous algorithm. A node is important if important nodes link to it (transitive influence).")
    
    if 'pagerank' in centrality_df.columns:
        top_data = centrality_df.nlargest(top_n, 'pagerank')
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            fig = px.bar(
                top_data, x='pagerank', y='website',
                orientation='h', color='pagerank',
                color_continuous_scale='Greens',
                title=f'Top {top_n} Websites by PageRank',
            )
            fig.update_layout(
                yaxis={'categoryorder': 'total ascending'},
                height=max(400, top_n * 28),
                showlegend=False,
                font=dict(family="Inter"),
                plot_bgcolor='rgba(0,0,0,0)',
            )
            st.plotly_chart(fig, use_container_width=True)
            st.caption("🟢 **Legend**: Darker colors indicate higher PageRank score.")
        
        with col2:
            st.markdown("#### 🏆 Top 10")
            display_df = top_data.head(10)[['website', 'pagerank']].reset_index(drop=True)
            display_df.index += 1
            display_df['pagerank'] = display_df['pagerank'].apply(lambda x: f"{x:.4f}")
            st.dataframe(display_df, use_container_width=True)
            
            st.markdown("#### 📊 Distribution (Log)")
            fig_hist = px.histogram(
                centrality_df, x='pagerank', nbins=80,
                color_discrete_sequence=[ALGO_COLORS['pagerank']],
                log_y=True,
            )
            fig_hist.update_layout(height=250, showlegend=False, font=dict(family="Inter"))
            st.plotly_chart(fig_hist, use_container_width=True)

# ============================================================
# TAB 7: LOUVAIN
# ============================================================
with tab7:
    st.markdown("### Louvain Community Detection")
    st.markdown("> Detects densely connected groups (communities) by maximizing modularity.")
    
    if 'communityId' in centrality_df.columns:
        community_df = centrality_df.dropna(subset=['communityId']).copy()
        community_df['communityId'] = community_df['communityId'].astype(int)
        
        comm_sizes = community_df['communityId'].value_counts().reset_index()
        comm_sizes.columns = ['communityId', 'size']
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            # Community size distribution
            top_comms = comm_sizes.head(20)
            top_comms['communityId'] = top_comms['communityId'].astype(str)
            
            fig = px.bar(
                top_comms, x='communityId', y='size',
                color='size', color_continuous_scale='Purples',
                title='Top 20 Communities by Size',
                labels={'communityId': 'Community ID', 'size': 'Number of Nodes'},
            )
            fig.update_layout(
                height=400,
                showlegend=False,
                font=dict(family="Inter"),
                plot_bgcolor='rgba(0,0,0,0)',
            )
            st.plotly_chart(fig, use_container_width=True)
            
            # Network visualization of communities
            if edges_df is not None:
                st.markdown("#### Community Network Graph")
                
                n_comm_display = st.slider("Number of communities to display", 3, 12, 6)
                
                top_comm_ids = comm_sizes.head(n_comm_display)['communityId'].tolist()
                selected = community_df[community_df['communityId'].isin(top_comm_ids)]
                selected_nodes = set(selected['website'])
                community_map = dict(zip(selected['website'], selected['communityId']))
                
                G = nx.Graph()
                edge_count = 0
                for _, row in edges_df.iterrows():
                    if row['source'] in selected_nodes and row['target'] in selected_nodes:
                        G.add_edge(row['source'], row['target'])
                        edge_count += 1
                        if edge_count > 500:
                            break
                
                if len(G.nodes()) > 5:
                    # Limit for performance
                    if len(G.nodes()) > 300:
                        largest_cc = max(nx.connected_components(G), key=len)
                        G = G.subgraph(list(largest_cc)[:300]).copy()
                    
                    # Pre-compute layout positions with NetworkX (no animation)
                    pos = nx.spring_layout(G, k=1.5, iterations=80, seed=42)
                    scale = 500
                    
                    # PyVis Interactive Network Graph
                    net = Network(height="600px", width="100%", bgcolor="#ffffff", font_color="#333333", notebook=False)
                    
                    # Add nodes with FIXED x,y positions and community color
                    for node in G.nodes():
                        comm_id = community_map.get(node)
                        if comm_id in top_comm_ids:
                            color_idx = top_comm_ids.index(comm_id) % len(COMMUNITY_PALETTE)
                            color = COMMUNITY_PALETTE[color_idx]
                        else:
                            color = '#CCCCCC'
                        
                        x_pos = float(pos[node][0] * scale)
                        y_pos = float(pos[node][1] * scale)
                        net.add_node(node, label=node,
                                     title=f"Website: {node}\nCommunity: {comm_id}",
                                     color=color, size=12,
                                     x=x_pos, y=y_pos, physics=False)
                        
                    # Add edges
                    for u, v in G.edges():
                        net.add_edge(u, v, color="#e2e8f0", width=1)
                        
                    # Physics OFF — static layout, still interactive
                    options = {
                        "nodes": {
                            "font": {"size": 11, "face": "Inter", "color": "#1a1a2e"},
                            "borderWidth": 1.5,
                            "color": {"border": "#ffffff"}
                        },
                        "edges": {
                            "smooth": {"type": "continuous"}
                        },
                        "physics": {
                            "enabled": False
                        },
                        "interaction": {
                            "hover": True,
                            "navigationButtons": True,
                            "zoomView": True,
                            "dragView": True,
                            "dragNodes": True
                        }
                    }
                    net.set_options(json.dumps(options))
                    
                    try:
                        net.save_graph("temp_louvain.html")
                        with open("temp_louvain.html", "r", encoding="utf-8") as f:
                            html_content = f.read()
                        os.remove("temp_louvain.html")
                        components.html(html_content, height=620)
                        st.caption("🟢🔴🔵 **Legend**: Different colors represent different communities. Gray nodes belong to smaller communities.")
                    except Exception as e:
                        st.error(f"Error rendering PyVis network: {e}")
        
        with col2:
            st.markdown("#### Community Summary")
            st.metric("Total Communities", f"{len(comm_sizes):,}")
            st.metric("Largest Community", f"{comm_sizes.iloc[0]['size']:,} nodes")
            st.metric("Median Size", f"{comm_sizes['size'].median():.0f} nodes")
            
            st.markdown("#### Community Sizes")
            st.dataframe(comm_sizes.head(20), use_container_width=True)
            
            # Explore a specific community
            st.markdown("#### 🔍 Explore Community")
            selected_comm = st.selectbox(
                "Select community",
                comm_sizes.head(20)['communityId'].tolist(),
                format_func=lambda x: f"Community {x} ({comm_sizes[comm_sizes['communityId']==x]['size'].values[0]} nodes)",
            )
            
            members = community_df[community_df['communityId'] == selected_comm][['website', 'pagerank']].sort_values('pagerank', ascending=False).head(20)
            members = members.reset_index(drop=True)
            members.index += 1
            st.dataframe(members, use_container_width=True)

# ============================================================
# TAB 8: COMPARE ALL
# ============================================================
with tab8:
    st.markdown("### Compare All Centrality Metrics")
    
    available_metrics = [m for m in ['betweenness', 'closeness', 'degree', 'eigenvector', 'pagerank']
                         if m in centrality_df.columns]
    
    if available_metrics:
        # Radar chart for top nodes
        st.markdown("#### Radar Chart — Top Nodes Comparison")
        
        n_radar = st.slider("Number of nodes to compare", 3, 10, 5, key="radar_n")
        sort_by = st.selectbox("Sort by", available_metrics, index=available_metrics.index('pagerank') if 'pagerank' in available_metrics else 0)
        
        top_nodes = centrality_df.nlargest(n_radar, sort_by)
        
        # Normalize for radar
        norm_df = top_nodes[available_metrics].copy()
        for col in available_metrics:
            col_max = norm_df[col].max()
            if col_max > 0:
                norm_df[col] = norm_df[col] / col_max
        
        fig_radar = go.Figure()
        colors_list = px.colors.qualitative.Set2
        
        for i, (_, row) in enumerate(top_nodes.iterrows()):
            values = [norm_df.iloc[i][m] for m in available_metrics]
            values.append(values[0])  # close the polygon
            
            fig_radar.add_trace(go.Scatterpolar(
                r=values,
                theta=available_metrics + [available_metrics[0]],
                fill='toself',
                name=row['website'][:25],
                line_color=colors_list[i % len(colors_list)],
                opacity=0.7,
            ))
        
        fig_radar.update_layout(
            polar=dict(radialaxis=dict(visible=True, range=[0, 1.1])),
            showlegend=True,
            height=500,
            font=dict(family="Inter"),
            title=f"Normalized Centrality Comparison (Top {n_radar} by {sort_by})",
        )
        st.plotly_chart(fig_radar, use_container_width=True)
        
        # Correlation heatmap
        st.markdown("#### Correlation Between Metrics")
        
        corr = centrality_df[available_metrics].corr()
        
        fig_corr = px.imshow(
            corr, text_auto='.3f',
            color_continuous_scale='RdBu_r',
            zmin=-1, zmax=1,
            title='Centrality Metrics Correlation Matrix',
        )
        fig_corr.update_layout(height=450, font=dict(family="Inter"))
        st.plotly_chart(fig_corr, use_container_width=True)
        
        # Scatter plot comparison
        st.markdown("#### Scatter Plot — Metric vs Metric")
        
        col_s1, col_s2 = st.columns(2)
        with col_s1:
            x_metric = st.selectbox("X axis", available_metrics, index=0)
        with col_s2:
            y_default = min(len(available_metrics)-1, available_metrics.index('pagerank') if 'pagerank' in available_metrics else 1)
            y_metric = st.selectbox("Y axis", available_metrics, index=y_default)
        
        scatter_df = centrality_df.dropna(subset=[x_metric, y_metric]).copy()
        
        color_by = None
        if 'communityId' in scatter_df.columns:
            scatter_df['community'] = scatter_df['communityId'].astype(str)
            # Only color top communities
            top_comm_ids = scatter_df['communityId'].value_counts().head(8).index.tolist()
            scatter_df['community_label'] = scatter_df['communityId'].apply(
                lambda x: f"Community {int(x)}" if x in top_comm_ids else "Other"
            )
            color_by = 'community_label'
        
        fig_scatter = px.scatter(
            scatter_df, x=x_metric, y=y_metric,
            color=color_by,
            hover_data=['website'],
            title=f'{x_metric.title()} vs {y_metric.title()}',
            opacity=0.6,
            color_discrete_sequence=COMMUNITY_PALETTE,
        )
        fig_scatter.update_layout(
            height=500,
            font=dict(family="Inter"),
            plot_bgcolor='rgba(0,0,0,0)',
        )
        fig_scatter.update_traces(marker=dict(size=5))
        st.plotly_chart(fig_scatter, use_container_width=True)

# ============================================================
# SEARCH
# ============================================================
st.markdown("---")
st.markdown("## 🔍 Search Website")

search_term = st.text_input("Enter website domain to search", placeholder="e.g. youtube.com")

if search_term:
    results = centrality_df[centrality_df['website'].str.contains(search_term, case=False, na=False)]
    
    if results.empty:
        st.warning(f"No results found for '{search_term}'")
    else:
        st.success(f"Found {len(results)} result(s)")
        st.dataframe(results.reset_index(drop=True), use_container_width=True)


# ============================================================
# FOOTER
# ============================================================
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #888; font-size: 0.85rem; padding: 1rem 0;">
    Graph Centrality Dashboard | Memetracker Dataset (April 2009) | Neo4j GDS Analysis
</div>
""", unsafe_allow_html=True)
