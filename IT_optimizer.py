import streamlit as st
import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import plotly.express as px
import plotly.graph_objects as go

# --- 1. CONFIGURATION ---
st.set_page_config(layout="wide", page_title="IT Performance Optimizer")

# --- 2. DATA LOADING (Using a hardcoded sample for robust deployment) ---
@st.cache_data
def load_and_prepare_data():
    # Simulate a small, static dataset representing infrastructure metrics
    # In a real project, this would be loaded from a CSV/DB/API
    
    np.random.seed(42)
    servers = [f'Server_{i:03d}' for i in range(1, 51)]
    timestamps = pd.date_range(start='2024-10-01', periods=24, freq='h')
    
    data_list = []
    for server_id in servers:
        # Generate utilization data, forcing some servers to be high/low utilization
        if server_id in ['Server_001', 'Server_002', 'Server_003', 'Server_004']:
            cpu = np.random.uniform(55, 95, 24) # High utilization
        elif server_id in ['Server_045', 'Server_046', 'Server_047', 'Server_048']:
            cpu = np.random.uniform(5, 20, 24) # Low utilization (Idle)
        else:
            cpu = np.random.uniform(20, 50, 24) # Normal utilization
            
        data = pd.DataFrame({
            'server_id': server_id,
            'timestamp': timestamps,
            'cpu_utilization': cpu,
            'memory_usage': np.random.uniform(10, 80, 24),
            'network_i/o': np.random.uniform(100, 1500, 24)
        })
        data_list.append(data)

    df_raw = pd.concat(data_list, ignore_index=True)
    
    # Aggregate to find average metrics per server
    df_agg = df_raw.groupby('server_id').agg(
        Avg_CPU=('cpu_utilization', 'mean'),
        Avg_Mem=('memory_usage', 'mean'),
        Avg_Net_IO=('network_i/o', 'mean'),
        Max_CPU=('cpu_utilization', 'max') # Max CPU is a critical metric for peak load
    ).reset_index()
    
    return df_agg

# --- 3. K-MEANS CLUSTERING FOR EFFICIENCY GROUPS ---
def run_optimization_model(df, k):
    
    # 3.1 Feature Scaling
    features = ['Avg_CPU', 'Avg_Mem', 'Avg_Net_IO', 'Max_CPU']
    scaler = StandardScaler()
    df_scaled = scaler.fit_transform(df[features])
    
    # 3.2 K-Means Clustering
    # Clustering servers based on their usage profile
    kmeans = KMeans(n_clusters=k, random_state=42, n_init='auto') 
    df['Cluster'] = kmeans.fit_predict(df_scaled)
    
    # 3.3 Cluster Profiling (Analysis)
    cluster_profiles = df.groupby('Cluster').agg(
        Count=('server_id', 'count'),
        Mean_Avg_CPU=('Avg_CPU', 'mean'),
        Mean_Max_CPU=('Max_CPU', 'mean'),
        Mean_Avg_Mem=('Avg_Mem', 'mean')
    ).sort_values(by='Mean_Avg_CPU', ascending=False)
    
    return df, cluster_profiles

# --- 4. STREAMLIT UI LAYOUT ---

st.title("⚙️ IT Infrastructure Performance & Efficiency Optimizer")
st.caption("Identify server utilization groups and potential consolidation candidates for cost savings.")

df_agg = load_and_prepare_data()

st.sidebar.header("Model Configuration")
k_clusters = st.sidebar.slider("Select Number of Server Clusters (k)", min_value=3, max_value=6, value=4)

# Run Model
final_df, profiles = run_optimization_model(df_agg.copy(), k_clusters)

# --- RESULTS SECTION ---

st.header("1. Server Cluster Profiles (Efficiency Groups)")
st.markdown("Grouping servers based on average utilization metrics.")

# Rename columns for clarity
profiles.index.name = 'Cluster ID'
profiles.columns = ['Count', 'Avg. CPU (%)', 'Peak CPU (%)', 'Avg. Memory (%)']

st.dataframe(profiles.style.format({'Avg. CPU (%)': "{:.2f}%", 'Peak CPU (%)': "{:.2f}%", 'Avg. Memory (%)': "{:.2f}%"}).highlight_max(axis=0), use_container_width=True)

# --------------------------------------------------------------------------
# CONSULTING INSIGHT: Dynamic Identification of Candidates
# 1. Identify "High Load" cluster (Highest Mean_Avg_CPU)
high_load_id = profiles['Avg. CPU (%)'].idxmax()
# 2. Identify "Idle/Consolidation Candidate" cluster (Lowest Mean_Avg_CPU)
idle_id = profiles['Avg. CPU (%)'].idxmin()

# Calculate potential savings (simplified metric for demonstration)
consolidation_candidates = final_df[final_df['Cluster'] == idle_id]
potential_savings_servers = len(consolidation_candidates)
# Assume each idle server costs 500 units/month
potential_savings = potential_savings_servers * 500

# --------------------------------------------------------------------------

st.header("2. Optimization & Recommendations")

col1, col2 = st.columns(2)

with col1:
    st.metric("Idle Servers (Consolidation Candidates)", value=f"{potential_savings_servers} Servers", delta="Potential Cost Reduction")
    st.info(f"Servers in **Cluster {idle_id}** have the lowest average CPU usage ({profiles.loc[idle_id, 'Avg. CPU (%)']:.2f}%) and are candidates for decommissioning or virtual machine consolidation.")

with col2:
    st.metric("High Load Servers (Bottleneck Risk)", value=f"{profiles.loc[high_load_id, 'Count']} Servers", delta="Capacity Planning Need")
    st.warning(f"Servers in **Cluster {high_load_id}** have the highest average CPU usage ({profiles.loc[high_load_id, 'Avg. CPU (%)']:.2f}%) and require monitoring or capacity expansion recommendations.")

st.subheader("3. Visualization: CPU vs. Memory Usage")
st.markdown("Visualizing server profiles to validate cluster separation.")

# Create the scatter plot
fig = px.scatter(
    final_df, 
    x='Avg_CPU', 
    y='Avg_Mem', 
    size='Max_CPU', # Use Max_CPU as size for complexity
    color='Cluster',
    hover_data=['server_id', 'Max_CPU'],
    title="Server Utilization Clusters (CPU vs. Memory)",
    labels={'Avg_CPU': 'Average CPU Utilization (%)', 'Avg_Mem': 'Average Memory Usage (%)', 'Max_CPU': 'Peak CPU (%)'},
    height=550
)
st.plotly_chart(fig, use_container_width=True)

# --- FOOTER ---
st.markdown("---")
st.info("This application demonstrates Unsupervised Learning (K-Means) on key infrastructure metrics for business optimization and capacity planning.")
