import pandas as pd
from collections import defaultdict

#Test Comments
# This script validates neighbor relationships for eNB cells based on their locations and configurations.


# Load input files
details_df = pd.read_csv("enodeb_details.csv")
neighbors_df = pd.read_csv("neighbor_relations.csv")

# Build mapping of cells to (enodeb, lat, lon)
cell_location_map = {}
enodeb_cells_map = defaultdict(list)
location_enodebs = defaultdict(set)

for _, row in details_df.iterrows():
    for band in ['B1', 'B28', 'B41']:
        enb_id = row[f'EnodeB_ID_{band}']
        cell_id = row[f'CellID_{band}']
        lat = row['Latitude']
        lon = row['Longitude']

        cell_location_map[cell_id] = (enb_id, lat, lon)
        enodeb_cells_map[enb_id].append(cell_id)
        location_enodebs[(lat, lon)].add(enb_id)

# Build neighbor mapping
neighbor_map = defaultdict(list)

for _, row in neighbors_df.iterrows():
    src_cell = row['SrcCellName']
    nbr_cell = row['NeighbourCellName']
    neighbor_map[src_cell].append(nbr_cell)

# Analyze neighbor counts
results = []

for cell_id, (src_enb, lat, lon) in cell_location_map.items():
    colocated_enbs = location_enodebs[(lat, lon)] - {src_enb}

    # Count colocated eNBs only if all 3 cells exist in neighbor_relations
    colocated_valid_enbs = []
    for colocated_enb in colocated_enbs:
        colocated_cells = enodeb_cells_map[colocated_enb]
        if all(any(nbr.startswith(c) for nbr in neighbors_df['NeighbourCellName']) for c in colocated_cells):
            colocated_valid_enbs.append(colocated_enb)

    # Expected neighbors = 2 intra + 3 per colocated eNB
    expected_nbrs = 2 + 3 * len(colocated_valid_enbs)
    actual_nbrs = len(neighbor_map.get(cell_id, []))

    results.append({
        'CellID': cell_id,
        'EnodeB_ID': src_enb,
        'Latitude': lat,
        'Longitude': lon,
        'Expected_Neighbors': expected_nbrs,
        'Actual_Neighbors': actual_nbrs,
        'Mismatch': actual_nbrs != expected_nbrs
    })

# Output results
results_df = pd.DataFrame(results)
results_df.to_csv("neighbor_validation_report.csv", index=False)

print("Validation complete. Output written to 'neighbor_validation_report.csv'.")
