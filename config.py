DATA_PATH = "CHI-JA-WLOOP-ATT-PING-MERGED.csv"
TIME_COL = "TIME_STAMP"
TARGET_COL = "5G KPI PCell RF Best Beam SSB Idx"

CONTEXT = 40
EPOCHS = 40
TopN = 10
BATCH_SIZE = 256
LR = 0.005
TRAIN_FRAC = 0.75

# CATEGORICAL
CAT_FEATURES = [
    # LTE
    "LTE KPI PCell Serving PCI",
    "LTE KPI PCell Serving EARFCN(DL)",
    "LTE KPI PCell Serving BandWidth(DL)",

    # NR
    "5G KPI PCell RF Serving PCI",
    "5G KPI PCell RF NR-ARFCN",
    "5G KPI PCell RF BandWidth",

    # NR neighbors
    "5G KPI PCell RF Neighbor Top1 PCI",
    "5G KPI PCell RF Neighbor Top2 PCI",
]

# CONTINUOUS
CONT_FEATURES = [
    # Geometry / motion
    "Lon", "Lat", "GPS Speed (km/h)", 
    "5G KPI PCell RF TA",

    # LTE link state
    "LTE KPI PCell Serving RSRP[dBm]",
    "LTE KPI PCell Serving RSRQ[dB]",
    "LTE KPI PCell SINR[dB]",
    "LTE KPI PCell PUSCH Power[dBm]",

    # NR serving RF
    "5G KPI PCell RF Serving SS-RSRP [dBm]",
    "5G KPI PCell RF Serving SS-RSRQ [dB]",
    "5G KPI PCell RF Serving SS-SINR [dB]",
    "5G KPI PCell RF Pathloss [dB]",
    "5G KPI PCell RF SRS Power [dBm]",
    "5G KPI PCell RF PUSCH Power [dBm]",
    "5G KPI PCell RF Frequency [MHz]",

    # NR neighbor signal (spatial fingerprint)
    "5G KPI PCell RF Neighbor Top1 SS-RSRP [dBm]",
    "5G KPI PCell RF Neighbor Top1 SS-RSRQ [dB]",
    "5G KPI PCell RF Neighbor Top2 SS-RSRP [dBm]",
    "5G KPI PCell RF Neighbor Top2 SS-RSRQ [dB]",

#     # Reliability / scheduling
    "5G KPI PCell Layer1 DL BLER [%]",
    "5G KPI PCell Layer1 UL BLER [%]",
    "5G KPI PCell Layer1 DL RB Num (Avg)",
    "5G KPI PCell Layer1 PDSCH Throughput [Mbps]",
]

