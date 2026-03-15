from scapy.layers.inet import IP, TCP, UDP

def extract_features(packet):

    if not packet.haslayer(IP):
        return None

    ip = packet[IP]

    packet_size = len(packet)

    dst_port = 0

    if packet.haslayer(TCP):
        dst_port = packet[TCP].dport
    elif packet.haslayer(UDP):
        dst_port = packet[UDP].dport

    features = {
        "Destination Port": dst_port,
        "Flow Duration": 0,
        "Total Fwd Packets": 1,
        "Total Backward Packets": 0,
        "Total Length of Fwd Packets": packet_size,
        "Total Length of Bwd Packets": 0,
        "Fwd Packet Length Max": packet_size,
        "Fwd Packet Length Min": packet_size,
        "Fwd Packet Length Mean": packet_size,
        "Fwd Packet Length Std": 0,
        "Bwd Packet Length Max": 0,
        "Bwd Packet Length Min": 0,
        "Bwd Packet Length Mean": 0,
        "Bwd Packet Length Std": 0,
        "Flow Bytes/s": packet_size,
        "Flow Packets/s": 1,
        "Flow IAT Mean": 0,
        "Flow IAT Std": 0,
        "Flow IAT Max": 0,
        "Flow IAT Min": 0
    }

    return features