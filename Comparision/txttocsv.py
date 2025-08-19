import csv
import re
import os

def parse_line(line):
    """Extract image name, network, decode, and total time from a single line."""
    pattern = r"\[Processed\] (\w+)\s*\|\s*Network:\s*([\d.]*)s?\s*\|\s*Decode:\s*([\d.]*)s?\s*\|\s*Total:\s*([\d.]*)s?"
    match = re.match(pattern, line)
    if match:
        img, net, dec, tot = match.groups()
        return {
            "Image Name": img,
            "Network": float(net) if net else None,
            "Decode": float(dec) if dec else None,
            "Total": float(tot) if tot else None
        }
    return None

def process_txt_to_csv(txt_path, csv_name):
    # Get directory of input file
    folder = os.path.dirname(txt_path)
    csv_path = os.path.join(folder, csv_name)

    with open(txt_path, 'r') as infile, open(csv_path, 'w', newline='') as outfile:
        reader = infile.readlines()
        writer = csv.DictWriter(outfile, fieldnames=["Image Name", "Network", "Decode", "Total"])
        writer.writeheader()

        for line in reader:
            data = parse_line(line.strip())
            if data:
                writer.writerow(data)

# --- Process both files ---
process_txt_to_csv("/home/iiit-delhi/Desktop/Multipath UDP/Comparison Plots/Multipath.txt", "Multipath.csv")
process_txt_to_csv("/home/iiit-delhi/Desktop/Multipath UDP/Comparison Plots/Singlepath.txt", "Singlepath.csv")

